from pathlib import Path
import os, sys, csv, sqlite3, json, time, threading, logging, io
from datetime import datetime
from contextlib import asynccontextmanager, closing
from fastapi import FastAPI, UploadFile, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import Response
from PIL import Image, ImageOps
from starlette.middleware.trustedhost import TrustedHostMiddleware
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'scripts'))
db=root/os.environ.get('FRUIT_DB','inspections.sqlite3')
lock=threading.Lock()
state={'stage':'loading'}
sessions={}

def load():
    global engine, classify, probability, decide, cfg, np
    try:
        import numpy as np, torch, ultralytics
        from fusion import classify,probability,decide,cfg
        from inspector import Inspector
        device='cuda:0' if torch.cuda.is_available() else 'cpu'
        engine=Inspector(device)
        assert list(engine.det.names.values())==['Apple','Banana','Orange']
        assert engine.frame(np.zeros((640,640,3),dtype=np.uint8),'test','test',0).valid
        def records(path):
            with (root/path).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
        detector=max(records('runs/species/results.csv'),key=lambda x:float(x['metrics/mAP50-95(B)']))
        quality=max(records('runs/quality_only/metrics.csv'),key=lambda x:float(x['box_macro_f1']))
        state.update(stage='ready',device=torch.cuda.get_device_name() if device!='cpu' else 'CPU',
          torch=torch.__version__,ultra=ultralytics.__version__,detector=detector,quality=quality,config=cfg)
    except Exception:
        logging.exception('Model initialization failed')
        state.update(stage='error')

@asynccontextmanager
async def lifespan(app):
    with closing(sqlite3.connect(db)) as con:
        con.execute('CREATE TABLE IF NOT EXISTS inspections(id INTEGER PRIMARY KEY, data TEXT NOT NULL, thumb BLOB)')
        con.commit()
    threading.Thread(target=load,daemon=True).start()
    yield

app=FastAPI(lifespan=lifespan,docs_url=None,redoc_url=None)
app.add_middleware(TrustedHostMiddleware,allowed_hosts=['127.0.0.1','localhost','testserver'])

@app.middleware('http')
async def local(request:Request,call_next):
    if request.method=='POST' and request.headers.get('x-fruitinspect')!='1':return Response(status_code=403)
    if int(request.headers.get('content-length','0'))>13*1024**2:return Response(status_code=413)
    return await call_next(request)

@app.get('/api/status')
def status():return state.copy()

@app.get('/api/history')
def history():
    with closing(sqlite3.connect(db)) as con:
        return [dict(json.loads(v),id=k) for k,v in con.execute('SELECT id,data FROM inspections ORDER BY id DESC')]

@app.get('/api/image/{key}')
def image(key:int):
    with closing(sqlite3.connect(db)) as con:
        row=con.execute('SELECT thumb FROM inspections WHERE id=?',(key,)).fetchone()
    if not row or not row[0]:raise HTTPException(404)
    return Response(row[0],media_type='image/jpeg',headers={'Cache-Control':'no-store'})

@app.post('/api/analyze')
def analyze(file:UploadFile,live:bool=False,save:bool=True,session:str='',preview:bool=True):
    if state['stage']!='ready':raise HTTPException(503)
    if live and not 1<=len(session)<=64:raise HTTPException(400)
    try:
        with Image.open(file.file) as src:
            if src.format not in ('JPEG','PNG','WEBP') or src.width*src.height>20000000 or getattr(src,'is_animated',False):
                raise ValueError()
            im=ImageOps.exif_transpose(src).convert('RGB')
    except Exception:raise HTTPException(422,'image')
    with lock:
        start=time.perf_counter()
        boxes=[]
        frame=engine.frame(np.ascontiguousarray(np.asarray(im)[:,:,::-1]),'front',session or 'photo',start,detections=boxes)
        if not frame.valid:raise HTTPException(500)
        frames=[frame]
        if live:
            for key in list(sessions):
                if start-sessions[key][-1].time>cfg['window_s']:sessions.pop(key)
            previous=sessions.get(session,[])
            if previous and (previous[-1].species,previous[-1].count)!=(frame.species,frame.count):
                previous=[]
            frames=([f for f in previous if start-f.time<=cfg['window_s']]+frames)[-5:]
            sessions[session]=frames
        result,reason=decide(frames,['front'],frame.product,start,live)
        status={'KUSURLU':'defect','SINIRLI GÖRÜŞ':'healthy','MEYVE YOK':'empty'}.get(result,'unknown')
        if live and save:sessions.pop(session,None)
        if len(boxes)>1:reason='MULTIPLE'
        elif frame.confidence and not boxes:reason='WEAK'
        elif live and len(frames)<5:reason='WAIT'
        visible=not live or (len(frames)>=3 and frame.species is not None)
        if live and not visible:
            boxes=[]
        r=dict(date=datetime.now().astimezone().isoformat(timespec='seconds'),name='camera.jpg' if live else file.filename[:180],
            mode='live' if live else 'photo',status=status,reason=reason,count=len(boxes),fruit=frame.species if visible else None,
            confidence=(frame.confidence or None) if visible else None,prob=probability(frame.logit) if visible and frame.logit is not None else None,
            boxes=boxes,width=im.width,height=im.height,frames=len(frames),version='species/50 + quality_only/6 + guard/1',
            ms=round((time.perf_counter()-start)*1000,1),preview=preview and save)
    if save:
        buf=io.BytesIO()
        if preview:
            im.thumbnail((640,640));im.save(buf,format='JPEG',quality=88)
        with closing(sqlite3.connect(db)) as con,con:
            r['id']=con.execute('INSERT INTO inspections(data,thumb) VALUES(?,?)',(json.dumps(r,allow_nan=False),buf.getvalue())).lastrowid
    return r

# One request carries synchronized views of one stationary product.
ANGLES = ('left','front','right')
windows = {}

@app.post('/api/live')
def live_views(session:str, left:UploadFile|None=None, front:UploadFile|None=None,
               right:UploadFile|None=None, save:bool=False, preview:bool=True):
    if state['stage']!='ready':raise HTTPException(503)
    if not 1<=len(session)<=64:raise HTTPException(400)
    images={}
    for key,upload in zip(ANGLES,(left,front,right)):
        if upload is None:continue
        try:
            with Image.open(upload.file) as im:
                if im.format!='JPEG' or im.width*im.height>3000000:raise ValueError()
                images[key]=im.convert('RGB')
        except Exception:raise HTTPException(422,'image')
    if not images:raise HTTPException(400)
    with lock:
        start=time.perf_counter()
        for key in list(windows):
            if start-windows[key][-1].time>cfg['window_s']:windows.pop(key)
        frames=[]
        views={}
        for angle in ANGLES:
            key=(session,angle)
            if angle not in images:
                windows.pop(key,None)
                continue
            im=images[angle]
            boxes=[]
            frame=engine.frame(np.ascontiguousarray(np.asarray(im)[:,:,::-1]),angle,session,start,detections=boxes)
            if not frame.valid:
                windows.pop(key,None)
                raise HTTPException(500)
            prev=windows.get(key,[])
            if prev and (prev[-1].species,prev[-1].count)!=(frame.species,frame.count):prev=[]
            recent=([f for f in prev if start-f.time<=cfg['window_s']]+[frame])[-5:]
            windows[key]=recent
            frames.extend(recent)
            visible=len(recent)>=3 and frame.species is not None
            _,code=decide(recent,[angle],session,start,True)
            views[angle]=dict(width=im.width,height=im.height,boxes=boxes if visible else [],
                fruit=frame.species if visible else None,confidence=frame.confidence if visible else None,
                prob=probability(frame.logit) if visible else None,frames=len(recent),
                status={'SINGLE_VIEW_HEALTHY':'healthy','DEFECT_CONFIRMED':'defect','NO_FRUIT':'empty'}.get(code,'unknown'))
        _,reason=decide(frames,ANGLES,session,start,True)
        status={'ALL_REQUIRED_HEALTHY':'healthy','DEFECT_CONFIRMED':'defect','NO_FRUIT':'empty'}.get(reason,'unknown')
        n=min(v['frames'] for v in views.values())
        if reason=='INSUFFICIENT_EVIDENCE':
            if len(views)<3:reason='MISSING'
            elif n<5:reason='WAIT'
        species={v['fruit'] for v in views.values() if v['fruit'] is not None}
        fruit=next(iter(species)) if len(species)==1 and reason!='IDENTITY_CONFLICT' else None
        if save:
            for angle in ANGLES:windows.pop((session,angle),None)
        r=dict(date=datetime.now().astimezone().isoformat(timespec='seconds'),name='3-view.jpg',mode='live',
            status=status,reason=reason,count=int(fruit is not None),fruit=fruit,confidence=None,prob=None,
            boxes=[],views=views,width=960,height=240,frames=n,version='species/50 + quality_only/6 + guard/1 + fusion/1',
            ms=round((time.perf_counter()-start)*1000,1),preview=preview and save)
    if save:
        buf=io.BytesIO()
        if preview:
            strip=Image.new('RGB',(960,240),'#193d32')
            for angle,im in images.items():
                im.thumbnail((320,240))
                strip.paste(im,(ANGLES.index(angle)*320+(320-im.width)//2,(240-im.height)//2))
            strip.save(buf,format='JPEG',quality=88)
        with closing(sqlite3.connect(db)) as con,con:
            r['id']=con.execute('INSERT INTO inspections(data,thumb) VALUES(?,?)',(json.dumps(r,allow_nan=False),buf.getvalue())).lastrowid
    return r

app.mount('/',StaticFiles(directory=root/'web/dist',html=True,check_dir=False),name='web')

