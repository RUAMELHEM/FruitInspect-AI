"""Validation-only inference comparison. No test data or training."""
from final_eval import root,load,crop,torch,cv2,np,json,csv,os
import time
from pathlib import Path
os.environ.update(YOLO_OFFLINE='true',YOLO_CONFIG_DIR=str(root/'reports/environment/config'))
from ultralytics import YOLO
from torchvision.ops import batched_nms
out=root/'reports/scales'
out.mkdir(exist_ok=True)
d=root/'data/detection/valid'
files=sorted((d/'images').glob('*.jpg'))
assert len(files)==920
def detect():
    model=YOLO(root/'runs/species/weights/best.pt')
    opts=dict(device=0,conf=.25,iou=.7,max_det=300,verbose=False,save=False)
    for size in [640,1280,400]:
        path=out/f'{size}.json'
        if path.exists():continue
        imgsz=640 if size==400 else size
        offsets=[(0,0),(240,0),(0,240),(240,240)] if size==400 else [(0,0)]
        model.predict([np.zeros((640,640,3),np.uint8)],imgsz=imgsz,**opts)
        result={};start=time.perf_counter()
        for j in range(0,len(files),4):
            batch=files[j:j+4]
            images=[cv2.imread(str(p)) for p in batch]
            assert all(im.shape[:2]==(640,640) for im in images)
            tiles=[im[y:y+size,x:x+size] for im in images for x,y in offsets]
            boxes=[r.boxes.data.cpu() for r in model.predict(tiles,imgsz=imgsz,**opts)]
            for i,p in enumerate(batch):
                rows=[]
                for a,(x,y) in enumerate(offsets):
                    for l,t,r,b,s,k in boxes[i*len(offsets)+a].tolist():
                        if size==400 and ((x and l<3) or (y and t<3) or (not x and r>397) or (not y and b>397)):continue
                        rows.append([x+l,y+t,x+r,y+b,s,k])
                result[p.name]=rows
        print(size,len(result),time.perf_counter()-start,flush=True)
        path.write_text(json.dumps(result))


def merge(rows):
    if not rows:return []
    a=torch.tensor(rows)
    return [rows[i] for i in batched_nms(a[:,:4],a[:,4],a[:,5].long(),.55).tolist()]

@torch.inference_mode()
def score():
    from collections import defaultdict
    raw={str(s):json.loads((out/f'{s}.json').read_text()) for s in [640,1280,400]}
    net=load('quality_convnext_tiny')
    cache={};tiles=[];keys=[]
    def flush():
        if not tiles:return
        x=torch.from_numpy(np.stack(tiles)).cuda().float()/255
        x=(x-x.new_tensor([.485,.456,.406]))/x.new_tensor([.229,.224,.225])
        cache.update(zip(keys,net(x.permute(0,3,1,2))[0].argmax(1).tolist()))
        tiles.clear();keys.clear()
    for p in files:
        im=cv2.imread(str(p))
        for source in raw.values():
            for box in source[p.name]:
                keys.append((p.name,*box[:4]))
                tiles.append(cv2.cvtColor(crop(im,box[:4]),cv2.COLOR_BGR2RGB))
                if len(keys)==32:flush()
    flush()
    stats=defaultdict(lambda:np.zeros(6,dtype=int))
    for p in files:
        a=np.loadtxt(d/'labels'/p.with_suffix('.txt').name,ndmin=2)
        ids=a[:,0].astype(int)
        xy=a[:,1:3]*640;wh=a[:,3:]*320
        base,high,part=[v[p.name] for v in raw.values()]
        for mode,boxes in [('640',base),('1280',high),('tiles',merge(part)),('640+tiles',merge(base+part)),('640+1280',merge(base+high))]:
            used=np.zeros(len(a),bool)
            def groups(k):
                return ['all',['apple','banana','orange'][int(k)],'3+' if len(a)>=3 else '1-2']
            for i,v in enumerate(ids):
                for g in groups(v%3):stats[mode,g][:2]+=[1,int(v>=3)]
            for x,y,r,b,s,k in sorted(boxes,key=lambda z:-z[4]):
                inter=np.maximum(0,np.minimum([r,b],xy+wh)-np.maximum([x,y],xy-wh)).prod(1)
                iou=inter/((r-x)*(b-y)+4*wh.prod(1)-inter)
                iou[used|(ids%3!=k)]=0
                i=iou.argmax()
                hit=iou[i]>=.5
                if hit:used[i]=True
                defect=int(hit and ids[i]>=3)
                pred=cache[p.name,x,y,r,b]
                for g in groups(k):stats[mode,g][2:]+=[int(hit),defect,pred,pred*defect]
    with (out/'comparison.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['mode','group','boxes','defects','matched','localized_defects','predicted_defects','tp','precision','recall','f1'])
        for (mode,g),v in stats.items():
            n,dn,m,l,c,t=v
            row=[mode,g,*v,round(t/max(1,c),4),round(t/dn,4),round(2*t/(dn+c),4)]
            w.writerow(row)
            if g in ['all','3+']:print(*row,flush=True)

if __name__=='__main__':
    detect()
    score()
