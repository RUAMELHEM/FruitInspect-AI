from pathlib import Path
import csv,hashlib,random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import cv2,numpy as np
root=Path(__file__).resolve().parents[1]
out=root/'data/roi'
classes=['freshapples','freshbanana','freshoranges','rottenapples','rottenbanana','rottenoranges']
def crop(im,box):
    x,y,r,b=box
    w,h=r-x,b-y
    a,t=np.floor([x-.1*w,y-.1*h]).astype(int)
    z,u=np.ceil([r+.1*w,b+.1*h]).astype(int)
    tile=im[max(0,t):u,max(0,a):z]
    H,W=tile.shape[:2]
    s=320/max(W,H)
    w,h=max(1,round(W*s)),max(1,round(H*s))
    dst=np.full((320,320,3),114,np.uint8)
    i,j=(320-h)//2,(320-w)//2
    dst[i:i+h,j:j+w]=cv2.resize(tile,(w,h),interpolation=cv2.INTER_AREA if s<1 else cv2.INTER_LINEAR)
    return dst
def process(r):
    p=root/r['destination']
    s=r['split']
    blob=p.read_bytes()
    assert hashlib.sha256(blob).hexdigest()==r['sha256']
    im=cv2.imdecode(np.frombuffer(blob,np.uint8),1)
    H,W=im.shape[:2]
    source='box' if p.suffix=='.jpg' else 'photo'
    boxes=[]
    if source=='box':
        for line in (p.parents[1]/'labels'/p.with_suffix('.txt').name).read_text().splitlines():
            c,x,y,w,h=map(float,line.split())
            boxes.append((int(c),[(x-w/2)*W,(y-h/2)*H,(x+w/2)*W,(y+h/2)*H]))
    else:boxes=[(classes.index(p.parent.name),[0,0,W,H])]
    result=[]
    for idx,(c,box) in enumerate(boxes):
        pic=crop(im,box)
        path=out/s/(r['sha256'][:24]+f'_{idx}.jpg')
        data=cv2.imencode('.jpg',pic,[cv2.IMWRITE_JPEG_QUALITY,96])[1].tobytes()
        path.write_bytes(data)
        assert cv2.imread(str(path)).shape==(320,320,3)
        result.append([s,path.name,source,c//3,c%3,r['group'],p.name,idx,hashlib.sha256(data).hexdigest()])
    return result
if __name__=='__main__':
    cv2.setNumThreads(1)
    active=set((root/'data/detection/train_v2.txt').read_text().splitlines())
    groups={}
    jobs=[]
    for r in csv.DictReader((root/'reports/manifest.csv').open(encoding='utf8')):
        if r['status']!='keep':continue
        s=r['split']
        assert groups.setdefault(r['group'],s)==s
        if s=='test':continue
        p=root/r['destination']
        if p.suffix=='.jpg' and s=='train' and p.as_posix() not in active:continue
        if p.suffix=='.png' and not p.name.startswith('Screen'):continue
        jobs.append(r)
    for s in ['train','valid']:(out/s).mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(6) as pool:rows=[v for batch in pool.map(process,jobs) for v in batch]
    print(Counter((r[0],r[2]) for r in rows))
    assert len(rows)==16436 and len(set(r[1] for r in rows))==len(rows)
    valid={r[-1] for r in rows if r[0]=='valid'}
    rows=[r for r in rows if r[0]=='valid' or r[-1] not in valid]
    print(len(rows),Counter((r[0],r[3]) for r in rows))
    with (out/'index.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f);w.writerow(['split','file','source','quality','species','group','parent','index','hash']);w.writerows(rows)
    rng=random.Random(42)
    grid=[]
    for c in range(6):
        sample=rng.sample([r for r in rows if r[0]=='train' and r[2]=='box' and r[3]*3+r[4]==c],6)
        grid.append(np.hstack([cv2.resize(cv2.imread(str(out/'train'/r[1])),(120,120)) for r in sample]))
    cv2.imwrite(str(out/'sample.jpg'),np.vstack(grid))
