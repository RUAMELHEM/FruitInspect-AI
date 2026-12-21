from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv,cv2,numpy as np
root=Path(__file__).resolve().parents[1]
base=root/'data/detection'
out=root/'reports/quality'
out.mkdir(parents=True,exist_ok=True)
def measure(p):
    im=cv2.imread(str(p),0)
    H,W=im.shape
    mask=np.zeros_like(im)
    boxes=[]
    for line in (p.parents[1]/'labels'/(p.stem+'.txt')).read_text().splitlines():
        c,x,y,w,h=map(float,line.split())
        a,b,d,e=(x-w/2)*W,(y-h/2)*H,(x+w/2)*W,(y+h/2)*H
        assert 0<=int(c)<6 and c==int(c) and w>0 and h>0 and min(a,b,W-d,H-e)>-0.001
        boxes.append((int(c),a,b,d,e,w*h*W*H))
        mask[max(0,int(b)):int(np.ceil(e)),max(0,int(a)):int(np.ceil(d))]=1
    same=diff=0
    for i,(c,a,b,d,e,s) in enumerate(boxes):
        for k,l,t,r,u,z in boxes[:i]:
            inter=max(0,min(d,r)-max(a,l))*max(0,min(e,u)-max(b,t))
            iou=inter/(s+z-inter)
            if c==k:same=max(same,iou)
            else:diff=max(diff,iou)
    pixels=im[mask>0]
    delta=cv2.absdiff(im,cv2.medianBlur(im,3))
    return dict(split=p.parents[1].name,name=p.name,boxes=len(boxes),
        classes=' '.join(str(b[0]) for b in boxes),same=round(same,5),conflict=round(diff,5),
        min_side=round(min(min(d-a,e-b) for c,a,b,d,e,s in boxes),2),
        impulse=round(float(((delta>80)&(mask>0)).sum()/len(pixels)),6),
        dark=round(float((pixels<25).mean()),5),light=round(float((pixels>230).mean()),5),
        lap=round(float(cv2.Laplacian(im,cv2.CV_32F)[mask>0].var()),2))
if __name__=='__main__':
    with ThreadPoolExecutor(8) as pool:
        rows=list(pool.map(measure,sorted(base.glob('*/images/*.jpg'))))
    assert len(rows)==6441
    with (out/'metrics.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)
    train=[r for r in rows if r['split']=='train']
    for k in list(rows[0])[4:]:
        print(k,np.percentile([r[k] for r in train],[0,1,50,95,99,100]))
    print('overlaps',sum(r['same']>=.95 for r in train),sum(r['conflict']>=.8 for r in train))
