from pathlib import Path
import os,json,csv
import numpy as np
root=Path(__file__).resolve().parents[1]
os.environ.update(YOLO_CONFIG_DIR=str(root/'reports/environment/config'),YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false')
from ultralytics import YOLO
import sys
out=root/'runs'/sys.argv[1]
assert out.name in ['banana_v3','banana_s']
valid=root/'data/detection/valid'
model=YOLO(out/'weights/best.pt')
assert list(model.names.values())==['Apple','Banana','Orange']
pred={}
for r in model.predict(source=str(valid/'images'),device=0,batch=8,stream=True,verbose=False,conf=.01,iou=.7,imgsz=640,max_det=300,save=False):
    pred[Path(r.path).name]=r.boxes.data.cpu().tolist()
old=json.loads((root/'runs/species/predictions.json').read_text())
assert pred.keys()==old.keys() and len(pred)==920
(out/'predictions.json').write_text(json.dumps(pred))
def score(data):
    tp=np.zeros(3,int);gt=np.zeros(3,int);det=np.zeros(3,int)
    banana=np.zeros((3,2),int)
    for name,boxes in data.items():
        rows=np.loadtxt(valid/'labels'/Path(name).with_suffix('.txt'),ndmin=2)
        ids=rows[:,0].astype(int)
        xy=rows[:,1:3]*640
        size=rows[:,3:]*320
        g=np.hstack((xy-size,xy+size))
        used=np.zeros(len(g),bool)
        gt+=np.bincount(ids%3,minlength=3)
        for x,y,r,b,s,k in sorted(boxes,key=lambda a:-a[4]):
            if s<.25:break
            c=int(k)%3
            det[c]+=1
            overlap=np.maximum(0,np.minimum([r,b],g[:,2:])-np.maximum([x,y],g[:,:2])).prod(1)
            iou=overlap/((r-x)*(b-y)+4*size.prod(1)-overlap)
            iou[used|(ids%3!=c)]=0
            i=iou.argmax()
            if iou[i]>=.5:
                used[i]=True
                tp[c]+=1
        banana[min(3,len(g))-1]+=[sum(ids==4),sum((ids==4)&used)]
    assert gt.sum()==3427 and banana[:,0].sum()==200
    return gt,det,tp,banana
with (out/'comparison.csv').open('w',encoding='utf8',newline='') as f:
    w=csv.writer(f)
    w.writerow(['model','species','gt','detections','tp','precision','recall'])
    for key,inputs in [('species',old),(out.name,pred)]:
        gt,det,tp,b=score(inputs)
        print(key,b.tolist(),b.sum(0))
        for i,n in enumerate(['Apple','Banana','Orange','All']):
            a,h,t=[v[i] if i<3 else v.sum() for v in (gt,det,tp)]
            w.writerow([key,n,a,h,t,round(t/h,5),round(t/a,5)])
        np.savetxt(out/(key+'_rotten_banana.csv'),b,fmt='%d',delimiter=',',header='gt,detected_as_banana',comments='')
print((out/'comparison.csv').read_text())

