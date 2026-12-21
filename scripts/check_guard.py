from inspector import Inspector,root
import cv2,csv,json
import ultralytics
from ultralytics import YOLO
from pathlib import Path
import numpy as np
from collections import Counter
from fruit_guard import accept
det=YOLO(root/'weights/yolov8s.pt')
old=YOLO(root/'runs/species/weights/best.pt')
for source in list((Path(ultralytics.__file__).parent/'assets').glob('*.jpg'))+[np.full((480,640,3),128,np.uint8)]:
 for m in (old,det):
  r=m.predict(source,conf=.1,device=0,verbose=False)[0]
  print(r.path,[(m.names[int(k)],round(s,2)) for *_,s,k in r.boxes.data.cpu().tolist()][:6],flush=True)
files=[r['name'] for r in csv.DictReader((root/'reports/calibration/split.csv').open())]
a=json.loads((root/'runs/species/predictions.json').read_text())
hits=[]
for i in range(0,len(files),12):
 names=files[i:i+12]
 res=det.predict([cv2.imread(str(root/'data/detection/valid/images'/f)) for f in names],conf=.1,device=0,verbose=False)
 for f,r in zip(names,res):
  x,y,z,t,s,k=max(a[f],key=lambda v:v[4])
  matches=[]
  for l,u,h,v,c,j in r.boxes.data.cpu().tolist():
   if det.names[int(j)]!=['apple','banana','orange'][int(k)]:continue
   b=max(0,min(z,h)-max(x,l))*max(0,min(t,v)-max(y,u))
   if b/((z-x)*(t-y)+(h-l)*(v-u)-b)>=.35:matches.append(c)
  hits.append([f,k,s,max(matches,default=0),accept((x,y,z,t,s,k),r.boxes.data.cpu().tolist(),det.names)])
print(Counter((k,ok) for _,k,s,score,ok in hits))
print(hits[0])
with (root/'reports/guard.csv').open('w',newline='') as out:
 w=csv.writer(out);w.writerow(['file','class','detector','confirmation','accepted']);w.writerows(hits)
