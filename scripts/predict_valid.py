import os,json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
os.environ.update(YOLO_CONFIG_DIR=str(root/'reports/environment/config'),YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false')
from ultralytics import YOLO
out=root/'reports/errors'
out.mkdir(exist_ok=True)
model=YOLO(root/'runs/baseline/weights/best.pt')
results={}
for r in model.predict(source=str(root/'data/detection/valid/images'),device=0,batch=8,stream=True,verbose=False,conf=.01,iou=.7,imgsz=640,max_det=300,save=False):
    results[Path(r.path).name]=r.boxes.data.cpu().tolist()
assert len(results)==920
(out/'predictions.json').write_text(json.dumps(results))
print(model.names,len(results))
