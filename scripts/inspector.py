import os,time
from roi import root,crop
from fusion import Frame,cfg,decide
os.environ.update(YOLO_OFFLINE='true',YOLO_CONFIG_DIR=str(root/'reports/environment/config'))
import cv2,torch,numpy as np
from ultralytics import YOLO
from fruitnet import FruitQualityNet
from fruit_guard import accept

class Inspector:
    def __init__(self,device='cuda:0'):
        self.device=device
        det_path=root/'runs'/cfg['detector']/'weights/best.pt'
        if not det_path.exists() and cfg['detector']=='species':
            det_path=root/'weights/species.pt'
        self.det=YOLO(det_path)
        self.guard=YOLO(root/'weights/yolov8s.pt')
        self.net=FruitQualityNet(False)
        ck=torch.load(root/'runs'/cfg['quality']/'best.pt',map_location='cpu',weights_only=True)
        self.net.load_state_dict(ck['state'])
        self.net.to(device).eval()
    @torch.inference_mode()
    def frame(self,bgr,camera,product,timestamp,*,detections=None):
        args=(product,camera,timestamp)
        if bgr is None or bgr.ndim!=3 or bgr.shape[2]!=3 or not bgr.size:return Frame(*args,0,valid=False)
        try:
            raw=self.det.predict(bgr,device=self.device,imgsz=640,conf=.10,iou=.7,verbose=False)[0].boxes.data.cpu().tolist()
            boxes=[v for v in raw if v[4]>=cfg['candidate']]
            if boxes:
                objects=self.guard.predict(bgr,device=self.device,imgsz=640,conf=.35,iou=.7,verbose=False)[0]
                boxes=[v for v in boxes if accept(v,objects.boxes.data.cpu().tolist(),objects.names)]
                if not boxes:
                    return Frame(*args,0)
            if detections is not None:
                detections.extend(boxes)
            if raw and not boxes:return Frame(*args,1,confidence=max(v[4] for v in raw))
            if len(boxes)!=1:return Frame(*args,len(boxes))
            x,y,r,b,conf,k=boxes[0]
            im=cv2.cvtColor(crop(bgr,[x,y,r,b]),cv2.COLOR_BGR2RGB)
            t=torch.from_numpy(im).to(self.device).float()/255
            t=(t-t.new_tensor([.485,.456,.406]))/t.new_tensor([.229,.224,.225])
            z=self.net(t.permute(2,0,1)[None])[0][0]
            return Frame(*args,1,int(k),conf,float(z[1]-z[0]))
        except (RuntimeError,ValueError,cv2.error) as exc:
            import logging
            logging.exception('Frame processing failed')
            return Frame(*args,0,valid=False)
if __name__=='__main__':
    import csv
    app=Inspector()
    row=next(x for x in csv.DictReader((root/'reports/calibration/split.csv').open()) if x['subset']=='check')
    im=cv2.imread(str(root/'data/detection/valid/images'/row['name']))
    f=app.frame(im,'front','demo',1.)
    assert f.valid and f.count==1 and np.isfinite(f.logit)
    print(f,decide([f],['front'],'demo',1.))



