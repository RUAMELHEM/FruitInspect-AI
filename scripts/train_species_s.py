import os,sys,random,csv,math
from pathlib import Path
root=Path(__file__).resolve().parents[1]
os.environ.update(YOLO_CONFIG_DIR=str(root/'reports/environment/config'),YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false',YOLO_VERBOSE='True')
os.chdir(root/'weights')
if __name__=='__main__':
    import yaml,torch
    from ultralytics import YOLO
    d=root/'data/detection'
    runs=root/'runs'
    runs.mkdir(exist_ok=True)
    def go(name,data,epochs):
        m=YOLO('yolov8s.pt')
        m.train(data=str(data),device=0,epochs=epochs,batch=8,imgsz=640,workers=2,amp=True,seed=42,patience=10,cache=False,pretrained=True,project=str(runs),name=name,plots=True,save=True,close_mosaic=0 if epochs==1 else 10)
        folder=Path(m.trainer.save_dir)
        rows=list(csv.DictReader((folder/'results.csv').open()))
        assert rows and all(math.isfinite(float(v)) for v in rows[-1].values())
        assert (folder/'weights/best.pt').is_file()
        print('PASSED',folder,rows[-1],flush=True)

    go('banana_s',root/'data/species/data.yaml',50)


