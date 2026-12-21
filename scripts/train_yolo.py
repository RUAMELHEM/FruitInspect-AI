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
    cfg=yaml.safe_load((d/'data_v2.yaml').read_text())
    rng=random.Random(42)
    for k,paths,n in [('train',(d/'train_v2.txt').read_text().splitlines(),64),('val',sorted(p.as_posix() for p in (d/'valid/images').glob('*.jpg')),32)]:
        lst=runs/f'smoke_{k}.txt'
        lst.write_text('\n'.join(rng.sample(paths,n))+'\n')
        cfg[k]=lst.as_posix()
    smoke=runs/'smoke.yaml'
    smoke.write_text(yaml.safe_dump(cfg))
    def go(name,data,epochs):
        m=YOLO('yolov8n.pt')
        m.train(data=str(data),device=0,epochs=epochs,batch=8,imgsz=640,workers=2,amp=True,seed=42,patience=10,cache=False,pretrained=True,project=str(runs),name=name,plots=True,save=True,close_mosaic=0 if epochs==1 else 10)
        folder=Path(m.trainer.save_dir)
        rows=list(csv.DictReader((folder/'results.csv').open()))
        assert rows and all(math.isfinite(float(v)) for v in rows[-1].values())
        assert (folder/'weights/best.pt').is_file()
        print('PASSED',folder,rows[-1],flush=True)
    if 'main' not in sys.argv:go('smoke',smoke,1)
    go('baseline',d/'data_v2.yaml',50)
