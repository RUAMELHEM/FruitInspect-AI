from pathlib import Path
import sys, shutil, os
root=Path(__file__).resolve().parents[1]
os.environ.setdefault('YOLO_CONFIG_DIR',str(root/'reports/environment/config'))
import torch, torchvision, cv2, ultralytics, yaml
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
print(sys.executable,sys.version)
print('Disk GiB',round(shutil.disk_usage(root).free/2**30,1))
print('torch',torch.__version__,'CUDA',torch.version.cuda,'torchvision',torchvision.__version__,'opencv',cv2.__version__,'ultralytics',ultralytics.__version__)
print(torch.cuda.get_device_name(),torch.cuda.get_device_capability())
d=root/'data/detection'
cfg=yaml.safe_load((d/'data_v2.yaml').read_text())
files=Path(cfg['path'],cfg['train']).read_text(encoding='utf8').splitlines()
assert len(files)==4588
model=YOLO('yolov8n.yaml',verbose=False).model
# Instantiate a six-class head without downloading weights.
from ultralytics.nn.tasks import DetectionModel
model=DetectionModel(model.yaml,nc=cfg['nc'],verbose=False).cuda().train()
model.args=get_cfg()
images=[]
targets=[]
for i,f in enumerate(files[:4]):
    p=Path(f)
    images.append(torch.from_numpy(cv2.cvtColor(cv2.imread(f),cv2.COLOR_BGR2RGB)))
    for line in (p.parents[1]/'labels'/p.with_suffix('.txt').name).read_text().splitlines():
        targets.append([i,*map(float,line.split())])
t=torch.tensor(targets,device='cuda')
x=torch.stack(images).permute(0,3,1,2).cuda().float()/255
batch=dict(img=x,batch_idx=t[:,0],cls=t[:,1:2],bboxes=t[:,2:])
def check(loss):
    loss.sum().backward()
    torch.cuda.synchronize()
    assert torch.isfinite(loss).all() and torch.isfinite(next(model.parameters()).grad).all()
    print('Forward + backward OK',tuple(x.shape),'peak allocated MiB',round(torch.cuda.max_memory_allocated()/2**20))
print('YOLOv8n',len(targets),'boxes')
check(model(batch)[0])
del model,batch
torch.cuda.reset_peak_memory_stats()
model=torchvision.models.resnet18(weights=None,num_classes=6).cuda().train()
x=torch.nn.functional.interpolate(x,size=224)
print('ResNet18 backbone smoke test')
check(model(x).square().mean())
print('GPU OK')
