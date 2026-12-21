import csv,json
from roi import root,crop
from fruitnet import FruitQualityNet
import torch,cv2,numpy as np
out=root/'reports/calibration'
out.mkdir(exist_ok=True)
d=root/'data/detection/valid'
groups={r['parent']:r['group'] for r in csv.DictReader((root/'data/roi/index.csv').open()) if r['split']=='valid' and r['source']=='box'}
pred=json.loads((root/'runs/species/predictions.json').read_text())
assert set(groups)==set(pred) and len(pred)==920
model=FruitQualityNet(False)
model.load_state_dict(torch.load(root/'runs/quality_only/best.pt',weights_only=True,map_location='cpu')['state'])
model.cuda().eval()
rows=[];images=[]
@torch.inference_mode()
def flush():
    if not images:return
    x=torch.from_numpy(np.stack(images)).cuda().float()/255
    x=(x-x.new_tensor([.485,.456,.406]))/x.new_tensor([.229,.224,.225])
    logits=model(x.permute(0,3,1,2))[0].cpu().numpy()
    for r,z in zip(rows[-len(images):],logits):r.append(float(z[1]-z[0]))
    images.clear()
for name,boxes in pred.items():
    a=np.loadtxt(d/'labels'/name.replace('.jpg','.txt'),ndmin=2)
    ids=a[:,0].astype(int)
    xy=a[:,1:3]*640;wh=a[:,3:]*320
    used=np.zeros(len(a),bool)
    candidates=[b for b in boxes if b[4]>=.25]
    im=cv2.imread(str(d/'images'/name))
    for x,y,r,b,s,k in sorted(candidates,key=lambda z:-z[4]):
        inter=np.maximum(0,np.minimum([r,b],xy+wh)-np.maximum([x,y],xy-wh)).prod(1)
        iou=inter/((r-x)*(b-y)+4*wh.prod(1)-inter)
        iou[used|(ids%3!=k)]=0
        i=iou.argmax()
        if iou[i]<.5:continue
        used[i]=True
        rows.append([name,groups[name],int(k),ids[i]//3,s,int(len(a)==len(candidates)==1)])
        images.append(cv2.cvtColor(crop(im,[x,y,r,b]),cv2.COLOR_BGR2RGB))
        if len(images)==32:flush()
flush()
assert len(rows)==2673
with (out/'scores.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['name','group','species','defect','confidence','single','logit']);w.writerows(rows)
print(len(rows),sum(r[5] for r in rows),sum(r[5]*r[3] for r in rows))
