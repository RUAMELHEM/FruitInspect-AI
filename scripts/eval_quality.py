from roi import root,crop
from fruitnet import FruitQualityNet
import numpy as np,torch,cv2,csv,json
from pathlib import Path
import matplotlib.pyplot as plt
out=root/'reports/quality_net'
out.mkdir(exist_ok=True)
models={}
fig,axes=plt.subplots(1,3,figsize=(15,5))
for name,label,color in [('quality_only','Kalite','#365591'),('quality_multi','Kalite + tür','#008477')]:
    folder=root/'runs'/name
    ck=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
    model=FruitQualityNet(False)
    model.load_state_dict(ck['state'])
    models[name]=model.eval().cuda()
    logs=list(csv.DictReader((folder/'metrics.csv').open()))
    best=logs[ck['epoch']-1]
    print(name,len(logs),best)
    for ax,k,title in zip(axes,['train_quality','box_macro_f1','box_recall'],['Eğitim kalite kaybı','Doğrulama macro-F1','Kusur yakalama oranı']):
        ax.plot([int(r['epoch']) for r in logs],[float(r[k]) for r in logs],'.-',label=label,c=color)
        ax.scatter([ck['epoch']],[float(best[k])],s=100,facecolors='none',edgecolors=color)
        ax.set(title=title,xlabel='Eğitim turu')
        ax.legend()
fig.tight_layout()
fig.savefig(out/'curves.png',dpi=140)
mean=torch.tensor([.485,.456,.406],device='cuda')
std=torch.tensor([.229,.224,.225],device='cuda')
d=root/'data/detection/valid'
with (out/'pipeline.csv').open('w',newline='') as f,torch.inference_mode():
    w=csv.writer(f)
    w.writerow(['detector','net','species','gt_defective','localized_defective','predicted_defective','true_positive','called_healthy','precision','recall'])
    for detector in ['species','banana_v3','banana_s']:
        pred=json.loads((root/'runs'/detector/'predictions.json').read_text())
        assert len(pred)==920
        truth=[];det=[];targets=[];tiles=[];outputs={k:[] for k in models}
        def flush():
            if not tiles:return
            x=((torch.from_numpy(np.stack(tiles)).cuda().float()/255-mean)/std).permute(0,3,1,2)
            for key,m in models.items():outputs[key].extend(m(x)[0].argmax(1).tolist())
            tiles.clear()
        for name,boxes in pred.items():
            a=np.loadtxt(d/'labels'/Path(name).with_suffix('.txt'),ndmin=2)
            ids=a[:,0].astype(int)
            truth.extend(ids)
            xy=a[:,1:3]*640;wh=a[:,3:]*320
            used=np.zeros(len(a),bool)
            im=cv2.imread(str(d/'images'/name))
            for x,y,r,b,s,k in sorted(boxes,key=lambda row:-row[4]):
                if s<.25:break
                inter=np.maximum(0,np.minimum([r,b],xy+wh)-np.maximum([x,y],xy-wh)).prod(1)
                iou=inter/((r-x)*(b-y)+4*wh.prod(1)-inter)
                iou[used|(ids%3!=k)]=0
                i=iou.argmax()
                if iou[i]>=.5:
                    targets.append(ids[i]);used[i]=True
                else:targets.append(-1)
                det.append(int(k))
                tiles.append(cv2.cvtColor(crop(im,[x,y,r,b]),cv2.COLOR_BGR2RGB))
                if len(tiles)==32:flush()
        flush()
        gt=np.array(truth);t=np.array(targets);c=np.array(det)
        assert len(gt)==3427 and (gt>=3).sum()==937
        for key,vals in outputs.items():
            y=np.array(vals)
            for k in [-1,0,1,2]:
                mask=c==k if k>=0 else c>=0
                n=sum(gt==k+3) if k>=0 else sum(gt>=3)
                loc=sum(mask&(t>=3));count=sum(mask&(y==1));tp=sum(mask&(t>=3)&(y==1))
                row=[detector,key,['apple','banana','orange','all'][k],n,loc,count,tp,loc-tp,round(tp/max(1,count),4),round(tp/n,4)]
                w.writerow(row)
                if k in [-1,1]:print(*row)
        f.flush()
