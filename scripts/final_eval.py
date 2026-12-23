from roi import root,crop
from fruitnet import FruitQualityNet
import numpy as np,torch,cv2,csv,json,os
from pathlib import Path
out=root/'reports/final_eval'
out.mkdir(exist_ok=True)
cv2.setNumThreads(1)
torch.set_num_threads(2)
def load(name):
    ck=torch.load(root/'runs'/name/'best.pt',map_location='cpu',weights_only=True)
    model=FruitQualityNet(False,ck.get('arch','resnet18'))
    model.load_state_dict(ck['state'])
    return model.eval().cuda()

def evaluate(split,detectors,models):
    d=root/'data/detection'/split
    mean=torch.tensor([.485,.456,.406],device='cuda')
    std=torch.tensor([.229,.224,.225],device='cuda')
    with (out/(split+'.csv')).open('w',newline='') as f,torch.inference_mode():
        w=csv.writer(f)
        w.writerow(['detector','net','species','gt_defective','localized_defective','predicted_defective','true_positive','called_healthy','precision','recall'])
        for detector in detectors:
            if split=='valid':
                pred=json.loads((root/'runs'/detector/'predictions.json').read_text())
                assert len(pred)==920
            else:
                os.environ.update(YOLO_OFFLINE='true',YOLO_CONFIG_DIR=str(root/'reports/environment/config'))
                from ultralytics import YOLO
                yolo=YOLO(root/'runs'/detector/'weights/best.pt')
                pred={Path(r.path).name:r.boxes.data.cpu().tolist() for r in yolo.predict(source=str(d/'images'),device=0,batch=8,stream=True,verbose=False,conf=.01,iou=.7,imgsz=640,max_det=300,save=False)}
                assert len(pred)==902
                (out/'test_predictions.json').write_text(json.dumps(pred))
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
            assert len(gt)==(3427 if split=="valid" else 3652)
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

if __name__=='__main__':
    import sys
    if sys.argv[1]=='valid':
        evaluate('valid',['species','banana_v3','banana_s'],{'quality_convnext_tiny':load('quality_convnext_tiny')})
    elif sys.argv[1]=='test':
        import hashlib
        rows=[r for r in csv.DictReader((root/'reports/manifest.csv').open(encoding='utf8')) if r['status']=='keep']
        test=[r for r in rows if r['split']=='test' and 'detection' in r['destination']]
        assert len(test)==902
        for key in ['group','sha256']:
            assert not {r[key] for r in test}&{r[key] for r in rows if r['split'] in ('train','valid')}
        assert all(hashlib.sha256((root/r['destination']).read_bytes()).hexdigest()==r['sha256'] for r in test)
        with (out/'valid.csv').open() as f:
            winner=max((r for r in csv.DictReader(f) if r['species']=='all'),key=lambda r:(int(r['true_positive']),float(r['precision'])))
        (out/'selection.json').write_text(json.dumps(winner))
        evaluate('test',[winner['detector']],{winner['net']:load(winner['net'])})
