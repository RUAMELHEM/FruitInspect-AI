import csv, time, traceback
import torch
from train_quality import Samples,run,root,FruitQualityNet
from torchvision.models import get_model_weights

models=['mobilenet_v3_large','efficientnet_b0','resnet50','convnext_tiny']
def compare():
    with (root/'reports/quality_comparison.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        keys=['epoch','box_acc','box_precision','box_recall','box_macro_f1','box_tn','box_fp','box_fn','box_tp']
        writer.writerow(['model','epochs','seconds',*keys])
        for name in ['only',*models]:
            path=root/'runs'/('quality_'+name)/'metrics.csv'
            if not path.exists():continue
            with path.open() as src:rows=list(csv.DictReader(src))
            if not rows:continue
            best=max(rows,key=lambda r:(float(r['box_macro_f1']),float(r['box_recall'])))
            writer.writerow(['resnet18' if name=='only' else name,len(rows),round(sum(float(r['seconds']) for r in rows),2),*[best[k] for k in keys]])

if __name__=='__main__':
    train,valid=Samples('train'),Samples('valid')
    assert (len(train),len(valid))==(12784,3652)
    errors=[]
    for arch in models:
        try:
            print('Preparing',arch,flush=True)
            path=root/'weights'/get_model_weights(arch).DEFAULT.url.split('/')[-1]
            for _ in range(180):
                if path.exists():break
                time.sleep(5)
            run(0,train,valid,arch)
            state=torch.load(root/'runs'/('quality_'+arch)/'best.pt',map_location='cpu',weights_only=True)
            FruitQualityNet(False,arch).load_state_dict(state['state'])
            compare()
        except Exception:
            traceback.print_exc()
            errors.append(arch)
        torch.cuda.empty_cache()
    if errors:raise RuntimeError(errors)
