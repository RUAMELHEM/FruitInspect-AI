import csv,time,random,os,math
from pathlib import Path
import cv2,numpy as np
import torch
from torch.utils.data import Dataset,DataLoader
from fruitnet import FruitQualityNet,losses,root
cv2.setNumThreads(1)
torch.set_num_threads(2)
data=root/'data/roi'
rows=list(csv.DictReader((data/'index.csv').open(encoding='utf8')))
class Samples(Dataset):
    def __init__(self,split):
        self.train=split=='train'
        self.rows=[r for r in rows if r['split']==split]
        self.cache={}
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]
        if i not in self.cache:self.cache[i]=(data/r['split']/r['file']).read_bytes()
        x=cv2.imdecode(np.frombuffer(self.cache[i],np.uint8),1)
        if self.train:
            if random.random()<.5:x=cv2.flip(x,1)
            mat=cv2.getRotationMatrix2D((160,160),random.uniform(-12,12),random.uniform(.95,1.04))
            mat[:,2]+=[random.uniform(-6,6),random.uniform(-6,6)]
            x=cv2.warpAffine(x,mat,(320,320),borderValue=(114,114,114))
            x=cv2.addWeighted(x,random.uniform(.9,1.1),x,0,random.uniform(-10,10))
        return torch.from_numpy(cv2.cvtColor(x,cv2.COLOR_BGR2RGB)),int(r['quality']),int(r['species']),r['source']=='box'
def stats(y,p):
    a,b,c,d=np.bincount(y*2+p,minlength=4)
    return [(a+d)/len(y),d/max(d+b,1),d/max(d+c,1),a/(2*a+b+c)+d/(2*d+b+c),int(a),int(b),int(c),int(d)]
def run(alpha,train,valid,arch='resnet18'):
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    folder=root/'runs'/('quality_only' if not alpha else 'quality_multi')
    if arch!='resnet18':folder=root/'runs'/('quality_'+arch)
    folder.mkdir(exist_ok=True)
    model=FruitQualityNet(arch=arch).cuda()
    mean=torch.tensor([.485,.456,.406],device='cuda').view(1,3,1,1)
    std=torch.tensor([.229,.224,.225],device='cuda').view(1,3,1,1)
    weights=torch.tensor(np.bincount([int(r['quality']) for r in train.rows]),device='cuda',dtype=torch.float32).rsqrt()
    weights/=weights.mean()
    scaler=torch.amp.GradScaler('cuda',init_scale=256,growth_interval=50000)
    loaders=[DataLoader(ds,batch_size=16,shuffle=ds.train,num_workers=0) for ds in (train,valid)]
    head=list(model.shared.parameters())+list(model.quality.parameters())+list(model.species.parameters())
    opt=torch.optim.AdamW(head,lr=.001,weight_decay=.0001)
    best=(-1,-1);be=0
    history=folder/'metrics.csv'
    last=folder/'last.pt'
    resume=arch!='resnet18' and history.exists() and history.stat().st_size>0
    done=0
    saved=None
    if resume:
        with history.open() as src: records=list(csv.DictReader(src))
        done=len(records)
        if done:
            winner=max(records,key=lambda r:(float(r['box_macro_f1']),float(r['box_recall'])))
            best=float(winner['box_macro_f1']),float(winner['box_recall'])
            be=int(winner['epoch'])
            if done>=18 or done-be>=6:return
            saved=torch.load(last if last.exists() else folder/'best.pt',map_location='cpu',weights_only=True)
            assert saved['epoch']==done and saved['arch']==arch
            model.load_state_dict(saved['state'])
            print('Resume',arch,done+1,'optimizer restored:', 'opt' in saved,flush=True)
    with history.open('a' if arch!='resnet18' else 'x',newline='') as f:
        log=csv.writer(f)
        if not resume:log.writerow(['epoch','seconds','train_quality','train_species','val_quality','val_species','species_acc']+[s+k for s in ['box_','photo_'] for k in ['acc','precision','recall','macro_f1','tn','fp','fn','tp']])
        for epoch in range(done+1,19):
            start=time.time()
            if epoch==4 or (epoch==done+1 and done>=4):
                model.tune=True;model.body[-1].requires_grad_(True)
                opt=torch.optim.AdamW([{'params':head,'lr':3e-4},{'params':model.body[-1].parameters(),'lr':5e-5}],weight_decay=1e-4)
                sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,15)
                if done>=4 and 'opt' not in saved:
                    factor=(1+math.cos(math.pi*(done-3)/15))/2
                    for group in opt.param_groups:group['lr']*=factor
                    sched.last_epoch=done-3
            if saved and 'opt' in saved:
                if done!=3:opt.load_state_dict(saved['opt'])
                if done>=4:sched.load_state_dict(saved['sched'])
                scaler.load_state_dict(saved['scaler'])
                random.setstate(saved['random'])
                torch.set_rng_state(saved['cpu'])
                torch.cuda.set_rng_state(saved['gpu'])
            saved=None
            values=[];preds=[]
            for loader in loaders:
                learning=loader.dataset.train
                model.train(learning)
                sums=torch.zeros(2,device='cuda')
                with torch.set_grad_enabled(learning):
                    for x,q,s,mask in loader:
                        x=(x.cuda().permute(0,3,1,2).float()/255-mean)/std
                        q=q.cuda();s=s.cuda()
                        if learning:opt.zero_grad(set_to_none=True)
                        with torch.autocast('cuda'):
                            outs=model(x)
                            loss,lq,ls=losses(outs,q,s,weights,alpha)
                        if learning:
                            scaler.scale(loss).backward()
                            scaler.unscale_(opt)
                            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
                            scaler.step(opt);scaler.update()
                        else:
                            preds.append(torch.stack([q,outs[0].argmax(1),s,outs[1].argmax(1),mask.cuda().long()],1))
                        sums+=torch.stack([lq.detach(),ls.detach()])*len(q)
                values.extend((sums/len(loader.dataset)).tolist())
            assert np.isfinite(values).all()
            y,p,s,z,m=torch.cat(preds).cpu().numpy().T
            box=stats(y[m==1],p[m==1]);photo=stats(y[m==0],p[m==0])
            if not alpha:values[1]=values[3]=''
            log.writerow([epoch,round(time.time()-start,2),*values,(s==z).mean() if alpha else '',*box,*photo]);f.flush()
            print(folder.name,epoch,'F1/recall',box[3],box[2],flush=True)
            if epoch>=4:sched.step()
            if (box[3],box[2])>best:
                best=(box[3],box[2]);be=epoch
                torch.save(dict(state=model.state_dict(),epoch=epoch,alpha=alpha,arch=arch),folder/'best.pt')
            if arch!='resnet18':
                torch.save(dict(state=model.state_dict(),epoch=epoch,arch=arch,opt=opt.state_dict(),
                    sched=sched.state_dict() if epoch>=4 else None,scaler=scaler.state_dict(),
                    random=random.getstate(),cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state()),folder/'last.tmp')
                os.replace(folder/'last.tmp',last)
            if epoch-be>=6:break
    print('BEST',folder.name,be,best,flush=True)
if __name__=='__main__':
    train=Samples('train');valid=Samples('valid')
    assert len(train)==12784 and len(valid)==3652
    for alpha in [0,.3]:run(alpha,train,valid)

