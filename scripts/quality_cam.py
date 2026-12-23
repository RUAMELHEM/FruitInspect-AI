from final_eval import load,out,root,torch,cv2,np,csv
import matplotlib.pyplot as plt
net=load('quality_convnext_tiny')
net.requires_grad_(False)
data=root/'data/roi'
fig,axes=plt.subplots(2,3,figsize=(10,6))
seen=set()
with (data/'index.csv').open() as f,(out/'gradcam.csv').open('w',newline='') as dest:
    w=csv.writer(dest)
    w.writerow(['file','species','truth','prediction','defect_logit'])
    for r in csv.DictReader(f):
        k=int(r['species'])
        if r['split']!='valid' or r['source']!='box' or r['quality']!='1' or k in seen:continue
        im=cv2.cvtColor(cv2.imread(str(data/'valid'/r['file'])),cv2.COLOR_BGR2RGB)
        x=torch.tensor(im,device='cuda').float()/255
        x=(x-x.new_tensor([.485,.456,.406]))/x.new_tensor([.229,.224,.225])
        h=net.body(x.permute(2,0,1)[None]).requires_grad_()
        scores=net.quality(net.shared(torch.cat([h.mean((2,3)),h.amax((2,3))],1)))[0]
        grad=torch.autograd.grad(scores[1],h)[0].mean((2,3),keepdim=True)
        cam=(h*grad).sum(1).relu()[0].detach().cpu().numpy()
        if cam.max()<=0:continue
        pred=scores.argmax().item()
        seen.add(k)
        w.writerow([r['file'],k,1,pred,scores[1].item()])
        axes[0,k].imshow(im)
        axes[0,k].set_title(['Elma','Muz','Portakal'][k]+'  •  Etiket kusurlu')
        axes[1,k].imshow(im)
        axes[1,k].imshow(cv2.resize(cam/cam.max(),(320,320)),cmap='inferno',alpha=.48,vmin=0,vmax=1)
        axes[1,k].set_title('Tahmin '+['sağlam','kusurlu'][pred])
        if len(seen)==3:break
assert len(seen)==3
for ax in axes.flat:ax.axis('off')
fig.tight_layout()
fig.savefig(out/'gradcam.png',dpi=150)
