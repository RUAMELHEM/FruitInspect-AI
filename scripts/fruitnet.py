from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet18
root=Path(__file__).resolve().parents[1]
class FruitQualityNet(nn.Module):
    def __init__(self,pretrained=True):
        super().__init__()
        net=resnet18(weights=None)
        if pretrained:net.load_state_dict(torch.load(root/'weights/resnet18-f37072fd.pth',map_location='cpu',weights_only=True))
        self.body=nn.Sequential(*list(net.children())[:-2])
        self.shared=nn.Sequential(nn.Linear(1024,256),nn.LayerNorm(256),nn.ReLU(),nn.Dropout(.30))
        self.quality=nn.Linear(256,2)
        self.species=nn.Linear(256,3)
        self.body.requires_grad_(False)
        self.tune=False
    def train(self,mode=True):
        super().train(mode)
        self.body.eval()
        if self.tune:self.body[-1].train(mode)
        return self
    def forward(self,x):
        h=self.body(x)
        z=self.shared(torch.cat([h.mean((2,3)),h.amax((2,3))],1))
        return self.quality(z),self.species(z)
def losses(outputs,q,s,w,alpha):
    a,b=outputs
    lq=F.cross_entropy(a.float(),q,weight=w)
    ls=F.cross_entropy(b.float(),s)
    return (lq+alpha*ls if alpha else lq),lq,ls
if __name__=='__main__':
    m=FruitQualityNet().cuda()
    x=torch.rand(4,3,320,320,device='cuda')
    q=torch.tensor([0,1,1,0],device='cuda');s=torch.tensor([0,2,1,0],device='cuda')
    for a in [0,.3]:
        m.zero_grad(set_to_none=True)
        m.tune=bool(a);m.body[-1].requires_grad_(m.tune);m.train()
        assert not m.body[1].training and m.body[-1].training==m.tune
        y=m(x)
        assert y[0].shape==(4,2) and y[1].shape==(4,3)
        l,u,v=losses(y,q,s,torch.ones(2,device='cuda'),a)
        assert torch.allclose(l,u+a*v)
        l.backward()
        assert (m.species.weight.grad is not None)==bool(a)
        assert (next(m.body[-1].parameters()).grad is not None)==bool(a)
        assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
        print(a,'OK')
