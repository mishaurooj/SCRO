import torch
from torch import nn
import torch.nn.functional as F

def masks_from_ids(ids,device=None):
    ids=torch.as_tensor(ids,device=device,dtype=torch.long)
    return ((ids[...,None] >> torch.arange(8,device=ids.device))&1).bool()

def sample_pairs(b,n,device):
    # Uniform over proper nested pairs; empty source is allowed.
    a=torch.randint(0,3,(b,n,8),device=device)
    s=a==1; t=a!=0
    bad=(s==t).all(-1)
    while bad.any():
        a[bad]=torch.randint(0,3,(int(bad.sum()),8),device=device)
        s=a==1;t=a!=0;bad=(s==t).all(-1)
    return s,t

def sample_triples(b,n,device):
    a=torch.randint(0,4,(b,n,8),device=device)
    s=a==1;u=(a==1)|(a==2);t=a!=0
    bad=(s==u).all(-1)|(u==t).all(-1)
    while bad.any():
        a[bad]=torch.randint(0,4,(int(bad.sum()),8),device=device)
        s=a==1;u=(a==1)|(a==2);t=a!=0
        bad=(s==u).all(-1)|(u==t).all(-1)
    return s,u,t

class WaveEncoder(nn.Module):
    def __init__(self,d):
        super().__init__()
        layers=[]; inc=1
        for c,k,stride in [(24,15,4),(48,9,4),(64,7,4),(96,5,2)]:
            layers += [nn.Conv1d(inc,c,k,stride=stride,padding=k//2,bias=False),
                       nn.GroupNorm(8,c),nn.GELU()]
            inc=c
        self.net=nn.Sequential(*layers,nn.AdaptiveAvgPool1d(1),nn.Flatten(),nn.Linear(96,d))
    def forward(self,x):
        b,s,w,l=x.shape
        return self.net(x.reshape(b*s*w,1,l)).reshape(b,s,w,-1).mean(2)

class RiskModel(nn.Module):
    def __init__(self,d=128,site=True):
        super().__init__()
        self.d=d;self.site=site
        self.ecg=WaveEncoder(d);self.pcg=WaveEncoder(d)
        self.mod=nn.Embedding(2,d);self.loc=nn.Embedding(4,d)
        self.cls=nn.Parameter(torch.zeros(1,1,d))
        self.set=nn.TransformerEncoder(nn.TransformerEncoderLayer(d,4,2*d,.1,
            batch_first=True,norm_first=True),2,enable_nested_tensor=False)
        self.head=nn.Linear(d,1)
    def embed(self,e,p):
        return torch.cat([self.ecg(e),self.pcg(p)],dim=1)
    def context(self,z,mask):
        # z [B,8,D], mask [B,N,8]. Missing values are zeroed BEFORE attention.
        b,n,_=mask.shape
        x=z[:,None].expand(-1,n,-1,-1).reshape(b*n,8,self.d)
        m=mask.reshape(b*n,8)
        x=x+self.mod(torch.arange(8,device=z.device)//4)
        if self.site: x=x+self.loc(torch.arange(8,device=z.device)%4)
        x=x.masked_fill(~m[...,None],0)
        x=torch.cat([self.cls.expand(b*n,-1,-1),x],1)
        padding=torch.cat([torch.zeros(b*n,1,dtype=torch.bool,device=z.device),~m],1)
        h=self.set(x,src_key_padding_mask=padding)[:,0].reshape(b,n,self.d)
        return h
    def predict(self,z,mask):
        h=self.context(z,mask)
        return self.head(h).squeeze(-1),h

def tilt(logits,mean,grid):
    # Stable FP32 bisection; implicit gradient through the root.
    a=logits.float();v=grid.float();r=mean.float().clamp(1e-5,1-1e-5)
    with torch.no_grad():
        lo=torch.full_like(r,-1.);hi=torch.full_like(r,1.)
        def avg(l): return (torch.softmax(a+l[...,None]*v,-1)*v).sum(-1)
        for _ in range(20):
            lo=torch.where(avg(lo)>r,lo*2,lo); hi=torch.where(avg(hi)<r,hi*2,hi)
        for _ in range(36):
            mid=(lo+hi)/2; small=avg(mid)<r
            lo=torch.where(small,mid,lo);hi=torch.where(small,hi,mid)
        l=(lo+hi)/2
    q=torch.softmax(a+l[...,None]*v,-1);mu=(q*v).sum(-1)
    var=(q*(v-mu[...,None]).square()).sum(-1).clamp_min(1e-12)
    # Forward unchanged; gradient equals implicit derivative of mean equation.
    correction=(r-mu)/var.detach()
    l=l+correction-correction.detach()
    return torch.softmax(a+l[...,None]*v,-1)

class Revision(nn.Module):
    def __init__(self,d=128,k=65,variant="coupled"):
        super().__init__();self.variant=variant
        self.register_buffer("grid",torch.linspace(0,1,k))
        self.net=nn.Sequential(nn.Linear(d+17,2*d),nn.GELU(),nn.Dropout(.1),
            nn.Linear(2*d,d),nn.GELU(),nn.Linear(d,1 if variant=="point" else k))
    def forward(self,h,s,t,r):
        tt=t.float() if self.variant!="no_target" else torch.zeros_like(t,dtype=h.dtype)
        a=self.net(torch.cat([h,s.float(),tt,r[...,None]],-1))
        if self.variant=="point":
            v=a.squeeze(-1).sigmoid()*(len(self.grid)-1)
            lo=v.floor().long();hi=(lo+1).clamp_max(len(self.grid)-1)
            q=torch.zeros(*v.shape,len(self.grid),device=v.device)
            q.scatter_add_(-1,lo[...,None],(1-v+lo)[...,None])
            q.scatter_add_(-1,hi[...,None],(v-lo)[...,None])
            return q
        if self.variant in ("hard","coupled","no_target","no_site"):
            return tilt(a,r,self.grid)
        return torch.softmax(a.float(),-1)

def crps(q,y,grid):
    # Exact integral for a discrete predictive CDF on [0,1].
    f=q.cumsum(-1)[...,:-1];left=grid[:-1];right=grid[1:]
    w=(y[...,None]-left).clamp_min(0).minimum(right-left)
    return (w*f.square()+(right-left-w)*(f-1).square()).sum(-1)

class Critic(nn.Module):
    def __init__(self,d,k):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(d+24,d),nn.GELU(),nn.Linear(d,k-1))
    def forward(self,h,s,u,t):
        return self.net(torch.cat([h,s.float(),u.float(),t.float()],-1))
