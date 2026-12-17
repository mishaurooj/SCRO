import torch
from torch import nn
from torch.nn import functional as F
from cardinal.model import crps

def mask(ids,m,device):
    return ((torch.as_tensor(ids,device=device).long()[...,None]>>torch.arange(m,device=device))&1).bool()

def nested(n,m,device,triple=False):
    a=torch.randint(0,4 if triple else 3,(n,m),device=device)
    def bad(a): return ~(a==2).any(-1) | (~(a==3).any(-1) if triple else torch.zeros(len(a),dtype=torch.bool,device=device))
    while bad(a).any(): a[bad(a)]=torch.randint(0,4 if triple else 3,(int(bad(a).sum()),m),device=device)
    s=a==1;t=a!=0
    return (s,(a==1)|(a==2),t) if triple else (s,t)

def panel(m,n,seed=975):
    g=torch.Generator().manual_seed(seed); full=2**m-1
    p={(0,full)}|{(1<<i,full) for i in range(m)}
    if m==8: p|={(15,255),(240,255)}|{((1<<i)|(1<<(i+4)),255) for i in range(4)}
    n=min(max(n,len(p)),3**m-2**m)
    while len(p)<n:
        a=torch.randint(0,3,(m,),generator=g); s=sum(1<<i for i in range(m) if a[i]==1); t=sum(1<<i for i in range(m) if a[i]!=0)
        if s!=t:p.add((s,t))
    return sorted(p)

def expand(x,mask):
    # [B,M,D], [N,M] -> [B,N,M,D]
    return x[:,None]*mask[None,:,:,None]

class Risk(nn.Module):
    def __init__(self,m,d,h,oracle=False):
        super().__init__();self.m=m;self.d=d;self.oracle=oracle
        self.net=nn.Sequential(nn.Linear(m*(d+1),h),nn.LayerNorm(h),nn.GELU(),nn.Dropout(.1),nn.Linear(h,h),nn.GELU())
        self.head=nn.Linear(h,1);self.register_buffer('temperature',torch.ones(()));self.register_buffer('bias',torch.zeros(()))
    def context(self,x,mask):
        a=expand(x,mask);return self.net(torch.cat([a.flatten(-2),mask[None].expand(len(x),-1,-1).float()],-1))
    def logits(self,x,mask):
        h=self.context(x,mask)
        if self.oracle:
            a=torch.linspace(.2,1.,self.m,device=x.device);l=torch.logit(x.new_tensor(.3))+(2*expand(x,mask)[...,0]*a).sum(-1)
        else:l=self.head(h).squeeze(-1)
        return l,h
    def forward(self,x,mask):
        l,h=self.logits(x,mask);return (l/self.temperature+self.bias).sigmoid().clamp(1e-5,1-1e-5),h

class Witness(nn.Module):
    def __init__(self,m,d,k=32,seed=101):
        super().__init__();g=torch.Generator().manual_seed(seed)
        self.register_buffer('w',torch.randn(m*d,k,generator=g)/(m*d)**.5)
        self.register_buffer('b',torch.rand(k,generator=g)*6.2831853)
    def forward(self,x,s):
        a=expand(x,s).flatten(-2);return torch.cat([torch.ones_like(a[...,:1]),(a@self.w+self.b).cos()*2**.5],-1)

def moment(w,res,unbiased=True):
    # Common transition masks across independent patients. U-statistic of conditional moment.
    if res.ndim==2:res=res[...,None]
    a=w[...,None]*res[...,None,:];n=len(a);mu=a.mean(0).square().mean()
    return (n*mu-a.square().mean())/(n-1) if unbiased and n>1 else mu

def tilt(a,r,v):
    a=a.float().clamp(-40,40);r=r.float().clamp(1e-5,1-1e-5);v=v.float()
    with torch.no_grad():
        lo=torch.full_like(r,-1e6);hi=-lo
        for _ in range(40):
            l=(lo+hi)/2;q=torch.softmax(a+l[...,None]*v,-1);b=(q*v).sum(-1)<r
            lo=torch.where(b,l,lo);hi=torch.where(b,hi,l)
        l=(lo+hi)/2
    q=torch.softmax(a+l[...,None]*v,-1);mu=(q*v).sum(-1);var=(q*(v-mu[...,None]).square()).sum(-1).clamp_min(1e-10)
    c=(r-mu)/var.detach();l=l+(c-c.detach())
    return torch.softmax(a+l[...,None]*v,-1)

def project(y,grid):
    v=y.clamp(0,1)*(len(grid)-1);lo=v.floor().long();hi=(lo+1).clamp_max(len(grid)-1)
    q=torch.zeros(*v.shape,len(grid),device=y.device);q.scatter_add_(-1,lo[...,None],(1-v+lo)[...,None]);q.scatter_add_(-1,hi[...,None],(v-lo)[...,None]);return q

class Revision(nn.Module):
    def __init__(self,m,h,k,variant):
        super().__init__();self.variant=variant;self.register_buffer('grid',torch.linspace(0,1,k))
        self.net=nn.Sequential(nn.Linear(h+2*m+1,h*2),nn.GELU(),nn.Linear(h*2,h),nn.GELU(),nn.Linear(h,1 if variant=='point' else k))
    def forward(self,h,s,t,r):
        ss=s[None].expand(len(h),-1,-1).float();tt=t[None].expand_as(ss).float()
        if self.variant=='no_target':tt=torch.zeros_like(tt)
        a=self.net(torch.cat([h,ss,tt,r[...,None]],-1))
        if self.variant=='point':return project(a.squeeze(-1).sigmoid(),self.grid)
        if self.variant in ('hard','coupled','calibrated','no_target','legacy_critic'):return tilt(a,r,self.grid)
        return a.softmax(-1)

def calibrate(q,r,grid,temp,mix,hard=True):
    if hard:
        q=tilt(q.clamp_min(1e-12).log()/temp,r,grid)
        end=torch.zeros_like(q);end[...,0]=1-r;end[...,-1]=r
        return (1-mix)*q+mix*end
    return (q.clamp_min(1e-12).log()/temp).softmax(-1)

class Completion(nn.Module):
    """Shared-feature conditional Gaussian or latent completion baseline; not official PRIMO/EDDI."""
    def __init__(self,m,d,h,variant):
        super().__init__();self.m=m;self.d=d;self.variant=variant;self.lat=8
        self.prior=nn.Sequential(nn.Linear(m*(d+2),h),nn.GELU(),nn.Linear(h,2*self.lat))
        self.posterior=nn.Sequential(nn.Linear(m*(d+2)+m*d,h),nn.GELU(),nn.Linear(h,2*self.lat))
        self.dec=nn.Sequential(nn.Linear(m*(d+2)+(0 if variant=='gaussian_mlp' else self.lat),h),nn.GELU(),nn.Linear(h,2*m*d))
    def cond(self,x,s,t):
        return torch.cat([expand(x,s).flatten(-2),s[None].expand(len(x),-1,-1).float(),t[None].expand(len(x),-1,-1).float()],-1)
    def params(self,cond,z=None):
        v=self.dec(cond if z is None else torch.cat([cond,z],-1));a,b=v.chunk(2,-1);return a,b.clamp(-4,2)
    def latent(self,cond,x=None):
        p,pl=self.prior(cond).chunk(2,-1);pl=pl.clamp(-4,2)
        if x is None:return p+torch.randn_like(p)*pl.exp(),0.
        q,ql=self.posterior(torch.cat([cond,x],-1)).chunk(2,-1);ql=ql.clamp(-4,2)
        kl=(pl-ql+(ql.mul(2).exp()+(q-p).square())/(2*pl.mul(2).exp())-.5).mean()
        return q+torch.randn_like(q)*ql.exp(),kl
    def loss(self,x,s,t,risk=None,y=None):
        c=self.cond(x,s,t);tar=expand(x,t).flatten(-2);miss=(t&~s).repeat_interleave(self.d,-1)[None]
        z,kl=(None,0.) if self.variant=='gaussian_mlp' else self.latent(c,tar)
        a,b=self.params(c,z);nll=(((tar-a).square()*(-2*b).exp()/2+b)*miss).sum()/miss.sum().clamp_min(1)/len(x)
        loss=nll+.05*kl
        if self.variant=='supervised_latent':
            # Prediction term on generated completions, using the SAME frozen risk teacher.
            fake=torch.where(miss,a,tar).reshape(len(x),len(s),self.m,self.d)
            for j in range(len(s)):
                p,_=risk(fake[:,j],t[j:j+1]);loss=loss+.5*F.binary_cross_entropy(p[:,0],y.float())/len(s)
        return loss
    @torch.no_grad()
    def distribution(self,x,s,t,risk,grid,draws):
        out=[]
        for j in range(len(s)):
            c=self.cond(x,s[j:j+1],t[j:j+1]).expand(-1,draws,-1)
            z=None if self.variant=='gaussian_mlp' else self.latent(c)[0]
            a,b=self.params(c,z);fake=(a+torch.randn_like(a)*b.exp()).reshape(len(x),draws,self.m,self.d)
            fake=torch.where(s[j][None,None,:,None],x[:,None],fake)
            p,_=risk(fake.flatten(0,1),t[j:j+1]);out.append(project(p.reshape(len(x),draws),grid).mean(1))
        return torch.stack(out,1)

class AutoregressiveCompletion(nn.Module):
    """Arbitrary conditional triangular Gaussian transform on missing blocks.
    Trained on random observed subsets and a random next block. An ACFlow-inspired
    baseline, not an official ACFlow reproduction. Sampling order is canonical.
    """
    def __init__(self,m,d,h):
        super().__init__();self.m=m;self.d=d
        self.net=nn.Sequential(nn.Linear(m*(d+2),h*2),nn.GELU(),nn.Linear(h*2,h),nn.GELU(),nn.Linear(h,2*d))
    def step(self,x,s,target):
        a=x*s[...,None];f=torch.cat([a.flatten(-2),s.float(),target.float()],-1)
        mu,ls=self.net(f).chunk(2,-1);return mu,ls.clamp(-4,2)
    def loss(self,x,s,t,risk=None,y=None):
        n=len(s);# choose one unobserved requested block per transition
        ix=torch.rand(n,self.m,device=x.device).masked_fill(~(t&~s),-1).argmax(-1)
        target=F.one_hot(ix,self.m).bool()[None].expand(len(x),-1,-1)
        xx=x[:,None].expand(-1,n,-1,-1);ss=s[None].expand(len(x),-1,-1)
        mu,ls=self.step(xx,ss,target);v=x[:,ix]
        return ((v-mu).square()*(-2*ls).exp()/2+ls).mean()
    @torch.no_grad()
    def distribution(self,x,s,t,risk,grid,draws):
        out=[]
        for j in range(len(s)):
            fake=x[:,None].expand(-1,draws,-1,-1).clone();obs=s[j].expand(len(x),draws,-1).clone()
            for k in torch.where(t[j]&~s[j])[0].tolist():
                one=torch.zeros_like(obs);one[...,k]=True;mu,ls=self.step(fake,obs,one)
                fake[...,k,:]=mu+torch.randn_like(mu)*ls.exp();obs[...,k]=True
            p,_=risk(fake.flatten(0,1),t[j:j+1]);out.append(project(p.reshape(len(x),draws),grid).mean(1))
        return torch.stack(out,1)

class NeighbourCompletion(nn.Module):
    """Nonparametric direct conditional risk distribution via observed-feature distances."""
    def __init__(self,train_x):
        super().__init__();self.register_buffer('train_x',train_x.detach().clone())
    @torch.no_grad()
    def distribution(self,x,s,t,risk,grid,draws):
        out=[]
        for j in range(len(s)):
            d=((x[:,None]-self.train_x[None]).square()*s[j][None,None,:,None]).mean((-1,-2))
            k=min(32,len(self.train_x));ds,ix=d.topk(k,largest=False);w=(-ds/(ds[:,-1:].clamp_min(.05))).softmax(-1)
            # Use known source signals and neighbours only for newly acquired blocks.
            fake=torch.where(s[j][None,None,:,None],x[:,None],self.train_x[ix]);r,_=risk(fake.flatten(0,1),t[j:j+1]);out.append((project(r.reshape(len(x),k),grid)*w[...,None]).sum(1))
        return torch.stack(out,1)

class LegacyCritic(nn.Module):
    def __init__(self,m,h,k):
        super().__init__();self.net=nn.Sequential(nn.Linear(h+3*m,h),nn.GELU(),nn.Linear(h,k-1))
    def forward(self,h,s,u,t):
        a=torch.cat([s,u,t],-1)[None].expand(len(h),-1,-1).float();return self.net(torch.cat([h,a],-1))

class ShrinkageGaussian(nn.Module):
    """Joint Gaussian completion on training features with fixed diagonal shrinkage."""
    def __init__(self,train_x):
        super().__init__();self.m,self.d=train_x.shape[1:];x=train_x.flatten(1);mu=x.mean(0);xc=x-mu;cov=xc.T@xc/max(len(x)-1,1)
        cov=.5*cov+.5*torch.diag(cov.diag().clamp_min(.01))+.001*torch.eye(cov.shape[0],device=x.device)
        self.register_buffer('mu',mu);self.register_buffer('cov',cov);self.factors={}
    @torch.no_grad()
    def distribution(self,x,s,t,risk,grid,draws):
        out=[];B=len(x);flat=x.flatten(1)
        for j in range(len(s)):
            key=(tuple(s[j].tolist()),tuple(t[j].tolist()));obs=s[j].repeat_interleave(self.d);miss=(t[j]&~s[j]).repeat_interleave(self.d)
            if key not in self.factors:
                cm=self.cov[miss][:,miss];w=None
                if obs.any():
                    cross=self.cov[miss][:,obs];w=torch.linalg.solve(self.cov[obs][:,obs],cross.T).T;cm=cm-w@cross.T
                L=torch.linalg.cholesky((cm+cm.T)/2+.001*torch.eye(int(miss.sum()),device=x.device));self.factors[key]=(w,L)
            w,L=self.factors[key];mean=self.mu[miss].expand(B,-1)
            if w is not None:mean=mean+(flat[:,obs]-self.mu[obs])@w.T
            fake=flat[:,None].expand(-1,draws,-1).clone();fake[...,miss]=mean[:,None]+torch.randn(B,draws,int(miss.sum()),device=x.device)@L.T
            p,_=risk(fake.reshape(B*draws,self.m,self.d),t[j:j+1]);out.append(project(p.reshape(B,draws),grid).mean(1))
        return torch.stack(out,1)
