"""Joint-posterior SCRO: shared Gaussian class model, analytic revision law.
All projections, moments and hyperparameters use outer-training partitions only.
The continuous law obeys the distributional tower property under the fitted joint
model, not necessarily under the real data-generating distribution.
"""
import math
import numpy as np
import torch
from torch import nn
from scipy.special import expit
from .model import mask, expand, tilt

class JointRisk(nn.Module):
    def __init__(self,m,d,h,rank):
        super().__init__();self.m=m;self.d=d;self.h=h;self.rank=rank;self.oracle=False
        self.register_buffer('proj',torch.zeros(m,d,rank));self.register_buffer('center',torch.zeros(m,d))
        self.register_buffer('coef',torch.zeros(2**m,m*rank));self.register_buffer('intercept',torch.zeros(2**m))
        self.register_buffer('information',torch.zeros(2**m));self.register_buffer('prior',torch.tensor(.5))
        self.register_buffer('context_proj',torch.randn(m*(rank+1),h)/(m*(rank+1))**.5)
    def ids(self,s):return (s.long()*(2**torch.arange(self.m,device=s.device))).sum(-1)
    def logits(self,x,s):
        z=torch.einsum('bmd,mdr->bmr',x-self.center,self.proj)
        i=self.ids(s);l=z.flatten(1)@self.coef[i].T+self.intercept[i]
        # Missing blocks are zeroed before the deterministic context map.
        h=torch.cat([expand(z,s).flatten(-2),s[None].expand(len(x),-1,-1).float()],-1)@self.context_proj
        return l,h
    def forward(self,x,s):
        l,h=self.logits(x,s);return l.sigmoid().clamp(1e-5,1-1e-5),h
    def gain(self,s,t):return (self.information[self.ids(t)]-self.information[self.ids(s)]).clamp_min(0)

def projection(x,y,rank):
    """One regularized supervised direction plus orthogonal principal directions."""
    m,d=x.shape[1:];p=[];center=x.mean(0)
    for j in range(m):
        z=x[:,j]-center[j];cov=z.T@z/max(len(z)-1,1);delta=z[y==1].mean(0)-z[y==0].mean(0)
        cov=.65*cov+.35*np.diag(np.maximum(np.diag(cov),.05))+.05*np.eye(d)
        direction=np.linalg.solve(cov,delta);norm=np.linalg.norm(direction)
        eig=np.linalg.eigh(z.T@z)[1][:,::-1]
        basis=[direction/norm] if norm>1e-9 else []
        for v in eig.T:
            if len(basis)>=rank:break
            v=v.copy()
            for b in basis:v-=b*np.dot(b,v)
            if np.linalg.norm(v)>1e-8:basis.append(v/np.linalg.norm(v))
            if len(basis)>=rank:break
        q=np.stack(basis[:rank],axis=1);q/=np.maximum((z@q).std(0),.1)
        p.append(q)
    return np.asarray(p),center

def fit_joint(x,y,fit,val,h,rank):
    """Select covariance shrinkage and separation on independent risk validation.
    Separation is a single joint-model parameter; no independent mask calibrators.
    """
    xx=x.detach().cpu().numpy().astype('float64');yy=y.cpu().numpy();m,d=xx.shape[1:];rank=min(rank,d)
    p,center=projection(xx[fit],yy[fit],rank);z=np.einsum('bmd,mdr->bmr',xx-center,p).reshape(len(xx),-1)
    fitz=z[fit];yf=yy[fit];prior=yf.mean();base=np.log(prior/(1-prior));means=np.stack([fitz[yf==j].mean(0) for j in (0,1)])
    mid=means.mean(0);delta=means[1]-means[0];res=fitz-means[yf.astype(int)];cov=res.T@res/max(len(fitz)-2,1)
    best=None;ids=np.arange(2**m);bits=((ids[:,None]>>np.arange(m))&1).astype(bool);counts=bits.sum(1)
    # Equal importance for observation counts, preventing the central lattice from dominating.
    weights=1/np.bincount(counts)[counts];weights/=weights.sum()
    for shrink in (.1,.35,.65,.9):
        sig=(1-shrink)*cov+shrink*np.diag(np.maximum(cov.diagonal(),.03))+.03*np.eye(m*rank)
        coef=np.zeros((len(ids),m*rank));info=np.zeros(len(ids))
        for k,b in enumerate(bits):
            obs=np.repeat(b,rank)
            if obs.any():
                w=np.linalg.solve(sig[np.ix_(obs,obs)],delta[obs]);coef[k,obs]=w;info[k]=delta[obs]@w
        for scale in (.25,.5,.75,1.,1.25,1.5):
            w=coef*scale;bias=base-w@mid;logits=z[val]@w.T+bias
            loss=np.mean((np.logaddexp(0,logits)-yy[val,None]*logits)@weights)
            if best is None or loss<best[0]:best=(loss,shrink,scale,w.copy(),bias.copy(),info*scale**2)
    loss,shrink,scale,w,bias,info=best
    model=JointRisk(m,d,h,rank).to(x.device)
    with torch.no_grad():
        for name,value in [('proj',p),('center',center),('coef',w),('intercept',bias),('information',info),('prior',prior)]:getattr(model,name).copy_(torch.as_tensor(value,device=x.device,dtype=torch.float32))
    print('joint risk validation NLL',float(loss),'prior',float(prior),'shrinkage',shrink,'separation',scale,'rank',rank,flush=True)
    return model.eval().requires_grad_(False)

@torch.no_grad()
def analytic(model,r,s,t,grid,repair=True):
    """Class-mixture normal log-odds law. Discretize at cell midpoints.
    Exact continuous law, grid approximation optionally tilted to exact mean.
    """
    if getattr(model,'oracle',False):
        a=torch.linspace(.2,1,model.m,device=r.device);gain=4*((t&~s)*a.square()).sum(-1)
    elif isinstance(model,JointRisk):gain=model.gain(s,t)
    else:raise ValueError('Analytic SCRO requires joint or synthetic oracle risk')
    z=torch.logit(r.clamp(1e-7,1-1e-7));gain=gain[None,:,None];sd=gain.sqrt().clamp_min(1e-7);edges=torch.logit((grid[:-1]+grid[1:])/2)
    c0=torch.special.ndtr((edges-z[...,None]+gain/2)/sd);c1=torch.special.ndtr((edges-z[...,None]-gain/2)/sd)
    c=(1-r[...,None])*c0+r[...,None]*c1
    c=torch.cat([torch.zeros_like(c[...,:1]),c,torch.ones_like(c[...,:1])],-1);q=c.diff(dim=-1).clamp_min(0);q=q/q.sum(-1,keepdim=True)
    from .model import project
    q=torch.where(gain<1e-10,project(r,grid),q)
    return tilt(q.clamp_min(1e-12).log(),r,grid) if repair else q

class StackedRevision(nn.Module):
    """Three mean-matched experts: analytic, direct, and conditional neighbours.
    Weights are learned only on the disjoint distribution-calibration partition.
    The stack preserves the mean, not necessarily the exact distributional tower.
    """
    def __init__(self,direct,neighbour,include_analytic=True):
        super().__init__();self.direct=direct;self.neighbour=neighbour;self.include_analytic=include_analytic
    @torch.no_grad()
    def components(self,model,x,s,t,grid,draws):
        r,h=model(x,s);q=self.direct(h,s,t,r);n=self.neighbour.distribution(x,s,t,model,grid,draws)
        n=tilt(n.clamp_min(1e-12).log(),r,grid)
        return torch.stack(([analytic(model,r,s,t,grid)] if self.include_analytic else [])+[q,n],dim=-2)

def simplex_fit(q,y,grid):
    """Globally minimize validation CRPS of a convex mixture (small exact QP).
    Inputs: [patient,pair,expert,grid]. No evaluation labels enter this fit.
    """
    from scipy.optimize import minimize
    c=q.double().cumsum(-1)[...,:-1];left=grid[:-1].double();right=grid[1:].double();width=right-left
    # Integral of (weighted CDF - outcome step)^2, quadratic in weights.
    a=torch.einsum('...ik,...jk,k->ij',c,c,width)/(c.shape[0]*c.shape[1])
    after=width-(y.double()[...,None]-left).clamp_min(0).minimum(width)
    b=torch.einsum('...ik,...k->i',c,after)/(c.shape[0]*c.shape[1])
    A=a.cpu().numpy();B=b.cpu().numpy();k=len(B);init=np.ones(k)/k
    f=lambda w: float(w@A@w-2*B@w)
    sol=minimize(f,init,jac=lambda w:2*(A@w-B),bounds=[(0,1)]*k,constraints=[{'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones(k)}],method='SLSQP',options={'ftol':1e-12,'maxiter':200})
    if not sol.success or not np.isfinite(sol.x).all():raise RuntimeError('Validation simplex optimization failed: '+sol.message)
    w=np.maximum(sol.x,0);return tuple((w/w.sum()).tolist())
