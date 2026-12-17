import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.model_selection import StratifiedKFold

class JointMixture:
    """One finite joint Gaussian mixture over (Y, all feature blocks).
    Common covariance across components; exact marginal posterior, conditional
    Gaussian sampling. All transformations learned solely on fit patients."""
    def __init__(self,x,y,k,shrink,scale,device,seed):
        self.m,self.d=x.shape[1:]; self.dev=torch.device(device)
        a=x.reshape(len(x),-1).astype(np.float64); self.loc=a.mean(0); self.sd=a.std(0).clip(.05)
        a=(a-self.loc)/self.sd
        means=[]; labels=[]; weights=[]; residual=[]
        for cls in (0,1):
            b=a[y==cls]; n=len(b)
            if not n: raise ValueError('Both classes required in fit partition')
            kk=min(k,max(1,n//4),len(np.unique(b,axis=0)))
            if kk==1: c=b.mean(0,keepdims=True); ix=np.zeros(n,int)
            else:
                km=KMeans(n_clusters=kk,n_init=5,random_state=seed+cls).fit(b);c=km.cluster_centers_;ix=km.labels_
            means.extend(c); labels.extend([cls]*len(c)); weights.extend((np.bincount(ix,minlength=len(c))+.5)/(n+.5*len(c))*n/len(a))
            residual.append(b-c[ix])
        r=np.concatenate(residual); cov=r.T@r/max(1,len(r)-len(means))
        cov=(1-shrink)*cov+shrink*np.diag(np.maximum(cov.diagonal(),.05))+.05*np.eye(a.shape[1])
        self.means=self.tensor(np.array(means));self.labels=self.tensor(labels)
        self.logweights=self.tensor(np.log(weights));self.cov=self.tensor(cov*scale)
        self.loc=self.tensor(self.loc);self.sd=self.tensor(self.sd);self.cache={};self.cond={}
    def tensor(self,x): return torch.as_tensor(x,device=self.dev,dtype=torch.float64)
    def standard(self,x): return (self.tensor(x).reshape(-1,self.m*self.d)-self.loc)/self.sd
    def indexes(self,s): return [j for i in range(self.m) if s&(1<<i) for j in range(i*self.d,(i+1)*self.d)]
    def marginal(self,s):
        if s not in self.cache:
            i=self.indexes(s)
            if i:
                cov=self.cov[i][:,i]; L=torch.linalg.cholesky(cov)
                inv=torch.cholesky_inverse(L); mu=self.means[:,i]
                self.cache[s]=(i,inv,mu,mu@inv, (mu@inv*mu).sum(-1))
            else:self.cache[s]=(i,None,None,None,None)
        return self.cache[s]
    def log_components(self,a,s):
        i,inv,mu,w,b=self.marginal(s)
        if not i:return self.logweights.expand(len(a),-1)
        # Terms shared by components cancel in posterior.
        return a[:,i]@w.T-.5*b+self.logweights
    def risk(self,a,s):
        return (self.log_components(a,s).softmax(-1)*self.labels).sum(-1)
    def conditional(self,s,t):
        if (s,t) not in self.cond:
            i=self.indexes(s); j=self.indexes(t&~s)
            cov=self.cov[j][:,j]
            if i:
                inv=self.marginal(s)[1];A=self.cov[j][:,i]@inv
                cov=cov-A@self.cov[i][:,j]
                shift=self.means[:,j]-self.means[:,i]@A.T
            else:A=None;shift=self.means[:,j]
            L=torch.linalg.cholesky((cov+cov.T)/2+1e-10*torch.eye(len(j),device=self.dev,dtype=cov.dtype))
            self.cond[s,t]=(i,j,A,shift,L)
        return self.cond[s,t]
    @torch.no_grad()
    def draw(self,a,s,t,n,g):
        assert s!=t and s&t==s
        i,j,A,shift,L=self.conditional(s,t)
        comp=torch.multinomial(self.log_components(a,s).softmax(-1),n,replacement=True,generator=g)
        b=shift[comp]
        if i:b=b+(a[:,i]@A.T)[:,None,:]
        b=b+torch.randn((len(a),n,len(j)),generator=g,device=self.dev,dtype=a.dtype)@L.T
        out=a[:,None,:].expand(-1,n,-1).clone();out[:,:,j]=b
        # Zero all blocks outside T; they are not used by either teacher.
        absent=self.indexes(((1<<self.m)-1)^t)
        if absent:out[:,:,absent]=0
        return out
    def raw(self,a):return (a*self.sd+self.loc).reshape(-1,self.m,self.d).float()

def selection_masks(m):
    # Fixed balanced panel, not chosen using outcomes.
    rng=np.random.default_rng(722)
    return sorted({0,(1<<m)-1}|{sum(1<<int(i) for i in rng.choice(m,c,replace=False)) for c in range(1,m) for _ in range(2)})

def choose(x,y,ids,device,seed,mixture=True,calibrated=True,diagonal=False):
    # Nested cross-validation of model hyperparameters. Each inner transform and
    # density uses only that inner training partition; refit on all ids afterward.
    if not calibrated:return (4 if mixture else 1,.8 if diagonal else .35,1.),[]
    masks=selection_masks(x.shape[1]);kfold=min(3,int(np.bincount(y[ids],minlength=2).min()))
    if kfold<2:raise ValueError('Insufficient inner minority subjects')
    splits=list(StratifiedKFold(kfold,shuffle=True,random_state=seed).split(ids,y[ids]))
    candidates=[(k,h,b) for k in ([1,4] if mixture else [1]) for h in ([1.] if diagonal else [.35,.85]) for b in [.75,1.5,3.]]
    records=[]
    for k,h,b in candidates:
        total=0.; count=0
        for tr,va in splits:
            fit=ids[tr]; val=ids[va];model=JointMixture(x[fit],y[fit],k,h,b,device,seed)
            a=model.standard(x[val]);r=torch.stack([model.risk(a,s) for s in masks],1).clamp(1e-8,1-1e-8)
            yy=model.tensor(y[val])[:,None];loss=-(yy*r.log()+(1-yy)*torch.log1p(-r))
            total+=float(loss.sum());count+=loss.numel()
        records.append(dict(k=k,shrink=h,scale=b,nll=total/count))
    best=min(records,key=lambda r:(r['nll'],r['k'],r['shrink'],r['scale']))
    return (best['k'],best['shrink'],best['scale']),records
