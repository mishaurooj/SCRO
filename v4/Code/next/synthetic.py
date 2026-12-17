"""Non-Gaussian stress tests; no claim of analytic oracle for these tasks."""
import argparse
import numpy as np
from sklearn.model_selection import StratifiedKFold
from cardinal_v2.data import save
def generate(out,n,kind):
    rng=np.random.default_rng(2026)
    if kind=='xor':
        x=rng.normal(size=(n,8));p=np.where((x[:,0]>0)^(x[:,1]>0),.9,.1);y=rng.binomial(1,p)
        x[:,2:]+=y[:,None]*.25
    else:
        y=rng.binomial(1,.3,n);g=rng.choice([-1.,1.],n)
        x=(2*y[:,None]-1)*np.linspace(.2,1,8)+g[:,None]*np.linspace(-1,1,8)+rng.standard_t(4,size=(n,8))*.6
    fold=np.empty(n,int)
    for i,(_,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=2026).split(x,y)):fold[te]=i
    save(out,x[...,None],y,fold,[f'{kind}{i}' for i in range(n)],[f'X{i}' for i in range(8)],f'synthetic_{kind}_stress')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--n',type=int,default=6000);p.add_argument('--kind',choices=['xor','mixture'],required=True);a=p.parse_args();generate(a.out,a.n,a.kind)
