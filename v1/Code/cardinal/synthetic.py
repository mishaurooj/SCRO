"""Known Bayes posterior, conditionally independent Gaussian observations."""
from pathlib import Path
import torch
import pandas as pd
from .model import Revision,Critic,sample_pairs,sample_triples,crps
from .train import seed_all

def posterior(x,m):
    # Y~Bernoulli(.3); X_j|Y~N((2Y-1)*a_j,1).
    a=torch.linspace(.2,1.,8,device=x.device)
    return (torch.logit(x.new_tensor(.3))+(2*x[:,None,:]*a*m).sum(-1)).sigmoid()

def context(x,m):
    return (x[:,None,:]*m).float()

def run(args,device):
    seed_all(args.seed);n=args.n
    a=torch.linspace(.2,1.,8,device=device)
    y=(torch.rand(n+1000,device=device)<.3).float()
    x=(2*y[:,None]-1)*a+torch.randn(n+1000,8,device=device)
    scores=[]
    for variant in ("unconstrained","soft","hard","coupled"):
        seed_all(args.seed)
        rev=Revision(8,65,variant).to(device);critic=Critic(8,65).to(device)
        opt=torch.optim.AdamW(rev.parameters(),lr=.001);co=torch.optim.AdamW(critic.parameters(),lr=.001)
        for ep in range(args.epochs):
            for ix in torch.randperm(n,device=device).split(128):
                xx=x[ix];s,t=sample_pairs(len(ix),8,device)
                r=posterior(xx,s);rt=posterior(xx,t)
                q=rev(context(xx,s),s,t,r);loss=crps(q,rt,rev.grid).mean()
                if variant=="soft": loss+=((q*rev.grid).sum(-1)-r).square().mean()
                if variant=="coupled":
                    s,u,t=sample_triples(len(ix),8,device);hs=context(xx,s)
                    qs=rev(hs,s,t,posterior(xx,s));qu=rev(context(xx,u),u,t,posterior(xx,u))
                    d=(qs.cumsum(-1)-qu.cumsum(-1))[...,:-1]
                    c=critic(hs,s,u,t);cl=(c-d.detach()).square().mean()
                    co.zero_grad();cl.backward();co.step()
                    with torch.no_grad(): c=critic(hs,s,u,t)
                    loss+=.1*(2*c*d-c.square()).mean()
                opt.zero_grad();loss.backward();opt.step()
        rev.eval()
        # For each observed x_S, draw independent future observations from exact conditional law.
        seed_all(1234);out=[]
        with torch.no_grad():
            for xx in x[n:].split(50):
                s,t=sample_pairs(len(xx),4,device);r=posterior(xx,s)
                q=rev(context(xx,s),s,t,r);rt=posterior(xx,t)
                draws=512
                yy=(torch.rand(*r.shape,draws,device=device)<r[...,None]).float()
                future=(2*yy[...,None]-1)*a+torch.randn(*r.shape,draws,8,device=device)
                l=torch.logit(r.clamp(1e-6,1-1e-6))[...,None]+(2*future*a*(t&~s)[...,None,:]).sum(-1)
                truth=l.sigmoid()
                cdf=(truth[...,None]<=rev.grid[:-1]).float().mean(-2)
                pred=q.cumsum(-1)[...,:-1]
                out.append(torch.stack([crps(q,rt,rev.grid).mean(),(pred-cdf).square().mean(),
                                        ((q*rev.grid).sum(-1)-r).abs().mean()]))
        m=torch.stack(out).mean(0).cpu().tolist()
        scores.append(dict(variant=variant,crps=m[0],oracle_cdf_mse=m[1],mean_error=m[2]))
        print(scores[-1],flush=True)
    p=Path(args.out);p.mkdir(parents=True,exist_ok=True);pd.DataFrame(scores).to_csv(p/"synthetic.csv",index=False)
