import numpy as np
import pandas as pd
import torch
from .model import masks_from_ids,crps
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,log_loss
from pathlib import Path

def pairs(seed,n):
    # Deterministic evaluation panel, common to every variant and fold.
    rng=np.random.default_rng(seed)
    p={(0,255),(15,255),(240,255)}
    for i in range(4):
        a=(1<<i)|(1<<(i+4));p.add((a,255))
        for j in range(4):
            if i!=j: p.add((a,a|(1<<j)|(1<<(j+4))))
    while len(p)<n:
        a=rng.integers(0,3,8);s=int(sum((a==1)*(2**np.arange(8))));t=int(sum((a!=0)*(2**np.arange(8))))
        if s!=t:p.add((s,t))
    return sorted(p)

@torch.no_grad()
def gaussian_dist(model,z,s,t,train_z,grid,draws=64):
    # Empirical Gaussian conditional model in frozen embedding space.
    # PCA-like low dimensional projection is avoided; shrink covariance for stability.
    # Fit conditionals for each mask using complete training embeddings ONLY.
    B,N,_=s.shape;D=z.shape[-1];out=[]
    X=train_z.to(z.device).reshape(len(train_z),-1)
    mu=X.mean(0);xc=X-mu;cov=xc.T@xc/max(len(X)-1,1)
    cov=.8*cov+.2*torch.diag(cov.diag().clamp_min(1e-4))+1e-4*torch.eye(cov.shape[0],device=z.device)
    for j in range(N):
        obs=s[0,j].repeat_interleave(D);miss=(t[0,j]&~s[0,j]).repeat_interleave(D)
        cm=cov[miss][:,miss];mean=mu[miss].expand(B,-1)
        if obs.any():
            cross=cov[miss][:,obs]
            w=torch.linalg.solve(cov[obs][:,obs],cross.T).T
            mean=mean+(z.reshape(B,-1)[:,obs]-mu[obs])@w.T
            cm=cm-w@cross.T
        L=torch.linalg.cholesky((cm+cm.T)/2+1e-3*torch.eye(int(miss.sum()),device=z.device))
        fake=z.reshape(B,1,-1).expand(-1,draws,-1).clone()
        fake[:,:,miss]=mean[:,None]+torch.randn(B,draws,int(miss.sum()),device=z.device)@L.T
        m=t[:,j,None,:].expand(-1,draws,-1).reshape(B*draws,1,8)
        l,_=model.predict(fake.reshape(B*draws,8,D),m)
        v=l.sigmoid().reshape(B,draws)*(len(grid)-1)
        lo=v.floor().long().clamp(0,len(grid)-1);hi=(lo+1).clamp_max(len(grid)-1)
        q=torch.zeros(B,len(grid),device=z.device)
        q.scatter_add_(1,lo,(1-(v-lo))/draws);q.scatter_add_(1,hi,(v-lo)/draws)
        out.append(q)
    return torch.stack(out,1)

@torch.no_grad()
def evaluate(model,rev,z,risk,rows,variant,args,device,run,train_z):
    records=[]; panel=pairs(975,args.eval_pairs)
    grid=torch.linspace(0,1,args.grid,device=device)
    for a in range(0,len(z),args.batch):
        zz=z[a:a+args.batch].to(device); rr=risk[a:a+len(zz)].to(device)
        for j in range(0,len(panel),8):
            pp=panel[j:j+8];si,ti=zip(*pp)
            s=masks_from_ids(si,device)[None].expand(len(zz),-1,-1)
            t=masks_from_ids(ti,device)[None].expand_as(s)
            rs=rr[:,list(si)];rt=rr[:,list(ti)]
            _,h=model.predict(zz,s)
            if variant=="risk_only":
                q=None
            elif variant=="gaussian": q=gaussian_dist(model,zz,s,t,train_z,grid)
            else: q=rev(h,s,t,rs)
            if q is None:
                mean=lo=hi=rs;score=(rt-rs).abs();cross=(rs>=args.threshold).float()
            else:
                c=q.cumsum(-1);mean=(q*grid).sum(-1);score=crps(q,rt,grid)
                lo=grid[(c<.05).sum(-1).clamp_max(len(grid)-1)]
                hi=grid[(c<.95).sum(-1).clamp_max(len(grid)-1)]
                cross=q[...,grid>=args.threshold].sum(-1)
            arrays=[v.cpu().numpy() for v in (rs,rt,mean,score,lo,hi,cross)]
            for i in range(len(zz)):
                row=rows[a+i]
                for k,(ss,tt) in enumerate(pp):
                    r,tar,mu,sc,l,u,prob=[v[i,k].item() for v in arrays]
                    records.append(dict(pid=row["pid"],fold=row["fold"],y=row["y"],s=ss,t=tt,risk=r,refined=tar,
                        mean=mu,crps=sc,low=l,high=u,coverage=int(l<=tar<=u),width=u-l,
                        mean_error=mu-r,realized_residual=tar-r,threshold_brier=(prob-float(tar>=args.threshold))**2))
    df=pd.DataFrame(records);df.to_csv(run/f"predictions_{variant}.csv",index=False)
    # All 256 masks saved independently of the transition panel.
    wide=pd.DataFrame(risk.numpy(),columns=[f"mask_{i}" for i in range(256)])
    wide.insert(0,"y",[r["y"] for r in rows]);wide.insert(0,"fold",[r["fold"] for r in rows]);wide.insert(0,"pid",[r["pid"] for r in rows])
    wide.to_csv(run/f"risks_{'no_site' if variant=='no_site' else 'site'}.csv",index=False)
    # Held-out conditional diagnostics, grouped by source/target mask and risk bin.
    df["risk_bin"]=pd.cut(df.risk, bins=np.linspace(0,1,6),include_lowest=True)
    diag=df.groupby(["fold","s","t","risk_bin"],observed=True).agg(
        n=("pid","size"),conditional_mean_residual=("realized_residual","mean"),
        conditional_distribution_mean_error=("mean_error","mean")).reset_index()
    diag.to_csv(run/f"conditional_{variant}.csv",index=False)
    if rev is not None:
        # Fixed nested triples; evaluate residual conditional on source-risk bins.
        # This is a coarse diagnostic, not a proof of conditional equality.
        triples=[(0,1,255),(15,31,255),(240,241,255),(17,51,255),(34,102,255)]
        entries=[]
        for ss,uu,tt in triples:
            for a in range(0,len(z),args.batch):
                zz=z[a:a+args.batch].to(device); rr=risk[a:a+len(zz)].to(device)
                s,u,t=[masks_from_ids([v],device)[None].expand(len(zz),-1,-1) for v in (ss,uu,tt)]
                _,hs=model.predict(zz,s);_,hu=model.predict(zz,u)
                qs=rev(hs,s,t,rr[:,ss,None]);qu=rev(hu,u,t,rr[:,uu,None])
                residual=(qs.cumsum(-1)-qu.cumsum(-1))[:,0,:-1].cpu().numpy()
                for i,dv in enumerate(residual):
                    entries.append((rows[a+i]["fold"],ss,uu,tt,min(4,int(rr[i,ss].item()*5)),dv))
        groups={}
        for f,ss,uu,tt,b,dv in entries: groups.setdefault((f,ss,uu,tt,b),[]).append(dv)
        pd.DataFrame([dict(fold=k[0],s=k[1],u=k[2],t=k[3],risk_bin=k[4],n=len(v),
            conditional_cdf_mse=float(np.square(np.mean(v,axis=0)).mean())) for k,v in groups.items()]).to_csv(
            run/f"cdf_coherence_{variant}.csv",index=False)
    print(variant,"held-out mean CRPS",df[df.fold!=5].crps.mean(),flush=True)

def metrics(d):
    # Transition metrics are patient-weighted; all patients share the same panel.
    y=d.y.to_numpy();r=d.risk.to_numpy()
    return dict(crps=float(d.crps.mean()),coverage90=float(d.coverage.mean()),width90=float(d.width.mean()),
        constraint_mae=float(d.mean_error.abs().mean()),mean_realized_residual=float(d.realized_residual.mean()),
        threshold_brier=float(d.threshold_brier.mean()),brier=float(brier_score_loss(y,r)),
        nll=float(log_loss(y,r,labels=[0,1])),
        auroc=float(roc_auc_score(y,r)) if len(set(y))==2 else float("nan"),
        auprc=float(average_precision_score(y,r)) if len(set(y))==2 else float("nan"))

def summarize(out,bootstrap=300):
    out=Path(out); result=[]; rng=np.random.default_rng(100)
    for seed_dir in sorted(out.glob("seed_*")):
        for variant in sorted({p.stem.removeprefix("predictions_") for p in seed_dir.glob("fold_*/predictions_*.csv")}):
            paths=sorted(seed_dir.glob(f"fold_*/predictions_{variant}.csv"))
            ds=[pd.read_csv(p,dtype={"pid":str}) for p in paths]
            # External models are separately evaluated: do not count five copies as independent patients.
            splits={"development_oof":pd.concat([d[d.fold!=5] for d in ds],ignore_index=True)}
            splits.update({f"community_{p.parent.name}":d[d.fold==5] for p,d in zip(paths,ds)})
            for split,d in splits.items():
                if d.empty: continue
                for group,g in [("all_transitions",d),("ECG_to_full",d[(d.s==15)&(d.t==255)]),("PCG_to_full",d[(d.s==240)&(d.t==255)])]:
                    if g.empty: continue
                    m=metrics(g); groups=list(g.groupby("pid",sort=False).indices.values())
                    vals=[]
                    for _ in range(bootstrap):
                        idx=np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))])
                        vals.append(float(g.crps.iloc[idx].mean()))
                    result.append(dict(seed=seed_dir.name,variant=variant,split=split,group=group,patients=len(groups),
                        folds=len(paths),**m,crps_ci_low=np.quantile(vals,.025) if vals else np.nan,
                        crps_ci_high=np.quantile(vals,.975) if vals else np.nan))
    pd.DataFrame(result).to_csv(out/"summary.csv",index=False)
    print("Saved",out/"summary.csv")
