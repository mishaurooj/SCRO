import json, random, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .data import load
from .model import RiskModel, Revision, Critic, masks_from_ids, sample_pairs, sample_triples, crps

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def batches(ids,b,shuffle=True):
    ids=np.array(ids)
    if shuffle: ids=np.random.permutation(ids)
    for i in range(0,len(ids),b): yield ids[i:i+b]

def raw(e,p,ids,device):
    return (torch.as_tensor(np.array(e[ids]),device=device),
            torch.as_tensor(np.array(p[ids]),device=device))

def bits(m):
    return (m.long()*(2**torch.arange(8,device=m.device))).sum(-1)

def make_risk(e,p,y,ids,args,device,site=True):
    m=RiskModel(args.dim,site).to(device)
    opt=torch.optim.AdamW(m.parameters(),lr=args.lr,weight_decay=1e-4)
    scaler=torch.amp.GradScaler("cuda",enabled=device.type=="cuda")
    for epoch in range(args.risk_epochs):
        m.train(); losses=[]
        for ix in batches(ids,args.batch):
            x,w=raw(e,p,ix,device)
            target=torch.as_tensor(y[ix],device=device,dtype=torch.float32)
            s,t=sample_pairs(len(ix),args.masks,device)
            # Include all signals and empty prior in every batch.
            mask=torch.cat([s,t,torch.ones_like(s[:,:1]),torch.zeros_like(s[:,:1])],1)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=device.type=="cuda",dtype=torch.float16):
                logits,_=m.predict(m.embed(x,w),mask)
                loss=F.binary_cross_entropy_with_logits(logits,target[:,None].expand_as(logits))
            scaler.scale(loss).backward();scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.parameters(),5)
            scaler.step(opt);scaler.update();losses.append(float(loss.detach()))
        if epoch==0 or (epoch+1)%10==0: print("risk epoch",epoch+1,"loss",round(np.mean(losses),5),flush=True)
    return m.eval()

@torch.no_grad()
def cache(m,e,p,ids,args,device):
    z=[]; risks=[]
    for ix in batches(ids,args.batch,False):
        x,w=raw(e,p,ix,device);emb=m.embed(x,w)
        z.append(emb.cpu())
        vals=[]
        for a in range(0,256,32):
            mask=masks_from_ids(torch.arange(a,a+32,device=device))[None].expand(len(ix),-1,-1)
            r,_=m.predict(emb,mask)
            vals.append(r.sigmoid().cpu())
        risks.append(torch.cat(vals,1))
    return torch.cat(z),torch.cat(risks)

def pred(model,z,mask):
    with torch.no_grad():
        l,h=model.predict(z,mask)
    return l.sigmoid(),h

def fit_revision(model,z,oof,args,device,variant):
    rev=Revision(args.dim,args.grid,variant).to(device)
    crit=Critic(args.dim,args.grid).to(device)
    opt=torch.optim.AdamW(rev.parameters(),lr=args.lr,weight_decay=1e-4)
    co=torch.optim.AdamW(crit.parameters(),lr=args.lr)
    model.eval()
    for epoch in range(args.rev_epochs):
        rev.train();crit.train();losses=[]
        for ix in batches(np.arange(len(z)),args.batch):
            zz=z[ix].to(device); yy=oof[ix].to(device)
            s,t=sample_pairs(len(ix),args.masks,device)
            r,h=pred(model,zz,s)
            # OOF source risk used during revision fitting, consistent with OOF target.
            ro=yy.gather(1,bits(s));yt=yy.gather(1,bits(t))
            q=rev(h,s,t,ro)
            loss=crps(q,yt,rev.grid).mean()
            if variant=="soft": loss=loss+args.mean_weight*((q*rev.grid).sum(-1)-ro).square().mean()
            if variant in ("coupled","no_site","no_target"):
                s,u,t=sample_triples(len(ix),args.masks,device)
                _,hs=pred(model,zz,s);_,hu=pred(model,zz,u)
                qs=rev(hs,s,t,yy.gather(1,bits(s)))
                qu=rev(hu,u,t,yy.gather(1,bits(u)))
                residual=(qs.cumsum(-1)-qu.cumsum(-1))[...,:-1]
                # Critic estimates E[residual | X_S,S,U,T]. No future signal inputs.
                c=crit(hs,s,u,t)
                cl=(c-residual.detach()).square().mean()
                co.zero_grad(set_to_none=True);cl.backward();co.step()
                with torch.no_grad(): c=crit(hs,s,u,t)
                # Variational conditional moment objective sup_c E[2cd-c²].
                loss=loss+args.coupling*(2*c*residual-c.square()).mean()
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(rev.parameters(),5);opt.step()
            losses.append(float(loss.detach()))
        if epoch==0 or (epoch+1)%10==0: print(variant,"epoch",epoch+1,"loss",round(np.mean(losses),6),flush=True)
    return rev.eval()

def train_fold(args,outer,device):
    rows,e,p=load(args.cache); f=np.array([r["fold"] for r in rows]);y=np.array([r["y"] for r in rows])
    tr=np.flatnonzero((f<5)&(f!=outer)); te=np.flatnonzero(f==outer); ext=np.flatnonzero(f==5)
    run=Path(args.out)/f"seed_{args.seed}"/f"fold_{outer}";run.mkdir(parents=True,exist_ok=True)
    for site in sorted({v!="no_site" for v in args.variants}):
        variants=[v for v in args.variants if (v!="no_site")==site]
        tag="site" if site else "no_site"
        cachefile=run/f"risk_{tag}.pt"
        if args.reuse_risk and cachefile.exists():
            ck=torch.load(cachefile,map_location="cpu",weights_only=True)
            signature=dict(dim=args.dim,risk_epochs=args.risk_epochs,batch=args.batch,masks=args.masks,lr=args.lr,seed=args.seed,patients=[rows[i]["pid"] for i in tr])
            if ck["signature"]!=signature: raise ValueError("Cached risk settings differ; remove checkpoint or omit --reuse-risk.")
            m=RiskModel(args.dim,site).to(device);m.load_state_dict(ck["model"]);m.eval()
            z,oof=ck["z"],ck["oof"]
        else:
            oof=torch.empty((len(tr),256))
            for inner in sorted(set(f[tr])):
                print("outer",outer,"inner",inner,tag,flush=True)
                fit=tr[f[tr]!=inner]; held=np.flatnonzero(f[tr]==inner)
                seed_all(args.seed+1000*outer+int(inner))
                teacher=make_risk(e,p,y,fit,args,device,site)
                _,oof[held]=cache(teacher,e,p,tr[held],args,device)
                del teacher
            seed_all(args.seed+1000*outer+99)
            m=make_risk(e,p,y,tr,args,device,site)
            z,_=cache(m,e,p,tr,args,device)
            signature=dict(dim=args.dim,risk_epochs=args.risk_epochs,batch=args.batch,masks=args.masks,lr=args.lr,seed=args.seed,patients=[rows[i]["pid"] for i in tr])
            torch.save(dict(model=m.state_dict(),z=z,oof=oof,signature=signature),cachefile)
        eval_ids=np.r_[te,ext]
        ze,re=cache(m,e,p,eval_ids,args,device)
        from .evaluate import evaluate
        for variant in variants:
            seed_all(args.seed+outer*1000+222)
            rev=None if variant in ("risk_only","gaussian") else fit_revision(m,z,oof,args,device,variant)
            if rev is not None:
                torch.save(dict(model=rev.state_dict(),dim=args.dim,grid=args.grid,variant=variant),run/f"revision_{variant}.pt")
            evaluate(m,rev,ze,re,[rows[i] for i in eval_ids],variant,args,device,run,z)
