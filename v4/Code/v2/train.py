import json, time, random, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from sklearn.model_selection import train_test_split
from .joint import JointRisk, fit_joint, analytic, StackedRevision, simplex_fit
from .model import tilt, Risk, Revision, Witness, Completion, AutoregressiveCompletion, NeighbourCompletion, ShrinkageGaussian, LegacyCritic, mask, nested, panel, moment, crps, project, calibrate

VARIANTS=['risk_only','point','unconstrained','soft','hard','coupled','legacy_critic','calibrated','hard_calibrated','unconstrained_calibrated','no_target','gaussian_mlp','conditional_vae','supervised_latent','autoregressive_completion','neighbour_completion','gaussian_shrinkage']
GEN={'gaussian_mlp','conditional_vae','supervised_latent','autoregressive_completion','neighbour_completion','gaussian_shrinkage'}
LEGACY_VARIANTS=VARIANTS.copy()
STACKS={'stacked','stacked_no_analytic','stacked_no_coupling'}
VARIANTS += ['analytic_raw','analytic','hybrid','stacked','stacked_no_analytic','stacked_no_coupling'] + [v+'_hard' for v in sorted(GEN)] + [v+'_hard_calibrated' for v in sorted(GEN)]

def base_variant(v):
    return {'calibrated':'coupled','hard_calibrated':'hard','unconstrained_calibrated':'unconstrained','hybrid':'coupled','stacked':'coupled','stacked_no_analytic':'coupled','stacked_no_coupling':'hard'}.get(v,v.removesuffix('_hard_calibrated').removesuffix('_hard'))

def seed(s):
    random.seed(s);np.random.seed(s);torch.manual_seed(s)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(s)
def batches(ids,b,shuffle=True):
    ids=np.random.permutation(ids) if shuffle else np.asarray(ids)
    for i in range(0,len(ids),b):yield ids[i:i+b]
def split(ids,y,seedval):
    fit,other=train_test_split(ids,test_size=.4,stratify=y[ids],random_state=seedval)
    rev,cal=train_test_split(other,test_size=.4,stratify=y[other],random_state=seedval+1)
    fit,val=train_test_split(fit,test_size=.2,stratify=y[fit],random_state=seedval+2)
    return fit,val,rev,cal

def fit_risk(x,y,fit,val,a,oracle):
    m,d=x.shape[1:]; model=Risk(m,d,a.hidden,oracle).to(x.device);w=Witness(m,d).to(x.device)
    if oracle:return model.eval().requires_grad_(False)
    if a.risk_mode=='joint':return fit_joint(x,y,fit,val,a.hidden,a.joint_rank)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.001)
    for ep in range(a.risk_epochs):
        model.train()
        for ids in batches(fit,a.batch):
            xx=x[ids];yy=y[ids,None].float();s,t=nested(a.masks,m,x.device)
            mask_all=torch.cat([s,t,torch.ones_like(s[:1]),torch.zeros_like(s[:1])]);l,_=model.logits(xx,mask_all)
            loss=F.binary_cross_entropy_with_logits(l,yy.expand_as(l));r=l.sigmoid();delta=r[:,a.masks:2*a.masks]-r[:,:a.masks]
            if a.risk_mode=='coherent':loss+=a.risk_weight*moment(w(xx,s),delta)
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),3);opt.step()
        if ep==0 or (ep+1)%10==0:print('risk',ep+1,float(loss.detach()),flush=True)
    model.eval()
    # Risk calibration uses a teacher-only validation partition, disjoint from revision fitting and calibration.
    with torch.no_grad():
        mk=mask(range(2**m),m,x.device);ll,_=model.logits(x[val],mk);yy=y[val,None].float().expand_as(ll)
        options=[(float(F.binary_cross_entropy_with_logits(ll/t+b,yy)),t,b) for t in [.7,1.,1.3,1.7,2.5,4.] for b in [-.5,-.25,0.,.25,.5]]
        _,t,b=min(options);model.temperature.fill_(t);model.bias.fill_(b)
    return model.requires_grad_(False)

def train_rev(model,x,y,ids,a,variant):
    m,d=x.shape[1:];dev=x.device
    if variant in ('risk_only','analytic','analytic_raw'):return None
    if variant=='neighbour_completion':return NeighbourCompletion(x[ids]).to(dev)
    if variant=='gaussian_shrinkage':return ShrinkageGaussian(x[ids]).to(dev)
    rev=(AutoregressiveCompletion(m,d,a.hidden) if variant=='autoregressive_completion' else Completion(m,d,a.hidden,variant) if variant in GEN else Revision(m,a.hidden,a.grid,variant)).to(dev)
    opt=torch.optim.AdamW(rev.parameters(),lr=a.lr,weight_decay=.001);w=Witness(m,d).to(dev)
    if variant=='legacy_critic':
        critic=LegacyCritic(m,a.hidden,a.grid).to(dev);co=torch.optim.AdamW(critic.parameters(),lr=a.lr)
    for ep in range(a.rev_epochs):
        rev.train()
        for ix in batches(ids,a.batch):
            xx=x[ix];s,t=nested(a.masks,m,dev)
            if variant in GEN:loss=rev.loss(xx,s,t,model,y[ix])
            else:
                with torch.no_grad():rs,h=model(xx,s);rt,_=model(xx,t)
                q=rev(h,s,t,rs);loss=crps(q,rt,rev.grid).mean()
                if variant=='soft':loss+=a.mean_weight*((q*rev.grid).sum(-1)-rs).square().mean()
                if variant in ('coupled','calibrated','no_target','legacy_critic'):
                    s,u,t=nested(a.masks,m,dev,True)
                    with torch.no_grad():rs,hs=model(xx,s);ru,hu=model(xx,u)
                    qs=rev(hs,s,t,rs);qu=rev(hu,u,t,ru)
                    res=(qs.cumsum(-1)-qu.cumsum(-1))[...,:-1]
                    if variant=='legacy_critic':
                        c=critic(hs,s,u,t);cl=(c-res.detach()).square().mean();co.zero_grad();cl.backward();co.step()
                        with torch.no_grad():c=critic(hs,s,u,t)
                        loss+=a.coupling*(2*c*res-c.square()).mean()
                    else:loss+=a.coupling*moment(w(xx,s),res)
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(rev.parameters(),3);opt.step()
        if ep==0 or (ep+1)%10==0:print(variant,ep+1,float(loss.detach()),flush=True)
    return rev.eval()

@torch.no_grad()
def distribution(model,rev,x,s,t,variant,grid,a,cal=(1.,0.)):
    r,h=model(x,s);rt,_=model(x,t)
    if variant=='risk_only':q=project(r,grid)
    elif variant in ('analytic','analytic_raw'):q=analytic(model,r,s,t,grid,repair=variant=='analytic')
    elif variant in STACKS:
        q=(rev.components(model,x,s,t,grid,a.draws)*x.new_tensor(cal)[None,None,:,None]).sum(-2)
    elif base_variant(variant) in GEN:
        q=rev.distribution(x,s,t,model,grid,a.draws)
        if variant.endswith(('_hard','_hard_calibrated')):q=tilt(q.clamp_min(1e-12).log(),r,grid)
        if variant.endswith('_hard_calibrated'):q=calibrate(q,r,grid,*cal,hard=True)
    else:q=rev(h,s,t,r)
    if variant=='hybrid':
        # One validation-selected global convex weight; both components have the same mean.
        q=(1-cal[0])*analytic(model,r,s,t,grid)+cal[0]*q
    if variant in ('calibrated','hard_calibrated','unconstrained_calibrated'):q=calibrate(q,r,grid,*cal,hard=variant!='unconstrained_calibrated')
    return r,rt,q

def get_panel(m,a):
    if m==8:
        from cardinal.evaluate import pairs
        return pairs(975,a.eval_pairs)
    return panel(m,a.eval_pairs)

@torch.no_grad()
def fit_cal(model,rev,x,ids,a,grid,pp,base):
    # Fit on validation CRPS only. Same fitted teacher at training and testing.
    dev=x.device;m=x.shape[1];ss,tt=zip(*pp);s=mask(ss,m,dev);t=mask(tt,m,dev)
    q=[];r=[];tar=[]
    if base in STACKS:
        for ix in batches(ids,a.batch,False):
            q.append(rev.components(model,x[ix],s,t,grid,a.draws));tar.append(model(x[ix],t)[0])
        return simplex_fit(torch.cat(q),torch.cat(tar),grid)
    for ix in batches(ids,a.batch,False):
        rr,rt,qq=distribution(model,rev,x[ix],s,t,'coupled' if base=='hybrid' else base,grid,a);r.append(rr);tar.append(rt);q.append(qq)
    q=torch.cat(q);r=torch.cat(r);tar=torch.cat(tar)
    scores=[]
    if base=='hybrid':
        qa=[]
        for ix in batches(ids,a.batch,False):
            rr,_=model(x[ix],s);qa.append(analytic(model,rr,s,t,grid))
        qa=torch.cat(qa)
        return min((float(crps((1-w)*qa+w*q,tar,grid).mean()),w) for w in [0.,.1,.25,.5,.75,1.])[1],0.
    for temp in [.7,1.,1.5,2.,3.]:
        for mix in ([0.] if base=='unconstrained' else [0.,.02,.05,.1,.2]):
            c=calibrate(q,r,grid,temp,mix,hard=base!='unconstrained');scores.append((float(crps(c,tar,grid).mean()),temp,mix))
    _,t,b=min(scores);return (t,b)

@torch.no_grad()
def evaluate(model,rev,x,y,pid,fold,ids,a,variant,grid,pp,cal,oracle):
    dev=x.device;m=x.shape[1];rows=[];risks=[];moment_sums={}
    witness=Witness(m,x.shape[2],seed=987).to(dev)
    ss,tt=zip(*pp);s=mask(ss,m,dev);t=mask(tt,m,dev)
    # Common nested triple panel, deterministic and different from training.
    g=np.random.default_rng(331);trip=[]
    for si,ti in pp:
        delta=[j for j in range(m) if (ti^si)&(1<<j)]
        if len(delta)>1:trip.append((si,si|(1<<int(g.choice(delta))),ti))
    if trip: ts,tu,ttt=[mask(v,m,dev) for v in zip(*trip)]
    for ix in batches(ids,a.batch,False):
        xx=x[ix];r,rt,q=distribution(model,rev,xx,s,t,variant,grid,a,cal)
        c=q.cumsum(-1);mu=(q*grid).sum(-1);score=crps(q,rt,grid)
        if variant=='risk_only':score=(r-rt).abs()
        vals=dict(risk=r,refined=rt,mean=mu,crps=score,mean_error=(mu-r).abs(),realized_residual=rt-r,threshold_brier=(q[...,grid>=a.threshold].sum(-1)-(rt>=a.threshold).float()).square())
        if variant=='risk_only':vals['threshold_brier']=((r>=a.threshold).float()-(rt>=a.threshold).float()).square()
        for level in [.5,.8,.9,.95]:
            lo=grid[(c<(1-level)/2).sum(-1).clamp_max(len(grid)-1)];hi=grid[(c<(1+level)/2).sum(-1).clamp_max(len(grid)-1)]
            if variant=='risk_only':lo=hi=r
            vals[f'coverage{int(level*100)}']=((rt>=lo)&(rt<=hi)).float();vals[f'width{int(level*100)}']=hi-lo
        # Integrated oracle CDF discrepancy for synthetic known posterior (Monte Carlo).
        if oracle:
            draws=256;aa=torch.linspace(.2,1,m,device=dev);og=torch.Generator(device=dev).manual_seed(123456+int(ix[0]));yy=(torch.rand(*r.shape,draws,device=dev,generator=og)<r[...,None]).float()
            future=(2*yy[...,None]-1)*aa+torch.randn(*r.shape,draws,m,device=dev,generator=og)
            truth=(torch.logit(r)[...,None]+(2*future*aa*(t&~s)[None,:,None,:]).sum(-1)).sigmoid()
            tcdf=(truth[...,None]<=grid[:-1]).float().mean(-2)
            pcdf=(r[...,None]<=grid[:-1]).float() if variant=='risk_only' else c[...,:-1]
            vals['oracle_cdf_mse']=(tcdf-pcdf).square().mean(-1)
        arr={k:v.cpu().numpy().reshape(-1) for k,v in vals.items()};arr.update(pid=np.repeat(pid[ix],len(pp)),fold=np.repeat(fold[ix],len(pp)),y=np.repeat(y[ix].cpu().numpy(),len(pp)),s=np.tile(ss,len(ix)),t=np.tile(tt,len(ix)))
        rows.append(pd.DataFrame(arr))
        mk=mask(range(2**m),m,dev);rr,_=model(xx,mk);d=pd.DataFrame(rr.cpu().numpy(),columns=[f'mask_{i}' for i in range(2**m)]);d.insert(0,'pid',pid[ix]);d.insert(1,'fold',fold[ix]);d.insert(2,'y',y[ix].cpu().numpy());risks.append(d)
        if trip:
            _,_,qs=distribution(model,rev,xx,ts,ttt,variant,grid,a,cal);_,_,qu=distribution(model,rev,xx,tu,ttt,variant,grid,a,cal)
            res=(qs.cumsum(-1)-qu.cumsum(-1))[...,:-1];w=witness(xx,ts)
            # Stream first and second moments; do not retain a patient x mask x feature x grid tensor.
            v=w[...,None]*res[...,None,:]
            for f in sorted(set(fold[ix])):
                z=v[torch.as_tensor(fold[ix]==f,device=dev)];n=len(z);sm=z.sum(0).cpu().numpy().astype(np.float64);sq=float(z.square().sum(0).mean())
                prev=moment_sums.get(int(f))
                moment_sums[int(f)]=(n,sm,sq) if prev is None else (prev[0]+n,prev[1]+sm,prev[2]+sq)
    df=pd.concat(rows,ignore_index=True);rd=pd.concat(risks,ignore_index=True)
    diagnostics=[]
    for f,(n,sm,ssq) in sorted(moment_sums.items()):
        sq=float(np.mean((sm/n)**2));unbiased=(n*sq-ssq/n)/(n-1) if n>1 else float('nan')
        diagnostics.append(dict(fold=f,n=n,witness_moment_sq=sq,witness_u_stat=unbiased))
    return df,rd,diagnostics

def run(a):
    digest=hashlib.sha256(Path(a.cache).read_bytes()).hexdigest();data=np.load(a.cache,allow_pickle=False);xx=data['x'];yy=data['y'];fold=data['fold'];pid=data['pid'];task=str(data['task']);oracle=task=='synthetic_known_bayes'
    if 'allowed_outer' in data and (a.folds!=[int(data['allowed_outer'])] or a.seed!=int(data['allowed_seed'])):raise ValueError('Fold-local waveform cache can only be used with its matching fold and seed')
    if len(set(pid))!=len(pid) or not np.isfinite(xx).all() or not set(np.unique(yy))<={0,1}:raise ValueError('Invalid cache or duplicate patient')
    if not 2<=xx.shape[1]<=8:raise ValueError('Supported 2–8 observation blocks')
    if a.risk_mode!='joint' and not oracle and any(v in ('analytic','analytic_raw','hybrid') or v in STACKS for v in a.variants):raise ValueError('Analytic variants require --risk-mode joint on clinical datasets')
    dev=torch.device(a.device);y=torch.as_tensor(yy,device=dev);m=xx.shape[1];grid=torch.linspace(0,1,a.grid,device=dev);pp=get_panel(m,a)
    for outer in a.folds:
        train=np.flatnonzero((fold<5)&(fold!=outer));test=np.flatnonzero(fold==outer);external=np.array([],dtype=int) if a.skip_external else np.flatnonzero(fold==5)
        fit,val,rev_ids,cal_ids=split(train,yy,a.seed+outer*100)
        if 'encoder_fit' in data and set(data['encoder_fit'])!=set(pid[fit]):raise ValueError('Wave encoder fit partition does not match risk training partition')
        if oracle:mu=np.zeros_like(xx[0]);sd=np.ones_like(xx[0])
        else:mu=xx[fit].mean(0);sd=xx[fit].std(0).clip(.05)
        x=torch.as_tensor(((xx-mu)/sd if oracle else np.clip((xx-mu)/sd,-12,12)),device=dev,dtype=torch.float32)
        root=Path(a.out)/f'seed_{a.seed}'/f'fold_{outer}';root.mkdir(parents=True,exist_ok=True)
        protocol=dict(task=task,cache_sha256=digest,settings={k:v for k,v in vars(a).items() if k not in ('variants','folds')},fit=pid[fit].tolist(),risk_cal=pid[val].tolist(),revision=pid[rev_ids].tolist(),distribution_cal=pid[cal_ids].tolist(),test=pid[test].tolist(),external=pid[external].tolist(),panel=pp)
        protocol=json.loads(json.dumps(protocol))
        if (root/'protocol.json').exists() and json.loads((root/'protocol.json').read_text())!=protocol:raise ValueError(f'Existing incompatible run at {root}; choose a new --out folder.')
        (root/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf8')
        seed(a.seed+outer*100)
        if (root/'risk.pt').exists():
            state=torch.load(root/'risk.pt',map_location=dev,weights_only=True);model=(JointRisk(m,xx.shape[-1],a.hidden,state['joint_rank']) if state.get('joint_rank') else Risk(m,xx.shape[-1],a.hidden,oracle)).to(dev);model.load_state_dict(state['model']);model.eval().requires_grad_(False)
        else:
            model=fit_risk(x,y,fit,val,a,oracle)
            torch.save(dict(model=model.state_dict(),mu=torch.tensor(mu),sd=torch.tensor(sd),m=m,d=xx.shape[-1],hidden=a.hidden,oracle=oracle,joint_rank=model.rank if isinstance(model,JointRisk) else None),root/'risk.pt')
        for variant in a.variants:
            if all((root/f'{stem}_{variant}.{ext}').exists() for stem,ext in [('predictions','csv'),('coherence','csv'),('meta','json')]):
                print('Already complete:',outer,variant,flush=True);continue
            seed(a.seed+outer*100+5);start=time.perf_counter()
            if dev.type=='cuda':torch.cuda.reset_peak_memory_stats()
            # Fit or reload the exact corresponding uncalibrated checkpoint.
            base=base_variant(variant)
            if base!=variant and (root/f'{base}.pt').exists():
                rev=(AutoregressiveCompletion(m,xx.shape[-1],a.hidden) if base=='autoregressive_completion' else NeighbourCompletion(x[rev_ids]) if base=='neighbour_completion' else ShrinkageGaussian(x[rev_ids]) if base=='gaussian_shrinkage' else Completion(m,xx.shape[-1],a.hidden,base) if base in GEN else Revision(m,a.hidden,a.grid,base)).to(dev);rev.load_state_dict(torch.load(root/f'{base}.pt',map_location=dev,weights_only=True)['model']);rev.eval()
            else:rev=train_rev(model,x,y,rev_ids,a,base)
            if variant in STACKS:
                rev=StackedRevision(rev,NeighbourCompletion(x[rev_ids]),variant!='stacked_no_analytic').to(dev).eval()
                cal=fit_cal(model,rev,x,cal_ids,a,grid,pp,variant)
            elif variant.endswith('_hard_calibrated'):
                seed(7711);cal=fit_cal(model,rev,x,cal_ids,a,grid,pp,base+'_hard')
            else:cal=fit_cal(model,rev,x,cal_ids,a,grid,pp,'hybrid' if variant=='hybrid' else base) if base!=variant and base not in GEN else (1.,0.)
            if rev is not None:torch.save(dict(model=rev.state_dict(),cal=cal,variant=variant,grid=a.grid),root/f'{variant}.pt')
            if dev.type=='cuda':torch.cuda.synchronize()
            train_seconds=time.perf_counter()-start
            seed(8877);start=time.perf_counter();ids=np.r_[test,external];df,rd,diag=evaluate(model,rev,x,y,pid,fold,ids,a,variant,grid,pp,cal,oracle)
            df.to_csv(root/f'predictions_{variant}.csv',index=False);rd.to_csv(root/'risks.csv',index=False);pd.DataFrame(diag).to_csv(root/f'coherence_{variant}.csv',index=False)
            (root/f'meta_{variant}.json').write_text(json.dumps(dict(cal=cal,training_seconds=train_seconds,evaluation_seconds=time.perf_counter()-start,peak_cuda_bytes=torch.cuda.max_memory_allocated() if dev.type=='cuda' else None)),encoding='utf8')
            print(outer,variant,df.groupby('fold')[['crps','coverage90','mean_error']].mean().to_dict(),flush=True)
