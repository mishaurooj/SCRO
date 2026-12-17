import argparse, json, hashlib, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from .joint import JointMixture, choose
from cardinal_v2.train import split, get_panel
from cardinal_v2.joint import JointRisk
from cardinal_v2.model import Risk, mask, project, tilt, crps

VARIANTS=['fixed_split','crossfit_single','crossfit_mix_uncal','crossfit_mix_diagonal','crossfit_mix']
def hashfile(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def load_teacher(path,dev,cachehash,test,pid):
    proto=json.loads((path/'protocol.json').read_text())
    if proto['cache_sha256']!=cachehash or set(proto['test'])!=set(pid[test].tolist()):
        raise ValueError('V3 cache hash or held-out patient mismatch; use original cache and matching V3 output')
    state=torch.load(path/'risk.pt',map_location=dev,weights_only=True)
    model=(JointRisk(state['m'],state['d'],state['hidden'],state['joint_rank']) if state.get('joint_rank') else Risk(state['m'],state['d'],state['hidden'],state['oracle'])).to(dev)
    model.load_state_dict(state['model']);model.eval()
    def teacher(raw,s):
        xx=((raw-state['mu'])/state['sd'])
        if not state['oracle']:xx=xx.clamp(-12,12)
        return model(xx,mask([s],state['m'],dev))[0][:,0]
    return teacher,[tuple(v) for v in proto['panel']]

def grid_hist(draws,grid):
    # Linear stochastic rounding weights, preserve sample mean.
    v=draws.clamp(0,1)*(len(grid)-1);lo=v.floor().long();hi=(lo+1).clamp_max(len(grid)-1)
    q=torch.zeros((len(v),len(grid)),device=v.device,dtype=v.dtype)
    q.scatter_add_(1,lo,1-(v-lo));q.scatter_add_(1,hi,v-lo)
    return q/v.shape[1]

@torch.no_grad()
def predict(model,x,y,pid,ids,pairs,a,teacher=None):
    grid=torch.linspace(0,1,a.grid,device=model.dev);rows=[];raw_risk=[]
    for s,t in pairs:
        for start in range(0,len(ids),a.batch):
            ii=ids[start:start+a.batch];raw=model.tensor(x[ii]).float();z=model.standard(raw)
            g=torch.Generator(device=model.dev).manual_seed(81721+s*257+t+start*1009)
            draws=model.draw(z,s,t,a.draws,g);flat=draws.reshape(-1,model.m*model.d)
            r=model.risk(z,s).float();rt=model.risk(z,t).float()
            native=model.risk(flat,t).reshape(len(ii),a.draws).float()
            q=grid_hist(native,grid);mc=(q*grid).sum(-1)
            modes=[('native',r,rt,q)]
            # Native joint consistency holds in the population of the fitted law.
            # Do not tilt its Monte Carlo approximation: report approximation error.
            if teacher is not None:
                rr=teacher(raw,s);target=teacher(raw,t)
                v=teacher(model.raw(flat),t).reshape(len(ii),a.draws)
                qq=grid_hist(v,grid)
                modes += [('fixed_v3',rr,target,qq),('fixed_v3_tilt',rr,target,tilt(qq.clamp_min(1e-12).log(),rr,grid))]
            for mode,rr,target,qq in modes:
                c=qq.cumsum(-1)
                vals=dict(pid=pid[ii],s=s,t=t,y=y[ii],mode=mode,risk=rr.cpu().numpy(),refined=target.cpu().numpy(),crps=crps(qq,target,grid).cpu().numpy(),mean_error=((qq*grid).sum(-1)-rr).abs().cpu().numpy(),realized_residual=(target-rr).cpu().numpy(),threshold_brier=(qq[:,grid>=.4].sum(-1)-(target>=.4).float()).square().cpu().numpy())
                # CDF centrality nonconformity with atom-safe endpoints.
                j=torch.searchsorted(grid,target.contiguous(),right=True)-1
                right=torch.gather(c,1,j.clamp(0,len(grid)-1)[:,None]).squeeze(1)
                left_j=torch.searchsorted(grid,target.contiguous(),right=False)-1
                left=torch.gather(c,1,left_j.clamp(0,len(grid)-1)[:,None]).squeeze(1)
                left=torch.where(left_j<0,0.,left)
                vals['nonconformity']=torch.maximum(1-right,left).cpu().numpy()
                for level in (50,80,90,95):
                    tail=(1-level/100)/2
                    lo=grid[(c<tail).sum(-1).clamp_max(len(grid)-1)]
                    hi=grid[(c<1-tail).sum(-1).clamp_max(len(grid)-1)]
                    vals[f'coverage{level}']=((target>=lo)&(target<=hi)).float().cpu().numpy()
                    vals[f'width{level}']=(hi-lo).cpu().numpy()
                # Store CDF mass for subsequent split-conformal interval calibration.
                for k in range(len(grid)): vals[f'q{k}']=qq[:,k].cpu().numpy()
                rows.append(pd.DataFrame(vals))
    return pd.concat(rows,ignore_index=True)

def calibrate_intervals(cal,test,grid):
    # Patient-level simultaneous coverage within each observed-count group.
    # Finite-sample marginal guarantee only under exchangeability of patients;
    # not across external distribution shift. Does not modify the joint law.
    cal=cal.copy();test=test.copy()
    for d in (cal,test):d['observed_count']=d.s.map(lambda v:int(v).bit_count())
    qs=[f'q{i}' for i in range(len(grid))]
    records=[]
    for (mode,count),part in test.groupby(['mode','observed_count']):
        ref=cal[(cal['mode']==mode)&(cal.observed_count==count)].groupby('pid').nonconformity.max().to_numpy()
        c=part[qs].to_numpy().cumsum(-1); target=part.refined.to_numpy()
        for level in (50,80,90,95):
            k=int(np.ceil((len(ref)+1)*level/100))
            cutoff=float(np.sort(ref)[k-1]) if 0<k<=len(ref) else 1.
            # Conservative grid envelope: CDF at lower endpoint may already exceed tail.
            if cutoff>=1.:lo=np.zeros(len(part));hi=np.ones(len(part))
            else:
                tail=1-cutoff
                lo=grid[np.maximum(0,(c<tail).sum(-1)-1).clip(0,len(grid)-1)]
                hi=grid[((c<cutoff).sum(-1)+1).clip(0,len(grid)-1)]
            test.loc[part.index,f'conformal_coverage{level}']=((target>=lo)&(target<=hi)).astype(float)
            test.loc[part.index,f'conformal_width{level}']=hi-lo
            records.append(dict(mode=mode,observed_count=int(count),level=level,n_cal=len(ref),cutoff=cutoff))
    return test.drop(columns=qs),records

@torch.no_grad()
def coherence(model,x,y,pid,ids,pairs,a,teacher):
    from cardinal_v2.model import Witness
    dev=model.dev; m=model.m
    # Deterministic V3-style triples. Score conditional CDF witness moments,
    # not pointwise equality of realized intermediate predictions.
    rng=np.random.default_rng(331); triples=[]
    for s,t in pairs:
        bits=[j for j in range(m) if (t^s)&(1<<j)]
        if len(bits)>1:triples.append((s,s|(1<<int(rng.choice(bits))),t))
    if not triples:return pd.DataFrame(columns=['mode','n','triples','witness_moment_sq','witness_u_stat'])
    w=Witness(m,model.d,seed=987).to(dev);sums={}
    for s,u,t in triples:
        v=predict(model,x,y,pid,ids,[(s,t),(u,t)],a,teacher);qs=[f'q{i}' for i in range(a.grid)]
        raw=torch.as_tensor(x[ids],device=dev,dtype=torch.float32)
        zz=model.standard(raw).reshape(len(raw),m,model.d).float()
        feat=w(zz,mask([s],m,dev))[:,0].cpu().numpy()
        for mode,d in v.groupby('mode'):
            left=d[d.s==s].set_index('pid').loc[pid[ids],qs].to_numpy().cumsum(-1)[:,:-1]
            right=d[d.s==u].set_index('pid').loc[pid[ids],qs].to_numpy().cumsum(-1)[:,:-1]
            vals=feat[:,:,None]*(left-right)[:,None,:]
            n=len(vals);sq=float(np.mean(vals.mean(0)**2));u_stat=(n*sq-float(np.mean(vals**2)))/(n-1) if n>1 else np.nan
            sums.setdefault(mode,[]).append((sq,u_stat))
    return pd.DataFrame([dict(mode=k,n=len(ids),triples=len(v),witness_moment_sq=np.mean(v,axis=0)[0],witness_u_stat=np.mean(v,axis=0)[1]) for k,v in sums.items()])

def protocol_differences(saved,current):
    # Permit only equivalent reference paths; never ignore scientific settings.
    differences=[]
    for key in sorted(set(saved)|set(current)):
        if key not in saved or key not in current:
            differences.append(key)
            continue
        left,right=saved[key],current[key]
        if left==right:
            continue
        if key=='reference' and left and right and left!='None' and right!='None':
            try:
                if Path(left).exists() and Path(right).exists() and Path(left).samefile(Path(right)):
                    continue
            except OSError:
                pass
        differences.append(key)
    return differences

def main(a):
    if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    if a.device=='cpu':torch.set_num_threads(min(4,torch.get_num_threads()))
    data=np.load(a.cache,allow_pickle=False);x=data['x'];y=data['y'].astype(int);pid=data['pid'].astype(str);fold=data['fold']
    if len(set(pid))!=len(pid) or not np.isfinite(x).all():raise ValueError('Invalid dataset')
    if 'allowed_outer' in data:raise ValueError('Fold-local waveform cache requires dedicated matching experiment, not this runner')
    digest=hashfile(a.cache);root=Path(a.out);root.mkdir(parents=True,exist_ok=True);m=x.shape[1];grid=np.linspace(0,1,a.grid)
    for outer in a.folds:
        tr=np.flatnonzero((fold<5)&(fold!=outer));te=np.flatnonzero(fold==outer)
        if a.external:te=np.r_[te,np.flatnonzero(fold==5)]
        v3test=np.flatnonzero(fold==outer)
        fit,oldval,oldrev,oldcal=split(tr,y,a.seed+outer*100)
        # Common independent interval-calibration split across new variants.
        pool,cal=train_test_split(tr,test_size=.2,stratify=y[tr],random_state=a.seed+outer*100+71)
        teacher=None
        if a.reference:
            ref=Path(a.reference)/f'seed_{a.seed}'/f'fold_{outer}'
            teacher,pairs=load_teacher(ref,a.device,digest,v3test,pid)
            if int(json.loads((ref/'protocol.json').read_text())['settings']['grid'])!=a.grid:raise ValueError('V3 grid mismatch')
        else:pairs=get_panel(m,a)
        if a.panel=='single':
            if teacher is not None:raise ValueError('Expanded panel requires native-only run; V3 comparison uses exact saved panel')
            pairs=[(s,s|(1<<j)) for s in range(2**m) for j in range(m) if not s&(1<<j)]
        for variant in a.variants:
            dest=root/f'seed_{a.seed}'/f'fold_{outer}'/variant;dest.mkdir(parents=True,exist_ok=True)
            protocol=dict(cache_sha256=digest,seed=a.seed,outer=outer,variant=variant,panel=pairs,grid=a.grid,draws=a.draws,device=a.device,reference=str(a.reference),external=a.external,fit=pid[fit if variant=='fixed_split' else pool].tolist(),cal=pid[cal].tolist(),test=pid[te].tolist())
            # Fixed-split reference must not use calibration patients for fitting.
            use=fit if variant=='fixed_split' else pool
            use=np.intersect1d(use,pool)
            protocol['fit']=pid[use].tolist()
            protocol=json.loads(json.dumps(protocol))
            if (dest/'protocol.json').exists():
                saved=json.loads((dest/'protocol.json').read_text())
                differences=protocol_differences(saved,protocol)
                if differences:
                    raise ValueError(f'Incompatible run: {dest}. Changed fields: {differences}. Preserve existing results; restore original settings or use a separate output directory.')
            if (dest/'done.json').exists() and all((dest/f).exists() for f in ('predictions.csv','risk.csv','selection.csv','calibration.csv','joint.pt','coherence.csv')):
                print('Already complete',outer,variant);continue
            (dest/'protocol.json').write_text(json.dumps(protocol,indent=2))
            if set(use)&set(cal) or set(tr)&set(te):raise ValueError('Patient overlap')
            start=time.perf_counter()
            params,records=choose(x,y,use,a.device,a.seed+outer*100,mixture=variant not in ('fixed_split','crossfit_single'),calibrated=variant not in ('fixed_split','crossfit_mix_uncal'),diagonal=variant=='crossfit_mix_diagonal')
            model=JointMixture(x[use],y[use],*params,a.device,a.seed+outer*100)
            torch.save({k:getattr(model,k).cpu() for k in ('means','labels','logweights','cov','loc','sd')},dest/'joint.pt')
            pd.DataFrame(records or [dict(k=params[0],shrink=params[1],scale=params[2],nll=np.nan)]).to_csv(dest/'selection.csv',index=False)
            # Native risk for every observed mask, one prediction per patient.
            zz=model.standard(x[te]);risk=pd.DataFrame({f'mask_{s}':model.risk(zz,s).cpu().numpy() for s in range(2**m)})
            risk.insert(0,'pid',pid[te]);risk.insert(1,'y',y[te]);risk.insert(2,'split',np.where(fold[te]==5,'external','development'));risk.to_csv(dest/'risk.csv',index=False)
            outputs=[];recs=[]
            for count in sorted({int(s).bit_count() for s,t in pairs}):
                group=[(s,t) for s,t in pairs if int(s).bit_count()==count]
                cc=[];dd=[]
                for pos in range(0,len(group),16):
                    block=group[pos:pos+16]
                    cc.append(predict(model,x,y,pid,cal,block,a,teacher))
                    dd.append(predict(model,x,y,pid,te,block,a,teacher))
                result,rec=calibrate_intervals(pd.concat(cc,ignore_index=True),pd.concat(dd,ignore_index=True),grid)
                outputs.append(result);recs.extend(rec)
            d=pd.concat(outputs,ignore_index=True);d['split']=np.where(d.pid.isin(pid[fold==5]),'external','development')
            d.to_csv(dest/'predictions.csv',index=False);pd.DataFrame(recs).to_csv(dest/'calibration.csv',index=False)
            coherence(model,x,y,pid,v3test,pairs,a,teacher).to_csv(dest/'coherence.csv',index=False)
            if a.device=='cuda':torch.cuda.synchronize()
            (dest/'done.json').write_text(json.dumps(dict(params=params,seconds=time.perf_counter()-start,n_fit=len(use),n_cal=len(cal)),indent=2))
            print(outer,variant,params,d.groupby('mode').crps.mean().to_dict(),flush=True)

def cli():
    p=argparse.ArgumentParser()
    p.add_argument('--cache',required=True);p.add_argument('--out',required=True);p.add_argument('--reference',help='Exact V3 results dataset directory')
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--seed',type=int,default=42);p.add_argument('--folds',nargs='+',type=int,default=list(range(5)));p.add_argument('--variants',nargs='+',choices=VARIANTS,default=VARIANTS)
    p.add_argument('--grid',type=int,default=129);p.add_argument('--draws',type=int,default=256);p.add_argument('--batch',type=int,default=32);p.add_argument('--eval-pairs',type=int,default=64);p.add_argument('--panel',choices=['v3','single'],default='v3');p.add_argument('--external',action='store_true')
    a=p.parse_args()
    if min(a.grid-2,a.draws,a.batch,a.eval_pairs)<1 or any(k not in range(5) for k in a.folds):p.error('Invalid settings')
    main(a)
if __name__=='__main__':cli()
