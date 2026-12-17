import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,log_loss
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def bootstrap(delta,n=2000):
    rng=np.random.default_rng(712);v=np.asarray(delta);b=np.array([rng.choice(v,len(v),replace=True).mean() for _ in range(n)])
    return float(v.mean()),float(np.quantile(b,.025)),float(np.quantile(b,.975))

def report(root,reference=None):
    root=Path(root);parts=[];risks=[];inventory=[];pairs=[];coh=[];signatures={}
    for p in sorted(root.glob('seed_*/fold_*/*/predictions.csv')):
        seed=int(p.parents[2].name.split('_')[-1]);fold=int(p.parents[1].name.split('_')[-1]);variant=p.parent.name
        if not (p.parent/'done.json').exists():continue
        d=pd.read_csv(p,dtype={'pid':str});d['seed']=seed;d['outer']=fold;d['variant']=variant
        if d.duplicated(['pid','s','t','mode']).any():raise ValueError('Duplicate evaluation key')
        metrics=[c for c in d if c in ('crps','mean_error','realized_residual','threshold_brier') or c.startswith(('coverage','width','conformal_'))]
        if not np.isfinite(d[metrics]).all().all():raise ValueError('Nonfinite result')
        for (split,mode),q in d.groupby(['split','mode']):
            keys=q.sort_values(['pid','s','t'])[['pid','s','t','y']]
            import hashlib
            signatures[(seed,fold,split,mode,variant)]=hashlib.sha256(pd.util.hash_pandas_object(keys,index=False).to_numpy().tobytes()).hexdigest()
        c=pd.read_csv(p.parent/'coherence.csv')
        c['variant']=variant;c['seed']=seed;c['outer']=fold;coh.append(c)
        group=d.groupby(['split','mode','variant','seed','outer','pid'])[metrics].mean().reset_index();parts.append(group)
        d['observed_count']=d.s.map(lambda x:int(x).bit_count())
        pairs.append(d.groupby(['split','mode','variant','seed','outer','pid','observed_count'])[metrics].mean().reset_index())
        r=pd.read_csv(p.parent/'risk.csv',dtype={'pid':str});r['seed']=seed;r['outer']=fold;r['variant']=variant;risks.append(r)
        inventory.append(dict(seed=seed,outer=fold,variant=variant,rows=len(d)))
    if not parts:raise ValueError('No completed runs')
    allp=pd.concat(parts);metrics=[c for c in allp if c in ('crps','mean_error','realized_residual','threshold_brier') or c.startswith(('coverage','width','conformal_'))]
    pat=allp.groupby(['split','mode','variant','pid'])[metrics].mean().reset_index()
    summary=pat.groupby(['split','mode','variant'])[metrics].mean().reset_index();summary['patients']=pat.groupby(['split','mode','variant']).size().values
    summary.to_csv(root/'publication_summary.csv',index=False)
    allp.groupby(['split','mode','variant','seed','outer'])[metrics].mean().reset_index().to_csv(root/'per_fold.csv',index=False)
    allp.groupby(['split','mode','variant','seed'])[metrics].mean().reset_index().to_csv(root/'per_seed.csv',index=False)
    pd.concat(pairs).groupby(['split','mode','variant','pid','observed_count'])[metrics].mean().groupby(['split','mode','variant','observed_count']).mean().reset_index().to_csv(root/'by_observed_count.csv',index=False)
    pd.DataFrame(inventory).to_csv(root/'run_inventory.csv',index=False)
    if coh:pd.concat(coh,ignore_index=True).to_csv(root/'coherence_all.csv',index=False)
    rr=pd.concat(risks);rc=[]
    for (split,var,seed),g in rr.groupby(['split','variant','seed']):
        gg=g.groupby(['pid','y']).mean(numeric_only=True).reset_index()
        for col in [c for c in gg if c.startswith('mask_')]:
            y=gg.y;v=gg[col].clip(1e-9,1-1e-9)
            rc.append(dict(split=split,variant=var,seed=seed,mask=col,n=len(y),prevalence=y.mean(),mean_prediction=v.mean(),auroc=roc_auc_score(y,v) if y.nunique()==2 else np.nan,auprc=average_precision_score(y,v) if y.nunique()==2 else np.nan,brier=brier_score_loss(y,v),nll=log_loss(y,v,labels=[0,1])))
    pd.DataFrame(rc).to_csv(root/'risk_metrics.csv',index=False)
    # Compare new approaches only on fixed common V3 target, exact keys.
    results=[]
    if reference:
        ref=Path(reference); matched=[]
        for p in sorted(root.glob('seed_*/fold_*/*/predictions.csv')):
            if not (p.parent/'done.json').exists():continue
            d=pd.read_csv(p,dtype={'pid':str});var=p.parent.name;seed=p.parents[2].name;fold=p.parents[1].name
            d=d[d['mode'].isin(['fixed_v3','fixed_v3_tilt']) & (d.split=='development')]
            if d.empty:continue
            for b in sorted((ref/seed/fold).glob('predictions_*.csv')):
                base=b.stem.removeprefix('predictions_')
                old=pd.read_csv(b,usecols=['pid','s','t','fold','y','refined','crps'],dtype={'pid':str})
                old=old[old.fold!=5]
                for mode,g in d.groupby('mode'):
                    a=g[['pid','s','t','y','refined','crps']].merge(old[['pid','s','t','y','refined','crps']],on=['pid','s','t','y'],suffixes=('_new','_v3'),validate='one_to_one')
                    if len(a)!=len(g) or len(a)!=len(old) or not np.allclose(a.refined_new,a.refined_v3,atol=2e-5,rtol=0):raise ValueError(f'V3 comparison mismatch: {b}, {mode}')
                    a['delta']=a.crps_new-a.crps_v3
                    a=a.groupby('pid')[['delta','crps_new','crps_v3']].mean().reset_index()
                    a['variant']=var;a['mode']=mode;a['baseline']=base;a['seed']=seed;a['fold']=fold;matched.append(a)
        if matched:
            mm=pd.concat(matched)
            for (var,mode,base),g in mm.groupby(['variant','mode','baseline']):
                v=g.groupby('pid')[['delta','crps_new','crps_v3']].mean();mean,lo,hi=bootstrap(v.delta)
                results.append(dict(variant=var,mode=mode,baseline=base,n=len(v),runs=g[['seed','fold']].drop_duplicates().shape[0],crps_new=v.crps_new.mean(),crps_v3=v.crps_v3.mean(),difference=mean,ci_low=lo,ci_high=hi))
    pd.DataFrame(results,columns=['variant','mode','baseline','n','runs','crps_new','crps_v3','difference','ci_low','ci_high']).to_csv(root/'v3_paired_comparison.csv',index=False)
    # Matched-target ablations use patient-aligned shared folds; native CRPS is
    # deliberately not used for superiority claims across different risk models.
    ab=[]
    for (split,mode),g in allp[allp['mode']!='native'].groupby(['split','mode']):
        anchor=g[g.variant=='crossfit_mix'];keys=['seed','outer','pid']
        for other in sorted(set(g.variant)-{'crossfit_mix'}):
            b=g[g.variant==other];q=anchor.merge(b,on=keys,suffixes=('_a','_b'),validate='one_to_one')
            if len(q)!=len(anchor) or len(q)!=len(b) or q.empty:continue
            if any(signatures[(se,fo,split,mode,'crossfit_mix')]!=signatures[(se,fo,split,mode,other)] for se,fo in q[['seed','outer']].drop_duplicates().itertuples(index=False,name=None)):raise ValueError('Ablation panel mismatch')
            v=(q.assign(delta=q.crps_a-q.crps_b).groupby('pid').delta.mean());mean,lo,hi=bootstrap(v)
            ab.append(dict(split=split,mode=mode,comparator=other,n=len(v),difference=mean,ci_low=lo,ci_high=hi))
    pd.DataFrame(ab).to_csv(root/'ablation_paired.csv',index=False)
    if results:
        comp=pd.DataFrame(results)
        for mode,g in comp[comp.variant=='crossfit_mix'].groupby('mode'):
            g=g.sort_values('difference');fig,ax=plt.subplots(figsize=(8,max(4,len(g)*.24)))
            pos=np.arange(len(g));ax.errorbar(g.difference,pos,xerr=[np.maximum(0,g.difference-g.ci_low),np.maximum(0,g.ci_high-g.difference)],fmt='o',capsize=2)
            ax.axvline(0,color='black',ls='--');ax.set_yticks(pos,g.baseline);ax.set_xlabel('Paired CRPS difference (new minus V3)');fig.tight_layout();fig.savefig(root/f'v3_comparison_{mode}.png',dpi=200);plt.close(fig)
    for (split,mode),g in summary.groupby(['split','mode']):
        fig,ax=plt.subplots(figsize=(8,4));g=g.sort_values('crps');ax.barh(g.variant,g.crps);ax.invert_yaxis();ax.set_xlabel('CRPS (native targets differ)' if mode=='native' else 'CRPS (fixed V3 target)');fig.tight_layout();fig.savefig(root/f'crps_{split}_{mode}.png',dpi=200);plt.close(fig)
        fig,ax=plt.subplots(figsize=(7,5));ax.plot([.5,.95],[.5,.95],'k--',label='Nominal')
        for _,r in g.iterrows():
            ax.plot([.5,.8,.9,.95],[r[f'coverage{k}'] for k in (50,80,90,95)],marker='o',label=r.variant)
        ax.set(xlabel='Nominal coverage',ylabel='Empirical coverage',ylim=(0,1));ax.legend(fontsize=7);fig.tight_layout();fig.savefig(root/f'calibration_{split}_{mode}.png',dpi=200);plt.close(fig)
        fig,ax=plt.subplots(figsize=(8,4));i=np.arange(len(g));ax.bar(i-.2,g.coverage90,.4,label='Raw');ax.bar(i+.2,g.conformal_coverage90,.4,label='Conformal envelope');ax.axhline(.9,ls='--');ax.set_xticks(i,g.variant,rotation=25,ha='right');ax.set_ylim(0,1);ax.set_ylabel('90% interval coverage');ax.legend();fig.tight_layout();fig.savefig(root/f'interval_{split}_{mode}.png',dpi=200);plt.close(fig)
    print(summary[['split','mode','variant','crps','coverage90','conformal_coverage90','patients']].to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--reference');a=p.parse_args();report(a.out,a.reference)
