from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss

def ece(y,p):
    y=np.asarray(y);p=np.asarray(p);b=np.minimum((p*10).astype(int),9);return sum(np.sum(b==i)/len(y)*abs(y[b==i].mean()-p[b==i].mean()) for i in range(10) if (b==i).any())

def report(root,bootstrap=2000):
    root=Path(root); files=list(root.glob('seed_*/fold_*/predictions_*.csv'))
    if not files: raise ValueError(f'No predictions in {root}')
    frames=[]
    for p in files:
        d=pd.read_csv(p,dtype={'pid':str});d['variant']=p.stem.removeprefix('predictions_');d['seed']=int(p.parent.parent.name.split('_')[-1]);d['outer']=int(p.parent.name.split('_')[-1]);d['split']=np.where(d.fold==5,'external','development');frames.append(d)
    d=pd.concat(frames,ignore_index=True);metrics=[c for c in d if c in ('crps','mean_error','realized_residual','threshold_brier','oracle_cdf_mse') or c.startswith(('coverage','width'))]
    # Weight each unique patient equally; average repeated seeds/fold models before bootstrapping.
    pat=d.groupby(['split','variant','pid'])[metrics].mean().reset_index(); summary=pat.groupby(['split','variant'])[metrics].mean().reset_index();summary['patients']=pat.groupby(['split','variant']).size().values
    summary.to_csv(root/'publication_summary.csv',index=False)
    per=d.groupby(['split','variant','seed','outer'])[metrics].mean().reset_index();per.to_csv(root/'per_fold.csv',index=False)
    seed_summary=d.groupby(['split','variant','seed','pid'])[metrics].mean().groupby(['split','variant','seed']).mean().reset_index();seed_summary.to_csv(root/'per_seed.csv',index=False)
    rng=np.random.default_rng(2026);comp=[]
    for split in pat.split.unique():
        raw=d[d.split==split]; keys=['seed','outer','pid','s','t']
        if raw.duplicated(keys+['variant']).any():raise ValueError('Duplicate predictions in run inventory')
        for target in ['coupled','calibrated']:
            if target not in set(raw.variant):continue
            left=raw[raw.variant==target][keys+['crps']]
            for other in sorted(set(raw.variant)-{target}):
                right=raw[raw.variant==other][keys+['crps']]
                pair=left.merge(right,on=keys,how='inner',suffixes=('_a','_b'),validate='one_to_one')
                if pair.empty:continue
                pair['delta']=pair.crps_a-pair.crps_b;v=pair.groupby('pid').delta.mean().values
                vals=np.array([rng.choice(v,len(v),replace=True).mean() for _ in range(bootstrap)])
                comp.append(dict(split=split,model=target,comparator=other,n=len(v),difference=v.mean(),ci_low=np.quantile(vals,.025),ci_high=np.quantile(vals,.975),paired_complete=len(pair)==len(left)==len(right)))
    pd.DataFrame(comp).to_csv(root/'paired_bootstrap.csv',index=False)
    co=[]
    for p in root.glob('seed_*/fold_*/coherence_*.csv'):
        try:df=pd.read_csv(p)
        except pd.errors.EmptyDataError:continue
        df['variant']=p.stem.removeprefix('coherence_');df['seed']=p.parent.parent.name;df['outer']=p.parent.name;co.append(df)
    if co:pd.concat(co,ignore_index=True).to_csv(root/'coherence_all.csv',index=False)
    risk=[]
    for p in root.glob('seed_*/fold_*/risks.csv'):
        df=pd.read_csv(p,dtype={'pid':str});df['seed']=p.parent.parent.name;df['outer']=p.parent.name;risk.append(df)
    if risk:
        r=pd.concat(risk);r['split']=np.where(r.fold==5,'external','development');r=r.groupby(['split','pid','y']).mean(numeric_only=True).reset_index();rc=[]
        cols=[c for c in r if c.startswith('mask_')]
        for split,df in r.groupby('split'):
            for col in cols:
                y=df.y;v=df[col];rc.append(dict(split=split,mask=col,n=len(y),positive=y.sum(),auroc=roc_auc_score(y,v) if y.nunique()==2 else np.nan,auprc=average_precision_score(y,v) if y.nunique()==2 else np.nan,brier=brier_score_loss(y,v),ece=ece(y,v),nll=log_loss(y,v,labels=[0,1])))
        pd.DataFrame(rc).to_csv(root/'risk_metrics.csv',index=False)
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    for split,df in summary.groupby('split'):
        fig,ax=plt.subplots(figsize=(8,5));df=df.sort_values('crps');ax.barh(df.variant,df.crps);ax.invert_yaxis();ax.set_xlabel('CRPS (lower is better)');fig.tight_layout();fig.savefig(root/f'crps_{split}.png',dpi=180);plt.close(fig)
        fig,ax=plt.subplots(figsize=(7,5));ax.plot([.5,.95],[.5,.95],'--',color='grey',label='Ideal')
        for _,row in df.iterrows():ax.plot([.5,.8,.9,.95],[row[f'coverage{i}'] for i in (50,80,90,95)],marker='o',label=row.variant)
        ax.set(xlabel='Nominal coverage',ylabel='Empirical coverage',ylim=(0,1));ax.legend(fontsize=7);fig.tight_layout();fig.savefig(root/f'coverage_{split}.png',dpi=180);plt.close(fig)
    # Missing run combinations explicit; no silent claim of completion.
    runs=d.groupby(['seed','outer','variant']).size().rename('prediction_rows').reset_index();runs.to_csv(root/'run_inventory.csv',index=False)
    from .train import VARIANTS
    expected=pd.MultiIndex.from_product([[42,123,2026],range(5),VARIANTS],names=['seed','outer','variant']).to_frame(index=False)
    expected=expected.merge(runs,on=['seed','outer','variant'],how='left');expected['status']=np.where(expected.prediction_rows.notna(),'present','missing');expected.to_csv(root/'expected_run_inventory.csv',index=False)
    print(summary.to_string(index=False),flush=True)
