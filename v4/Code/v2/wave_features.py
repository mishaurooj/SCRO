"""Optional fold-local waveform augmentation for HFrEF. Never train across outer folds."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from cardinal.data import load
from cardinal.train import make_risk,raw,batches,seed_all
from .train import split

def prepare_wave_features(features,wave_cache,out,outer,seed,device,epochs=30,dim=32,batch=4):
    if dim%4 or min(epochs,dim,batch)<1:raise ValueError('Wave dimension must be divisible by 4; positive epochs and batch')
    d=np.load(features,allow_pickle=False);x=d['x'];y=d['y'];fold=d['fold'];pid=d['pid'];rows,e,p=load(wave_cache)
    if x.shape[1]!=8 or str(d['task'])!='LVEF<=40%':raise ValueError('Wave augmentation is HFrEF only')
    if [r['pid'] for r in rows]!=pid.tolist() or not np.array_equal(fold,[r['fold'] for r in rows]) or not np.array_equal(y,[r['y'] for r in rows]):raise ValueError('Wave and feature cache patient order/labels disagree')
    fit,val,rev,cal=split(np.flatnonzero((fold<5)&(fold!=outer)),y,seed+outer*100)
    seed_all(seed+outer*100);dev=torch.device(device);a=SimpleNamespace(dim=dim,lr=.0003,risk_epochs=epochs,batch=batch,masks=4)
    model=make_risk(e,p,y,fit,a,dev).eval().requires_grad_(False)
    z=[]
    with torch.no_grad():
        for ids in batches(np.arange(len(y)),batch,False):
            ecg,pcg=raw(e,p,ids,dev);z.append(model.embed(ecg,pcg).cpu().numpy())
    z=np.concatenate(z);out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,x=np.concatenate([x,z],axis=-1),y=y,fold=fold,pid=pid,blocks=d['blocks'],task=d['task'],allowed_outer=outer,allowed_seed=seed,encoder_fit=pid[fit])
    torch.save(dict(model=model.state_dict(),fit=pid[fit].tolist(),outer=outer,seed=seed,dim=dim),out.with_suffix('.encoder.pt'))
    print('Fold-local augmented cache:',out,'shape',np.concatenate([x,z],axis=-1).shape,flush=True)
