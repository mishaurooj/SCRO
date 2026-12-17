import argparse
from . import data
from .train import run,VARIANTS,LEGACY_VARIANTS
from .report import report

def main():
    p=argparse.ArgumentParser();s=p.add_subparsers(dest='cmd',required=True)
    a=s.add_parser('prepare-hfref');a.add_argument('--data',required=True);a.add_argument('--out',default='cache/hfref.npz')
    a=s.add_parser('audit-auricle');a.add_argument('--data',required=True);a.add_argument('--out',default='cache/auricle_headers.json')
    a=s.add_parser('prepare-auricle');a.add_argument('--data',required=True);a.add_argument('--out',default='cache/auricle.npz');a.add_argument('--mapping');a.add_argument('--rest-code',type=float);a.add_argument('--windows',type=int,default=12);a.add_argument('--allow-subset',action='store_true');a.add_argument('--allow-exclusions',action='store_true',help='Permit documented participant exclusions; still require complete source inventory')
    a=s.add_parser('prepare-synthetic');a.add_argument('--out',default='cache/synthetic.npz');a.add_argument('--n',type=int,default=6000)
    a=s.add_parser('train');a.add_argument('--cache',required=True);a.add_argument('--out',required=True);a.add_argument('--folds',nargs='+',type=int,choices=range(5),default=list(range(5)));a.add_argument('--variants',nargs='+',choices=VARIANTS,default=None);a.add_argument('--seed',type=int,default=42);a.add_argument('--device',choices=['cuda','cpu'],default='cuda');a.add_argument('--skip-external',action='store_true');a.add_argument('--risk-mode',choices=['plain','coherent','joint'],default='joint');a.add_argument('--risk-weight',type=float,default=1.);a.add_argument('--mean-weight',type=float,default=1.);a.add_argument('--coupling',type=float,default=1.);a.add_argument('--risk-epochs',type=int,default=50);a.add_argument('--rev-epochs',type=int,default=60);a.add_argument('--hidden',type=int,default=64);a.add_argument('--batch',type=int,default=32);a.add_argument('--masks',type=int,default=8);a.add_argument('--grid',type=int,default=129);a.add_argument('--draws',type=int,default=64);a.add_argument('--eval-pairs',type=int,default=64);a.add_argument('--threshold',type=float,default=.4);a.add_argument('--lr',type=float,default=.001);a.add_argument('--joint-rank',type=int,default=4)
    a=s.add_parser('prepare-wave-features');a.add_argument('--features',required=True);a.add_argument('--wave-cache',required=True);a.add_argument('--out',required=True);a.add_argument('--fold',type=int,choices=range(5),required=True);a.add_argument('--seed',type=int,default=42);a.add_argument('--device',choices=['cuda','cpu'],default='cuda');a.add_argument('--epochs',type=int,default=30);a.add_argument('--dim',type=int,default=32);a.add_argument('--batch',type=int,default=4)
    a=s.add_parser('report');a.add_argument('--out',required=True);a.add_argument('--bootstrap',type=int,default=2000)
    a=p.parse_args()
    if a.cmd=='prepare-hfref':data.hfref(a.data,a.out)
    elif a.cmd=='audit-auricle':data.auricle_audit(a.data,a.out)
    elif a.cmd=='prepare-auricle':data.auricle(a.data,a.out,a.mapping,a.rest_code,a.windows,a.allow_subset,a.allow_exclusions)
    elif a.cmd=='prepare-synthetic':data.synthetic(a.out,a.n)
    elif a.cmd=='prepare-wave-features':
        from .wave_features import prepare_wave_features
        prepare_wave_features(a.features,a.wave_cache,a.out,a.fold,a.seed,a.device,a.epochs,a.dim,a.batch)
    elif a.cmd=='report':report(a.out,a.bootstrap)
    else:
        import torch
        if a.variants is None:a.variants=VARIANTS if a.risk_mode=='joint' else LEGACY_VARIANTS
        if a.joint_rank<1:p.error('joint rank must be positive')
        if a.device=='cuda' and not torch.cuda.is_available():p.error('CUDA unavailable. Install CUDA-enabled torch and check nvidia-smi; CPU requires --device cpu.')
        if min(a.batch,a.masks,a.risk_epochs,a.rev_epochs,a.draws,a.hidden)<1 or a.grid<3 or not 1<=a.eval_pairs<=6305:p.error('Invalid hyperparameters')
        print('Device:',torch.cuda.get_device_name(0) if a.device=='cuda' else 'CPU',flush=True);run(a)
if __name__=='__main__':main()
