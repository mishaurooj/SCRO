import argparse,json
import torch
from .data import scan,prepare
from .train import train_fold,seed_all
from .evaluate import summarize

def main():
    p=argparse.ArgumentParser(prog="python -m cardinal")
    sub=p.add_subparsers(dest="cmd",required=True)
    for cmd in ("audit","prepare"):
        a=sub.add_parser(cmd);a.add_argument("--data",default="Dataset")
        if cmd=="prepare": a.add_argument("--cache",default="cache")
    a=sub.add_parser("train")
    a.add_argument("--cache",default="cache");a.add_argument("--out",default="results")
    a.add_argument("--folds",nargs="+",type=int,default=list(range(5)),choices=range(5))
    a.add_argument("--variants",nargs="+",default=["coupled"],choices=["risk_only","point","unconstrained","soft","hard","coupled","no_target","no_site","gaussian"])
    a.add_argument("--seed",type=int,default=42);a.add_argument("--dim",type=int,default=128)
    a.add_argument("--batch",type=int,default=8);a.add_argument("--masks",type=int,default=16)
    a.add_argument("--risk-epochs",type=int,default=40);a.add_argument("--rev-epochs",type=int,default=60)
    a.add_argument("--grid",type=int,default=65);a.add_argument("--lr",type=float,default=3e-4)
    a.add_argument("--coupling",type=float,default=.1);a.add_argument("--mean-weight",type=float,default=1.)
    a.add_argument("--threshold",type=float,default=.4,help="Probability threshold, NOT LVEF cutoff")
    a.add_argument("--eval-pairs",type=int,default=64);a.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    a.add_argument("--reuse-risk",action="store_true")
    a=sub.add_parser("report");a.add_argument("--out",default="results");a.add_argument("--bootstrap",type=int,default=300)
    a=sub.add_parser("synthetic");a.add_argument("--device",default="cuda",choices=["cuda","cpu"]);a.add_argument("--out",default="synthetic_results");a.add_argument("--epochs",type=int,default=40);a.add_argument("--n",type=int,default=6000);a.add_argument("--seed",type=int,default=42)
    args=p.parse_args()
    if args.cmd=="audit":
        rows=scan(args.data)
        for f in range(6):
            r=[x for x in rows if x["fold"]==f]
            print("community" if f==5 else f"fold_{f}",len(r),"patients",sum(x["y"] for x in r),"positive")
    elif args.cmd=="prepare": prepare(args.data,args.cache)
    elif args.cmd=="report": summarize(args.out,args.bootstrap)
    else:
        if args.device=="cuda" and not torch.cuda.is_available():
            p.error("CUDA not available. Verify NVIDIA driver and CUDA PyTorch installation. CPU is explicit: --device cpu")
        device=torch.device(args.device);seed_all(args.seed)
        print("Device:",torch.cuda.get_device_name(0) if device.type=="cuda" else "CPU",flush=True)
        if args.cmd=="synthetic":
            from .synthetic import run
            run(args,device)
        else:
            if args.dim%4 or min(args.batch,args.masks,args.risk_epochs,args.rev_epochs)<1 or args.grid<3 or not 1<=args.eval_pairs<=6305:
                p.error("Invalid dimensions, epochs, grid or evaluation pair count")
            for f in args.folds: train_fold(args,f,device)
if __name__=="__main__": main()
