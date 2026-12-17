import json, re, csv
from pathlib import Path
import numpy as np
from scipy.signal import welch, find_peaks, butter, sosfiltfilt
from scipy.io import wavfile
from sklearn.model_selection import StratifiedKFold
from cardinal.data import scan

# Fixed per-record features. No cohort statistics are fitted during preparation.
def feature(x,fs,kind):
    x=np.asarray(x,dtype=np.float64).reshape(-1)
    ok=np.isfinite(x)
    if ok.mean()<.95 or np.nanstd(x)<1e-10: return None
    x=np.interp(np.arange(len(x)),np.flatnonzero(ok),x[ok]); x-=np.median(x)
    band={'ecg':(.5,40),'pcg':(20,400),'ppg':(.4,12),'scg':(.8,40),'audio':(20,400)}[kind]
    x=sosfiltfilt(butter(3,[band[0],min(band[1],.45*fs)],fs=fs,btype='bandpass',output='sos'),x)
    scale=np.std(x)
    if scale<1e-10: return None
    z=np.clip(x/scale,-12,12); f,p=welch(z,fs=fs,nperseg=min(len(z),int(4*fs)))
    p=p/(p.sum()+1e-12)
    bands=[0,.5,1,2,3,5,8,12,20,30,40,60,100,150,250,400,5000]
    vals=[np.log(1e-8+p[(f>=a)&(f<b)].sum()) for a,b in zip(bands[:-1],bands[1:])]
    vals+=list(np.quantile(z,[.01,.05,.25,.5,.75,.95,.99]))
    vals += [np.mean(np.abs(z)),np.mean(z**3),np.mean(z**4),np.mean(np.diff(z)**2),np.mean(z[:-1]*z[1:]),np.sum(p*f),-np.sum(p*np.log(p+1e-12))]
    for lag in [.1,.2,.4,.6,.8,1.,1.2]:
        j=int(lag*fs); vals.append(np.mean(z[:-j]*z[j:]) if len(z)>j else 0.)
    if kind in ('ecg','ppg'):
        v=np.abs(z) if kind=='ecg' else z
        peaks,_=find_peaks(v,distance=int(.28*fs),prominence=.6)
        rr=np.diff(peaks)/fs; rr=rr[(rr>.3)&(rr<2)]
        vals += [60/np.median(rr),np.std(rr),np.median(rr)] if len(rr)>2 else [0.,0.,0.]
    else: vals += [0.,0.,0.]
    return np.asarray(vals,np.float32)

def save(out,x,y,fold,pid,blocks,task,extra=None):
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,x=np.asarray(x,np.float32),y=np.asarray(y,np.int64),fold=np.asarray(fold,np.int64),pid=np.asarray(pid,dtype=str),blocks=np.asarray(blocks),task=task)
    print(out,'patients',len(y),'shape',np.asarray(x).shape,flush=True)
    if extra is not None: out.with_suffix('.audit.json').write_text(json.dumps(extra,indent=2),encoding='utf8')

def hfref(root,out):
    rows=scan(root);x=[]
    for i,r in enumerate(rows):
        feats=[]
        for j,p in enumerate(r['paths']):
            fs,w=wavfile.read(p)
            if fs!=(500 if j<4 else 4000) or w.ndim!=1 or len(w)!=30*fs: raise ValueError(f'Unexpected waveform format: {p}')
            a=feature(w,fs,'ecg' if j<4 else 'pcg')
            if a is None: raise ValueError(f'Invalid waveform: {p}')
            feats.append(a)
        x.append(feats)
        if i%50==0: print('HFrEF',i+1,'/',len(rows),flush=True)
    save(out,x,[r['y'] for r in rows],[r['fold'] for r in rows],[r['pid'] for r in rows],[f'{m}_{s}' for m in ['ECG','PCG'] for s in ['APEX','LLSB','LUSB','RUSB']],'LVEF<=40%')

# Match only raw physiological signal names; ambiguities fail explicitly.
PATTERNS={'ecg':r'(^|[^a-z])ecg([^a-z]|$)|electrocardio','pcg':r'pcg|stethoscope|phonocardio','ppg_finger':r'ppg.*finger|finger.*ppg|ppg.*index|index.*ppg','ppg_ear':r'ppg.*ear|ear.*ppg'}
def auricle_headers(root):
    import wfdb
    root=Path(root); records=[]
    for h in sorted((root/'data').glob('*/*.hea')):
        m=re.fullmatch(r'(HFC|NCC)_(\d+)_(\d+)',h.stem)
        if not m: raise ValueError(f'Unexpected record name: {h}')
        if not h.with_suffix('.dat').is_file(): raise ValueError(f'Missing DAT: {h}')
        head=wfdb.rdheader(str(h.with_suffix('')))
        records.append((h,m.groups(),head))
    if not records: raise ValueError('No data/*/*.hea records found')
    return records

def auricle_audit(root,out):
    rec=auricle_headers(root)
    d=[dict(record=h.stem,subject='_'.join(g[:2]),fs=head.fs,samples=head.sig_len,channels=head.sig_name) for h,g,head in rec]
    Path(out).parent.mkdir(parents=True,exist_ok=True);Path(out).write_text(json.dumps(d,indent=2),encoding='utf8')
    print('Records',len(d),'subjects',len({r['subject'] for r in d}),'channels',sorted({c for r in d for c in r['channels']}),flush=True)

def auricle(root,out,mapping=None,rest_code=None,windows=12,allow_subset=False,allow_exclusions=False):
    import wfdb
    rec=auricle_headers(root); custom=json.loads(Path(mapping).read_text()) if mapping else {}
    if rest_code is None:
        # Accept only an explicitly named rest/baseline label with an unambiguous numeric code.
        candidates=[]
        with (Path(root)/'activity_labels.csv').open(encoding='utf-8-sig',newline='') as f:
            for row in csv.reader(f):
                if any(re.fullmatch(r'rest|resting|baseline|rest period',v.strip(),re.I) for v in row):
                    for v in row:
                        try:candidates.append(float(v))
                        except ValueError:pass
        if len(set(candidates))!=1:raise ValueError('Cannot identify unique rest code. Inspect activity_labels.csv and supply --rest-code.')
        rest_code=candidates[0]
    if windows<1:raise ValueError('windows must be positive')
    if not np.isfinite(rest_code): raise ValueError('Rest code must be finite')
    subjects={}; audit=[]; names=list(PATTERNS)
    all_subjects={"_".join(g[:2]) for _,g,_ in rec}
    if (len(all_subjects)!=70 or len(rec)!=107) and not allow_subset:
        raise ValueError(f'Incomplete/unexpected inventory: expected 70 subjects / 107 sessions, found {len(all_subjects)} / {len(rec)}. Check dataset before processing.')
    for h,g,head in rec:
        pid='_'.join(g[:2]); subjects.setdefault(pid,[])
        entry=dict(record=h.stem,subject=pid,cohort=g[0],channels=[],rest_windows=0,usable=0,status='excluded',reason=None)
        audit.append(entry)
        # Activity annotations are absent from some published sessions. Never substitute CNAP.
        activity_candidates=[i for i,n in enumerate(head.sig_name) if (n==custom['activity'] if 'activity' in custom else re.search(r'activity.*annotation|activity.*label|^activity$',n,re.I))]
        if len(activity_candidates)>1: raise ValueError(f'{h.stem}: ambiguous activity mapping: {head.sig_name}')
        if not activity_candidates:
            # A custom mapping typo must not be mistaken for genuinely missing annotations.
            if 'activity' in custom and any(re.search(r'activity.*annotation|activity.*label|^activity$',n,re.I) for n in head.sig_name):
                raise ValueError(f'{h.stem}: custom activity mapping does not match header: {head.sig_name}')
            entry['reason']='missing_activity_annotations'
            print(h.stem,'SKIP: missing activity annotations (rest cannot be verified)',flush=True)
            continue
        indices=[]; missing_channels=[]
        for k in names:
            cand=[i for i,n in enumerate(head.sig_name) if (n==custom[k] if k in custom else re.search(PATTERNS[k],n,re.I))]
            if len(cand)>1: raise ValueError(f'{h.stem}: ambiguous {k}: {head.sig_name}. Supply --mapping JSON with exact names.')
            if not cand:
                if k in custom: raise ValueError(f'{h.stem}: custom mapping for {k} missing: {head.sig_name}')
                missing_channels.append(k)
            else: indices.append(cand[0])
        if missing_channels:
            entry['reason']='missing_required_signals';entry['missing_signals']=missing_channels
            print(h.stem,'SKIP: missing required signals',missing_channels,flush=True)
            continue
        indices+=activity_candidates
        if len(set(indices))!=5: raise ValueError('Channel mapping overlaps')
        entry['channels']=[head.sig_name[i] for i in indices]
        fs=float(head.fs);step=int(30*fs); features=[]
        starts=np.arange(0,head.sig_len-step+1,step,dtype=int)
        valid=[]
        if len(starts):
            activity=wfdb.rdrecord(str(h.with_suffix('')),channels=[indices[-1]]).p_signal[:,0]
            # Allow tiny WFDB physical-value rounding error, never NaNs or other activity codes.
            rest=np.isclose(activity,rest_code,rtol=0,atol=1e-6)
            valid=[int(s) for s in starts if np.mean(rest[s:s+step])>=.99]
        for s in np.asarray(valid)[np.linspace(0,len(valid)-1,min(windows,len(valid)),dtype=int)] if valid else []:
            w=wfdb.rdrecord(str(h.with_suffix('')),sampfrom=int(s),sampto=int(s)+step,channels=indices[:-1]).p_signal
            ft=[feature(w[:,i],fs,k.split('_')[0]) for i,k in enumerate(names)]
            if all(v is not None for v in ft): features.append(ft)
        entry.update(rest_windows=len(valid),usable=len(features))
        if features:
            subjects[pid].append(np.median(features,axis=0));entry.update(status='included',reason=None)
        else: entry['reason']='no_valid_signal_windows' if valid else 'no_verified_rest_windows'
        print(h.stem,'usable rest windows',len(features),flush=True)
    missing=sorted(p for p,v in subjects.items() if not v)
    pid=sorted(p for p,v in subjects.items() if v);y=np.array([p.startswith('HFC') for p in pid],int)
    summary=dict(records=audit,excluded=missing,rest_code=rest_code,records_found=len(rec),subjects_found=len(subjects),records_included=sum(r['status']=='included' for r in audit),records_excluded=sum(r['status']=='excluded' for r in audit),subjects_included=len(pid),cohort_counts={c:dict(found=sum(p.startswith(c+'_') for p in subjects),included=sum(p.startswith(c+'_') for p in pid),excluded=sum(p.startswith(c+'_') for p in missing)) for c in ('HFC','NCC')})
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    out.with_suffix('.audit.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    print('AURICLE inventory:',len(rec),'sessions;',summary['records_included'],'included;',summary['records_excluded'],'excluded',flush=True)
    print('Cohort counts:',summary['cohort_counts'],flush=True)
    if missing and not (allow_subset or allow_exclusions): raise ValueError(f'No usable rest windows for subjects: {missing}. Review audit and explicitly pass --allow-exclusions to proceed.')
    if len(y)==0 or min(int(y.sum()),int(len(y)-y.sum()))<5: raise ValueError('Need at least five retained participants in each cohort for stratified five-fold evaluation. See audit.')
    x=[np.median(subjects[p],axis=0) for p in pid]; fold=np.empty(len(pid),int)
    for k,(_,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=2026).split(x,y)): fold[te]=k
    save(out,x,y,fold,pid,names,'AURICLE cohort membership (not HFrEF)',summary)

def synthetic(out,n,seed=2026):
    rng=np.random.default_rng(seed);y=rng.binomial(1,.3,n);a=np.linspace(.2,1,8)
    x=((2*y[:,None]-1)*a+rng.normal(size=(n,8)))[...,None]
    fold=np.empty(n,int)
    for k,(_,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(x,y)):fold[te]=k
    save(out,x,y,fold,[f'S{i}' for i in range(n)],[f'X{i}' for i in range(8)],'synthetic_known_bayes')
