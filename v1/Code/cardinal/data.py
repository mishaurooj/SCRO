import csv, json, re, zipfile, shutil
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt, resample_poly

SITES = ("APEX","LLSB","LUSB","RUSB")
BLOCKS = [(m,s) for m in ("ECG","PCG") for s in SITES]
PAT = re.compile(r"^(.+)_(APEX|LLSB|LUSB|RUSB)_(ECG|PCG)\.wav$",re.I)

def unpack(base):
    base=Path(base)
    for name in ("HFrEF_5_folds","HFrEF_community_scenario_test_set"):
        # Prefer complete extracted folders; also support files directly below Dataset.
        if (base/name).is_dir(): continue
        p=base/(name+".zip")
        if not p.exists(): continue
        try:
            with zipfile.ZipFile(p) as z:
                for m in z.infolist():
                    dest=(base/m.filename).resolve()
                    if not dest.is_relative_to(base.resolve()):
                        raise ValueError("Unsafe ZIP member")
                bad=z.testzip()
                if bad: raise ValueError(f"Corrupt member {bad}")
                z.extractall(base)
        except zipfile.BadZipFile as e:
            raise ValueError(f"Incomplete/corrupt archive: {p}. Use the original complete ZIP.") from e

def scan(base, strict=True):
    base=Path(base); unpack(base)
    rows=[]; seen=set()
    for fold in range(6):
        key=f"fold_{fold}" if fold<5 else "test_set"
        dirs=[p for p in base.rglob(key) if p.is_dir()]
        labels=list(base.rglob(key+"_label.csv"))
        if len(dirs)!=1 or len(labels)!=1:
            raise ValueError(f"{key}: expected one signal directory and label CSV; found {dirs}, {labels}")
        lab={}
        with labels[0].open(encoding="utf-8-sig",newline="") as f:
            for r in csv.reader(f):
                if not r: continue
                if len(r)!=2: raise ValueError(f"Unexpected CSV row {r}")
                ident=r[0].strip()
                ident=re.sub(r"_(APEX|LLSB|LUSB|RUSB)$","",ident,flags=re.I)
                ef=float(r[1]); ef=ef/100 if ef>1 else ef
                if not 0<=ef<=1: raise ValueError(f"Invalid LVEF {r}")
                if ident in lab and abs(lab[ident]-ef)>1e-6: raise ValueError(f"Conflicting LVEF {ident}")
                lab[ident]=ef
        paths={}
        for p in dirs[0].glob("*.wav"):
            m=PAT.fullmatch(p.name)
            if not m: raise ValueError(f"Unexpected WAV filename {p}")
            pid,s,mod=m.groups(); k=(mod.upper(),s.upper())
            if k in paths.setdefault(pid,{}): raise ValueError(f"Duplicate block {p}")
            paths[pid][k]=p
        if set(lab)!=set(paths): raise ValueError(f"{key}: unmatched IDs: {set(lab)^set(paths)}")
        if strict and len(lab)!=(100 if fold<5 else 120):
            raise ValueError(f"{key}: unexpected patient count {len(lab)}")
        for pid in sorted(lab):
            if pid in seen: raise ValueError(f"Patient leakage: {pid}")
            seen.add(pid)
            if set(paths[pid])!=set(BLOCKS): raise ValueError(f"Incomplete patient {pid}")
            rows.append(dict(pid=pid,fold=fold,ef=lab[pid],y=int(lab[pid]<=.4),
                             paths=[str(paths[pid][b]) for b in BLOCKS]))
    return rows

def signal(path, modality):
    sr,x=wavfile.read(path)
    expected=500 if modality=="ECG" else 4000
    if sr!=expected or x.ndim!=1 or len(x)!=30*sr:
        raise ValueError(f"{path}: unexpected shape/rate {x.shape}/{sr}")
    x=x.astype(np.float64)
    if not np.isfinite(x).all() or np.std(x)<1e-10: raise ValueError(f"Invalid waveform {path}")
    # ECG 0.5–40 Hz; PCG 20–400 Hz; no dataset-level fitting.
    band=(.5,40) if modality=="ECG" else (20,400)
    x=sosfiltfilt(butter(4,band,fs=sr,btype="bandpass",output="sos"),x)
    x=resample_poly(x,1,sr//500 if modality=="ECG" else sr//1000)
    x=(x-np.median(x))/max(np.std(x),1e-8)
    return np.clip(x,-10,10).astype(np.float32)

def prepare(base,out):
    rows=scan(base); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    # Store all channels at native post-filter rates, separate modality arrays.
    e=np.lib.format.open_memmap(out/"ecg.npy",mode="w+",dtype="float32",shape=(len(rows),4,6,2500))
    p=np.lib.format.open_memmap(out/"pcg.npy",mode="w+",dtype="float32",shape=(len(rows),4,6,5000))
    for i,r in enumerate(rows):
        for j,path in enumerate(r["paths"]):
            x=signal(path,BLOCKS[j][0])
            if j<4: e[i,j]=x.reshape(6,2500)
            else: p[i,j-4]=x.reshape(6,5000)
        if i%50==0: print(f"Prepared {i+1}/{len(rows)}",flush=True)
    e.flush();p.flush()
    (out/"manifest.json").write_text(json.dumps(rows,indent=2),encoding="utf8")
    print("Data prepared:",len(rows))

def load(out):
    out=Path(out)
    rows=json.loads((out/"manifest.json").read_text(encoding="utf8"))
    return rows,np.load(out/"ecg.npy",mmap_mode="r"),np.load(out/"pcg.npy",mmap_mode="r")
