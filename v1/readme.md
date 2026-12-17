
## Windows / Anaconda / NVIDIA
Extract this ZIP into `E:\other\CARDINAL` so the `cardinal` directory, `requirements.txt`, and `Dataset` directory are siblings. Existing dataset files are NOT included or overwritten. Alternatively extract anywhere and use `--data "E:\other\CARDINAL\Dataset"`.
Open Anaconda Prompt, then:
```bat
cd /d E:\other\CARDINAL
conda create -n cardinal-m1 python=3.11 -y
conda activate cardinal-m1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
nvidia-smi
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.is_available()); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
python -m unittest discover -s tests -v
```
CUDA 12.8 wheel is a chosen starting point, not a detected hardware requirement. If incompatible, select the supported Windows/Pip/CUDA build at https://pytorch.org/get-started/locally/ and update the NVIDIA driver if necessary. Do not install CPU-only torch. A separate CUDA toolkit is normally not required for prebuilt wheels. `setup_gpu.bat` automates the above from an Anaconda Prompt. Use Python 3.11; torch 2.4+ recommended (CUDA 12.8 wheels are newer).

## Actual dataset layout
Either the two original ZIPs or their extracted folders are supported:
```
Dataset/
  HFrEF_5_folds/
    fold_0/
      1005263204_APEX_ECG.wav
      1005263204_APEX_PCG.wav
      ...
    fold_0_label.csv
    fold_1/ ... fold_4/
    fold_1_label.csv ... fold_4_label.csv
  HFrEF_community_scenario_test_set/
    test_set/
      1011486422_APEX_ECG.wav
      ...
    test_set_label.csv
```
Development CSV rows are `patient_SITE,0.72`; community rows `patient,0.57`. No headers. All four sites APEX, LLSB, LUSB, RUSB. ECG 500 Hz and PCG 4000 Hz, 30 seconds, mono. No PPG. Eight blocks ordered ECG at four sites, then PCG at four sites. Label positive LVEF <=0.40; this is reduced EF, not a complete HF diagnosis. Audit rejects missing folders, conflicting labels, overlapping IDs, unexpected counts, incomplete patients and corrupt ZIPs. Full preprocessing additionally checks waveforms, filters ECG 0.5–40 Hz and PCG 20–400 Hz, resamples PCG to 1000 Hz, normalizes per recording and splits six five-second windows. Allow ~0.5 GB free for cache plus results, checkpoints and extracted data (several GB recommended).
```bat
python -m cardinal audit --data "E:\other\CARDINAL\Dataset"
python -m cardinal prepare --data "E:\other\CARDINAL\Dataset" --cache cache
```
The development archive accessible during project generation was truncated partway through fold 3 (no central directory); local headers confirmed filenames and fold 0–2 labels. Community archive readable, representative waveform headers confirmed. Use your original complete local files. Do not attempt to train on the truncated copy. No dataset is bundled.

## First GPU smoke run
```bat
python -m cardinal train --cache cache --out smoke_results --folds 0 --variants hard coupled --risk-epochs 1 --rev-epochs 1 --batch 2 --masks 2 --dim 32 --grid 17 --eval-pairs 20
python -m cardinal report --out smoke_results
```
The smoke run trains four inner teachers and one final risk model for fold 0. It is for functionality, not scientific results. If CUDA OOM, reduce --batch to 1 and --masks to 1 or --dim to 32/64; no automatic CPU fallback. Default GPU selection is cuda:0, change CUDA_VISIBLE_DEVICES before execution if needed. CPU mode is explicit `--device cpu`. Wave encoders use CUDA automatic mixed precision, revision/tilting use FP32. No measured memory/time estimate on your hardware.

## Main experiments
```bat
python -m cardinal train --cache cache --out results --folds 0 1 2 3 4 --seed 42 --variants risk_only point unconstrained soft hard coupled no_target no_site --batch 8 --masks 16 --risk-epochs 40 --rev-epochs 60 --grid 65 --reuse-risk
python -m cardinal report --out results
python -m cardinal synthetic --out synthetic_results --n 6000 --epochs 40
```
`run_full.bat` runs three seeds 42, 123, 2026 and synthetic benchmark. `run_sensitivity.bat` varies grid size and coupling weight. `--reuse-risk` reuses risk-model/OOF cache only if training settings match. Use separate result directories when changing hyperparameters, never overwrite a finalized experiment. Gaussian baseline optional:
```bat
python -m cardinal train --cache cache --out results --seed 42 --variants gaussian --reuse-risk
```
