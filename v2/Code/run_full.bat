@echo off
cd /d "%~dp0"
call conda activate cardinal-v2 || exit /b 1
if not exist cache\hfref.npz (echo Run prepare_hfref.bat first & exit /b 1)
if not exist cache\auricle.npz (echo Run audit_auricle.bat and prepare_auricle.bat first & exit /b 1)
if not exist cache\synthetic.npz (echo Synthetic cache missing & exit /b 1)
for %%D in (hfref auricle synthetic) do (
  for %%S in (42 123 2026) do (
    python -m cardinal_v2 train --cache cache/%%D.npz --out results/%%D --seed %%S || exit /b 1
  )
  python -m cardinal_v2 report --out results/%%D || exit /b 1
)
