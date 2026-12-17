@echo off
cd /d "%~dp0"
call conda activate cardinal-v2 || exit /b 1
for %%D in (hfref auricle synthetic) do (
  if not exist cache\%%D.npz (echo Missing cache\%%D.npz - prepare datasets first & exit /b 1)
  python -m cardinal_v2 train --cache cache/%%D.npz --out results_primary/%%D --seed 42 --skip-external || exit /b 1
  python -m cardinal_v2 report --out results_primary/%%D || exit /b 1
)
