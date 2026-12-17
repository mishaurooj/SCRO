@echo off
cd /d "%~dp0"
call conda activate cardinal-m1 || exit /b 1
if not exist cache\manifest.json (
    python -m cardinal prepare --data "E:\other\CARDINAL\Dataset" --cache cache || exit /b 1
)
for %%S in (42 123 2026) do (
    python -m cardinal train --cache cache --out results --seed %%S --variants risk_only point unconstrained soft hard coupled no_target no_site --batch 8 --masks 16 --risk-epochs 40 --rev-epochs 60 --reuse-risk || exit /b 1
)
python -m cardinal report --out results || exit /b 1
python -m cardinal synthetic --device cuda --out synthetic_results
