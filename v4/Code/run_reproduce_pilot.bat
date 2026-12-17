@echo off
setlocal
cd /d "%~dp0" || exit /b 1
call conda activate cardinal-v2 || exit /b 1
if not exist cache\hfref.npz (echo Run prepare_hfref.bat first & exit /b 1)
python -m cardinal_v2 train --cache cache/hfref.npz --out results_pilot_reproduction/hfref --device cpu --skip-external --rev-epochs 12 --variants risk_only analytic_raw analytic hard coupled hybrid gaussian_mlp gaussian_mlp_hard conditional_vae conditional_vae_hard neighbour_completion neighbour_completion_hard stacked stacked_no_analytic stacked_no_coupling gaussian_mlp_hard_calibrated conditional_vae_hard_calibrated neighbour_completion_hard_calibrated --draws 32 --grid 129 --batch 32 --eval-pairs 64 || exit /b 1
python -m cardinal_v2 report --out results_pilot_reproduction/hfref --bootstrap 2000 || exit /b 1
python -m cardinal_v2 prepare-synthetic --n 600 --out cache/synthetic_pilot.npz || exit /b 1
python -m cardinal_v2 train --cache cache/synthetic_pilot.npz --out results_pilot_reproduction/synthetic --device cpu --skip-external --rev-epochs 8 --variants risk_only analytic_raw analytic hard coupled hybrid stacked neighbour_completion neighbour_completion_hard --draws 32 --grid 65 --batch 32 --eval-pairs 20 || exit /b 1
python -m cardinal_v2 report --out results_pilot_reproduction/synthetic --bootstrap 1000 || exit /b 1
endlocal
