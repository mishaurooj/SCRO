@echo off
cd /d "%~dp0"
call conda activate cardinal-v2 || exit /b 1
for %%G in (33 65 129 257) do (
 python -m cardinal_v2 train --cache cache/hfref.npz --out sensitivity/grid_%%G --grid %%G --skip-external --variants coupled calibrated || exit /b 1
 python -m cardinal_v2 report --out sensitivity/grid_%%G || exit /b 1
)
for %%W in (0 0.1 1 5) do (
 python -m cardinal_v2 train --cache cache/hfref.npz --out sensitivity/weight_%%W --coupling %%W --skip-external --variants coupled calibrated || exit /b 1
 python -m cardinal_v2 report --out sensitivity/weight_%%W || exit /b 1
)
python -m cardinal_v2 train --cache cache/hfref.npz --out sensitivity/plain_risk --skip-external --risk-mode plain --variants hard coupled calibrated || exit /b 1
python -m cardinal_v2 report --out sensitivity/plain_risk || exit /b 1
