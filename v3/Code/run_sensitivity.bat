@echo off
setlocal
cd /d "%~dp0" || exit /b 1
call conda activate cardinal-v2 || exit /b 1
for %%G in (33 65 129 257) do (
 python -m cardinal_v2 train --cache cache/hfref.npz --out sensitivity_final/grid_%%G --grid %%G --skip-external --variants analytic hard coupled hybrid stacked || exit /b 1
 python -m cardinal_v2 report --out sensitivity_final/grid_%%G || exit /b 1
)
for %%R in (1 2 4 8) do (
 python -m cardinal_v2 train --cache cache/hfref.npz --out sensitivity_final/rank_%%R --joint-rank %%R --skip-external --variants analytic hard coupled hybrid stacked || exit /b 1
 python -m cardinal_v2 report --out sensitivity_final/rank_%%R || exit /b 1
)
for %%W in (0 0.1 1 5) do (
 python -m cardinal_v2 train --cache cache/hfref.npz --out sensitivity_final/weight_%%W --coupling %%W --skip-external --variants hard coupled hybrid stacked || exit /b 1
 python -m cardinal_v2 report --out sensitivity_final/weight_%%W || exit /b 1
)
python -m cardinal_v2 train --cache cache/hfref.npz --out sensitivity_final/legacy_risk --risk-mode coherent --skip-external --variants risk_only hard coupled calibrated || exit /b 1
python -m cardinal_v2 report --out sensitivity_final/legacy_risk || exit /b 1
endlocal
