@echo off
setlocal
cd /d "%~dp0" || exit /b 1
call conda activate cardinal-v2 || exit /b 1
echo WARNING: HFrEF community cohort was previously examined in V1. This is an external re-evaluation, not a fresh untouched confirmation cohort.
echo Run only after locking model settings; do not select methods using these results.
for %%S in (42 123 2026) do (
 python -m cardinal_v2 train --cache cache/hfref.npz --out results_final_external/hfref --seed %%S --device cuda || exit /b 1
)
python -m cardinal_v2 report --out results_final_external/hfref || exit /b 1
endlocal
