@echo off
setlocal
cd /d "%~dp0" || exit /b 1
call conda activate cardinal-v2 || exit /b 1
if not defined V3_RESULTS set "V3_RESULTS=..\v3code\results_final"
if not exist "%V3_RESULTS%\hfref" if exist "results_final\hfref" set "V3_RESULTS=results_final"
echo This script expects V3 checkpoints for all three seeds. Run V3 full separately if missing.
for %%D in (hfref auricle synthetic) do (
 for %%S in (42 123 2026) do (
  python -m cardinal_next.run --cache cache/%%D.npz --reference "%V3_RESULTS%\%%D" --out results_next/%%D --seed %%S --device cuda || exit /b 1
 )
 python -m cardinal_next.report --out results_next/%%D --reference "%V3_RESULTS%\%%D" || exit /b 1
)
endlocal
