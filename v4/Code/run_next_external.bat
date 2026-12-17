@echo off
setlocal
cd /d "%~dp0" || exit /b 1
call conda activate cardinal-v2 || exit /b 1
if not defined V3_RESULTS set "V3_RESULTS=..\v3code\results_final"
if not exist "%V3_RESULTS%\hfref" if exist "results_final\hfref" set "V3_RESULTS=results_final"
echo Previously examined community cohort: re-evaluation only, not untouched confirmation.
python -m cardinal_next.run --cache cache/hfref.npz --reference "%V3_RESULTS%\hfref" --out results_next_external/hfref --seed 42 --external --device cuda || exit /b 1
python -m cardinal_next.report --out results_next_external/hfref --reference "%V3_RESULTS%\hfref" || exit /b 1
endlocal
