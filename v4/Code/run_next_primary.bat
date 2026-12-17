@echo off
setlocal
cd /d "%~dp0" || exit /b 1
call conda activate cardinal-v2 || exit /b 1
if not defined V3_RESULTS set "V3_RESULTS=..\v3code\results_final"
if not exist "%V3_RESULTS%\hfref" if exist "results_final\hfref" set "V3_RESULTS=results_final"
python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.get_device_name(0))" || exit /b 1
for %%D in (hfref auricle synthetic) do (
 if not exist "cache\%%D.npz" (echo Missing cache\%%D.npz. Copy the original V3 cache. & exit /b 1)
 if not exist "%V3_RESULTS%\%%D\seed_42\fold_0\risk.pt" (echo Missing original V3 checkpoint for %%D. Set V3_RESULTS. & exit /b 1)
 echo Reference: "%V3_RESULTS%\%%D"
 python -m cardinal_next.run --cache cache/%%D.npz --reference "%V3_RESULTS%\%%D" --out results_next/%%D --seed 42 --device cuda || exit /b 1
 python -m cardinal_next.report --out results_next/%%D --reference "%V3_RESULTS%\%%D" || exit /b 1
)
endlocal
