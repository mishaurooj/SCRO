@echo off
setlocal
cd /d "%~dp0" || exit /b 1
call conda activate cardinal-v2 || exit /b 1
python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.get_device_name(0))" || exit /b 1
for %%D in (hfref auricle synthetic) do (
 if not exist cache\%%D.npz (echo Missing cache\%%D.npz. Prepare datasets first. & exit /b 1)
 python -m cardinal_v2 train --cache cache/%%D.npz --out results_final/%%D --seed 42 --skip-external --device cuda || exit /b 1
 python -m cardinal_v2 report --out results_final/%%D || exit /b 1
)
endlocal
