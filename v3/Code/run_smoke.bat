@echo off
cd /d "%~dp0" || exit /b 1
call conda activate cardinal-v2 || exit /b 1
python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.cuda.get_device_name(0))" || exit /b 1
python -m unittest discover -s tests -v || exit /b 1
python -m cardinal_v2 prepare-synthetic --n 200 --out cache/smoke_final.npz || exit /b 1
python -m cardinal_v2 train --cache cache/smoke_final.npz --out smoke_final --folds 0 --risk-epochs 1 --rev-epochs 1 --hidden 16 --batch 16 --masks 2 --grid 17 --draws 8 --eval-pairs 20 --skip-external || exit /b 1
python -m cardinal_v2 report --out smoke_final --bootstrap 100 || exit /b 1
