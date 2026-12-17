@echo off
setlocal
cd /d "%~dp0" || exit /b 1
call conda activate cardinal-v2 || exit /b 1
python -m unittest discover -s tests -v || exit /b 1
python -m cardinal_v2 prepare-synthetic --n 100 --out next_smoke/cache.npz || exit /b 1
python -m cardinal_v2 train --cache next_smoke/cache.npz --out next_smoke/v3 --folds 0 --variants risk_only analytic stacked --risk-epochs 1 --rev-epochs 1 --hidden 16 --batch 8 --masks 2 --grid 17 --draws 16 --eval-pairs 12 --joint-rank 1 --skip-external --device cuda || exit /b 1
python -m cardinal_next.run --cache next_smoke/cache.npz --reference next_smoke/v3 --out next_smoke/new --folds 0 --grid 17 --draws 32 --batch 8 --device cuda || exit /b 1
python -m cardinal_next.report --out next_smoke/new --reference next_smoke/v3 || exit /b 1
endlocal
