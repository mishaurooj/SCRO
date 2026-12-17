@echo off
cd /d "%~dp0"
call conda activate cardinal-m1 || exit /b 1
python -m unittest discover -s tests -v || exit /b 1
python -m cardinal audit --data "E:\other\CARDINAL\Dataset" || exit /b 1
python -m cardinal prepare --data "E:\other\CARDINAL\Dataset" --cache cache || exit /b 1
python -m cardinal train --cache cache --out smoke_results --folds 0 --variants hard coupled --risk-epochs 1 --rev-epochs 1 --batch 2 --masks 2 --dim 32 --grid 17 --eval-pairs 20 || exit /b 1
python -m cardinal report --out smoke_results
