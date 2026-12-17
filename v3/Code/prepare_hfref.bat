@echo off
cd /d "%~dp0"
call conda activate cardinal-v2 || exit /b 1
python -m cardinal_v2 prepare-hfref --data "E:\other\CARDINAL\Dataset" --out cache/hfref.npz || exit /b 1
python -m cardinal_v2 prepare-synthetic --out cache/synthetic.npz --n 6000 || exit /b 1
