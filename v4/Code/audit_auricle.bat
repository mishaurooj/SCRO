@echo off
cd /d "%~dp0"
call conda activate cardinal-v2 || exit /b 1
python -m cardinal_v2 audit-auricle --data "E:\other\CARDINAL\Dataset\auricle-1.0.1" || exit /b 1
type "E:\other\CARDINAL\Dataset\auricle-1.0.1\activity_labels.csv"
