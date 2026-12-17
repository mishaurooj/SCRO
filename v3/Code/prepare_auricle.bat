@echo off
setlocal
cd /d "%~dp0" || exit /b 1
call conda activate cardinal-v2 || exit /b 1
set "AURICLE_ROOT=E:\other\CARDINAL\Dataset\auricle-1.0.1"
if not exist "%AURICLE_ROOT%\activity_labels.csv" (
    echo ERROR: AURICLE dataset not found at "%AURICLE_ROOT%"
    exit /b 1
)
python -m cardinal_v2 prepare-auricle --data "%AURICLE_ROOT%" --out cache/auricle.npz --allow-exclusions %*
if errorlevel 1 exit /b 1
echo Preparation completed. Review cache\auricle.audit.json for exclusions and cohort counts.
endlocal
