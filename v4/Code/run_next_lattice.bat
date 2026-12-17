@echo off
setlocal
cd /d "%~dp0" || exit /b 1
call conda activate cardinal-v2 || exit /b 1
for %%D in (hfref auricle) do (
 python -m cardinal_next.run --cache cache/%%D.npz --out results_next_lattice/%%D --variants crossfit_mix crossfit_single --panel single --seed 42 --device cuda || exit /b 1
 python -m cardinal_next.report --out results_next_lattice/%%D || exit /b 1
)
endlocal
