@echo off
cd /d "%~dp0"
call conda activate cardinal-m1 || exit /b 1
for %%K in (17 33 65 129) do (
    python -m cardinal train --cache cache --out sensitivity_grid_%%K --variants coupled --grid %%K || exit /b 1
    python -m cardinal report --out sensitivity_grid_%%K || exit /b 1
)
for %%C in (0 0.01 0.1 1.0) do (
    python -m cardinal train --cache cache --out sensitivity_coupling_%%C --variants coupled --coupling %%C || exit /b 1
    python -m cardinal report --out sensitivity_coupling_%%C || exit /b 1
)
