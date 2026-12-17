@echo off
setlocal
cd /d "%~dp0" || exit /b 1
call conda activate cardinal-v2 || exit /b 1
for %%D in (xor mixture) do (
 python -m cardinal_next.synthetic --kind %%D --out cache/%%D.npz --n 6000 || exit /b 1
 python -m cardinal_v2 train --cache cache/%%D.npz --out results_stress_v3/%%D --variants risk_only hard coupled stacked gaussian_shrinkage --device cuda --skip-external || exit /b 1
 python -m cardinal_next.run --cache cache/%%D.npz --reference results_stress_v3/%%D --out results_next_stress/%%D --device cuda || exit /b 1
 python -m cardinal_next.report --out results_next_stress/%%D --reference results_stress_v3/%%D || exit /b 1
)
endlocal
