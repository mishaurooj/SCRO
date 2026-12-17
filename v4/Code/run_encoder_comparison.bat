@echo off
setlocal
cd /d "%~dp0" || exit /b 1
call conda activate cardinal-v2 || exit /b 1
if not exist cache\hfref.npz call prepare_hfref.bat || exit /b 1
if not exist wave_cache\manifest.json (
 python -m cardinal prepare --data "E:\other\CARDINAL\Dataset" --cache wave_cache || exit /b 1
)
for %%S in (42 123 2026) do (
 for %%F in (0 1 2 3 4) do (
  if not exist cache\wave_%%S_%%F.npz (
   python -m cardinal_v2 prepare-wave-features --features cache/hfref.npz --wave-cache wave_cache --out cache/wave_%%S_%%F.npz --seed %%S --fold %%F --device cuda || exit /b 1
  )
  python -m cardinal_v2 train --cache cache/wave_%%S_%%F.npz --out results_encoder_augmented/hfref --seed %%S --folds %%F --skip-external --variants risk_only analytic hard coupled hybrid stacked neighbour_completion neighbour_completion_hard neighbour_completion_hard_calibrated || exit /b 1
 )
 python -m cardinal_v2 train --cache cache/hfref.npz --out results_encoder_features/hfref --seed %%S --skip-external --variants risk_only analytic hard coupled hybrid stacked neighbour_completion neighbour_completion_hard neighbour_completion_hard_calibrated || exit /b 1
)
python -m cardinal_v2 report --out results_encoder_features/hfref || exit /b 1
python -m cardinal_v2 report --out results_encoder_augmented/hfref || exit /b 1
endlocal
