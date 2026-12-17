
# V2 

## Goal
Learn distributions of future predicted risk given available ECG/PCG or ECG/PCG/PPG observations. Preserve the conditional distribution mean exactly (numerical tolerance), and test a conditional-CDF moment objective. No guarantee of performance or ICML acceptance. 
## Install and run (Anaconda Prompt)
Extract the contents of this ZIP directly into `E:\other\CARDINAL\Code\v2code`. Do not overwrite the original V1 project or results. Keep datasets under `E:\other\CARDINAL\Dataset`.

```bat
cd /d E:\other\CARDINAL\Code\v2code
setup_gpu.bat
conda activate cardinal-v2
nvidia-smi
run_smoke.bat
prepare_hfref.bat
audit_auricle.bat
prepare_auricle.bat
run_primary.bat
```

The smoke run uses synthetic data, all model variants, one fold, and one epoch. It verifies CUDA; an actual local GPU is required. `setup_gpu.bat` assumes a driver/GPU compatible with the PyTorch CUDA 12.8 wheel; consult https://pytorch.org/get-started/locally/ for another wheel if necessary. CPU fallback explicitly uses `--device cpu`. Run `nvidia-smi -l 1` in a second prompt to monitor GPU usage.

## Full experiments
After checking the development-only `results_primary` and deciding on a fixed protocol (do not tune on the external cohort), run:

```bat
run_full.bat
run_sensitivity.bat
```

`run_full.bat`: all three datasets, five folds, three seeds 42/123/2026, all 17 variants. This is a substantial workload, especially synthetic generative sampling. It includes the HFrEF community test; that cohort was already inspected in V1 and in a V2 engineering pilot, so it is no longer untouched. Seek a fresh external cohort for confirmatory claims. `run_sensitivity.bat`: development-only grid size/coupling weight/risk coherence ablation; separate output directories. Results from sensitivity runs are exploratory; selecting a hyperparameter from outer folds and reporting the same outer folds as confirmatory is invalid. Nested validation or a preregistered fixed configuration is required for a confirmatory experiment.

Individual GPU command:
```bat
python -m cardinal_v2 train --cache cache/hfref.npz --out results/hfref --seed 42
python -m cardinal_v2 report --out results/hfref
```
Run a single HFrEF fold first if desired (new output folder):
```bat
python -m cardinal_v2 train --cache cache/hfref.npz --out smoke_hfref --folds 0 --risk-epochs 2 --rev-epochs 2 --batch 8 --masks 4 --hidden 32 --grid 33 --eval-pairs 20 --draws 8 --skip-external
```
If CUDA runs out of memory, reduce `--batch` (8, 16), `--masks` (4), `--draws` (32), or use fewer pairs for debugging only. Use identical settings for final comparisons and a fresh output folder when settings change. A cached SHA-256 and exact protocol are checked. Existing complete variants are skipped; interrupted variants can be rerun. There is no mid-epoch resume. The batch files use default paths provided by the user; override with direct Python CLI commands when needed. GPU compute is FP32 for stability, not automatic mixed precision in V2.

## Model variants (same teacher, same panel)
| CLI | Method |
| --- | --- |
| risk_only | Point mass at current risk |
| point | Learned scalar revision projected to grid |
| unconstrained | Direct categorical distribution |
| soft | Soft martingale penalty |
| hard | Exact mean constraint |
| coupled | Exact mean + fixed witness distributional coupling |
| legacy_critic | V1-style learned residual critic |
| calibrated | Coupled + validation-only mean-preserving calibration |
| hard_calibrated | Hard + same calibration protocol |
| unconstrained_calibrated | Unconstrained + temperature calibration |
| no_target | Explicit target conditioning removed |
| gaussian_mlp | Conditional diagonal Gaussian completion |
| conditional_vae | Conditional latent-variable completion, EDDI-inspired |
| supervised_latent | Supervised latent-variable completion, PRIMO-inspired |
| autoregressive_completion | Arbitrary subset triangular Gaussian completion, ACFlow-inspired |
| neighbour_completion | Nonparametric neighbour conditional completion |
| gaussian_shrinkage | Joint shrinkage Gaussian conditional completion |

