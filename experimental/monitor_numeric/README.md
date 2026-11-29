# VitalDB monitor-numeric sensitivity analysis

This supplement compares preoperative predictors (P), whole-operation
five-waveform Catch24 features (W), and 96 conventional monitor-numeric
summaries (N). It uses the frozen main shared cohort of the native
amplitude-screened, harmonized EEG study at revision
`04c643482531a0f24d097a4f16ceb99b2be86393`.

The verified VitalDB 1.0.0 recordings provide scalar values for 16
registered tracks. The extractor preserves recorded multiplicity and keeps
finite in-range values in the half-open operative interval on the native
`Case started` clock. It emits float64 mean, median, sample SD, IQR, P05
and P95 per track. The verified release dictionary supplies the units for
three blank native headers. All summaries use equal weight per retained
record. Missingness and extraction counts are stored separately from the
model predictors.

## Run from this worktree

```bash
source /home/exouser/miniforge3/etc/profile.d/conda.sh
conda activate aki_prediction_project_vitaldb_offline
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python -B -m experimental.monitor_numeric.study verify
nice -n 10 ionice -c 3 python -B -m experimental.monitor_numeric.study smoke
python -B -m experimental.monitor_numeric.study run --wait-for-priority
```

- `verify` checks the frozen source, reference fit bundles and outer,
  HPO and calibration assignments. `smoke` writes a bounded diagnostic
  underneath the study root and exercises all three families for both
  outcomes. Diagnostic fits and reports are labeled accordingly.
- `run` waits for the EEG supervisor and prioritized clinical comparator
  evaluation when `--wait-for-priority` is supplied. It hashes and decodes the
  registered scalar tracks in each operation, then runs the 12 new model
  configurations using the saved folds and reference settings. A repeat of
  the same command validates and resumes compatible case and fold artifacts.
  `prepare` stops after the verified feature table and merge.
- `report` verifies the same fit bundles and regenerates the supplement
  from saved calibrated held-out predictions. The definitive comparisons
  use the original 5,000 paired patient-cluster draws and reconcile
  reproduced reference metrics against the EEG summary.

## Outputs

The default root is
`/media/volume/catch22/data/aki_prediction_project/studies/monitor-numeric-sensitivity-v1`.
Under it, `control/` records the registry, verified source, frozen splits,
code identity and fit inventory. `data/processed/` contains the numeric feature
table, extraction counts, missingness, and joined model inputs. Standard
Step 07 fold outputs are under `results/catch22/experiments/main_shared/nested_cv/`.
The supplemental AP table, numeric contrasts, predictor dictionary and
manuscript handoff are under
`results/catch22/paper/main_shared/nested_cv/monitor_numeric/`.

## CPU allocation

Definitive extraction, fitting, and bootstrap reporting default to all CPUs
available to the process. Use `--cpu-budget` to cap the total and `--workers`
to cap native extraction separately. The training scheduler runs independent
configurations concurrently and uses the frozen per-model thread settings.
Bootstrap workers evaluate slices of the same patient draws used by the serial
reporter. Extraction checkpoints retain the same format and validation rules
at every worker count.
