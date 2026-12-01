# VitalDB monitor-numeric sensitivity analysis

Both cohorts have validated saved results. For the branch map, draft files,
and manuscript rebuild, start with the
[manuscript handoff](../../.agent/workflows/manuscript-reorientation.md).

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

## Broader ICU cohort

Use `--cohort-scope icu_waveform_sensitivity` for the frozen waveform-qualified
ICU cohort of 5,012 operations from 4,852 patients. Operations with a valid
ICU label remain eligible when postoperative creatinine is missing. The four arms use
the same operations, labels, and patient-grouped folds within this cohort.
The run reuses the six matching ICU reference fits (P and P+W) and trains
six new fits (P+N and P+N+W for LR, XGBoost, and EBM). It uses the same
16-track registry, missingness policy, paired bootstrap, and priority gates.

Run these commands from the checkout that includes the broader ICU option
when the analysis is needed:

```bash
python -B -m experimental.monitor_numeric.study verify --cohort-scope icu_waveform_sensitivity
nice -n 10 ionice -c 3 python -B -m experimental.monitor_numeric.study smoke --cohort-scope icu_waveform_sensitivity
python -B -m experimental.monitor_numeric.study run --cohort-scope icu_waveform_sensitivity --wait-for-priority
```

Pass the same scope to `prepare` or `report` to stop after feature preparation
or regenerate the report from saved predictions. The broader reference fits
must be available for `verify`, and the definitive run requires the validated
broader EEG manifest and a completed broader ICU diagnostic.

The default broader study root is
`/media/volume/catch22/data/aki_prediction_project/studies/monitor-numeric-icu-waveform-sensitivity-v1`.
The three-row ICU table and paired contrasts are written under
`results/catch22/paper/icu_waveform_sensitivity/nested_cv/monitor_numeric/`
inside that root. Interpret the paired AP change within the broader cohort.
AP levels can differ across cohorts because ICU prevalence and case mix differ.

## Replay the completed studies

Use the original revisions in the [branch map](../../.agent/workflows/manuscript-reorientation.md#branches-and-run-status)
for exact replay or resume under the recorded study roots.
