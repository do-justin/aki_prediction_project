# VitalDB monitor-numeric sensitivity analysis

Both cohorts have validated saved results. For the branch map, draft files,
and manuscript rebuild, start with the
[manuscript handoff](../../.agent/workflows/manuscript-reorientation.md).
The combined manuscript exporter consumes the saved numeric reports and
predictions directly.

## Features and validation

The four input configurations compare preoperative predictors with or without
whole-operation five-waveform Catch24 features and 96 conventional monitor
summaries. They use the frozen amplitude-screened EEG study fitted at
`04c643482531a0f24d097a4f16ceb99b2be86393`.

The verified VitalDB 1.0.0 recordings provide scalar values for 16 registered
tracks. The extractor retains finite in-range observations in
`[opstart, opend)` on the native `Case started` clock. It preserves duplicate
records and computes mean, median, sample SD, IQR, P05, and P95 with equal
record weights. The verified release dictionary supplies units for three blank
native headers. Extraction counts and missingness have separate exports.

Within each cohort, all arms share operations, labels, and patient-grouped
folds. The shared run covers AKI and ICU admission. The broader run uses the
waveform-qualified ICU cohort, including operations with unavailable
postoperative creatinine. Reports use saved calibrated held-out predictions
and the original 5,000 paired patient-cluster draws.

## Replay the completed reports

Activate `aki_prediction_project_vitaldb_offline`. Use the clean original
revisions and study roots below. The recorded clinical root is v5, so pass
`--clinical-root` explicitly. The historical command default points to v4.

```bash
studies=/media/volume/catch22/data/aki_prediction_project/studies
clinical="$studies/vitaldb-clinical-comparators-v5"
eeg="$studies/eeg-vitaldb-native-amplitude-harmonized-v1"

# On the shared replay checkout at d983b36
python -B -m experimental.monitor_numeric.study report \
  --reference-root "$eeg" --output-root "$studies/monitor-numeric-sensitivity-v1" \
  --clinical-root "$clinical"

# On the broader ICU replay checkout at 043781c
python -B -m experimental.monitor_numeric.study report \
  --cohort-scope icu_waveform_sensitivity --reference-root "$eeg" \
  --output-root "$studies/monitor-numeric-icu-waveform-sensitivity-v1" \
  --clinical-root "$clinical"
```

`report` verifies the run identity and regenerates monitor-numeric report
artifacts from saved predictions. For manuscript layout work, use the
[combined manuscript exporter](../eeg/README.md#add-the-monitor-numeric-sensitivity-analysis).

## Start a new study on the integration branch

Use a fresh output root. The consolidated checkout supports both scopes
through `--cohort-scope`.

```bash
source /home/exouser/miniforge3/etc/profile.d/conda.sh
conda activate aki_prediction_project_vitaldb_offline
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
studies=/media/volume/catch22/data/aki_prediction_project/studies
args=(
  --cohort-scope main_shared
  --reference-root "$studies/eeg-vitaldb-native-amplitude-harmonized-v1"
  --output-root "$studies/monitor-numeric-new-study"
  --clinical-root "$studies/vitaldb-clinical-comparators-v5"
)
python -B -m experimental.monitor_numeric.study verify "${args[@]}"
nice -n 10 ionice -c 3 python -B -m experimental.monitor_numeric.study smoke "${args[@]}"
nice -n 10 ionice -c 3 python -B -m experimental.monitor_numeric.study run "${args[@]}" --wait-for-priority
```

- `verify` checks frozen reference fits and outer, tuning, and calibration
  assignments. It records verification and copies the frozen split cache
  into the selected study root.
- `smoke` fits and reports on a bounded diagnostic cohort under
  `diagnostic/`. `prepare` uses a completed smoke report and stops after
  definitive extraction and feature assembly after the EEG and clinical gates pass.
- `run` requires the completed diagnostic and validated reference. With
  `--wait-for-priority`, the launcher waits on the EEG study and the clinical
  evaluation at the supplied clinical root. Compatible runs can resume.

On the integration branch, fitting, extraction, and bootstrap reporting default
to the CPUs available to the process. Use `--cpu-budget` to cap fitting and
reporting and `--workers` to cap extraction. The broader replay revision
`043781c` exposes only the extraction worker option.

## Output layout

Each study root contains frozen identity and fit inventories in `control/`
and numeric features, extraction counts, and missingness in `data/processed/`.
Fitted artifacts are under
`results/catch22/experiments/<scope>/nested_cv/`. The model metrics, paired
contrasts, predictor dictionary, and report manifest are under
`results/catch22/paper/<scope>/nested_cv/monitor_numeric/`.
