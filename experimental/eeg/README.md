# EEG feasibility study

Future EEG studies on this branch use the same verified local VitalDB release
for all five waveform groups. Build the [native inventory](../../data_preparation/README.md#local-vitaldb-input)
before starting the pilot. Replay completed CSV-era studies from their frozen
checkouts and environments.

This worktree runs the separate VitalDB EEG feasibility analysis. The [original handoff](VitalDB_EEG_Codex_Handoff.md) records the study design and evidence for each QC choice. The EEG study uses the established preoperative variables, AKI and ICU labels, and Catch24 model families. It adds timestamped native EEG and restricts comparisons to a shared five-modality roster in both branches.

## Extractor upgrade

This revision uses `pycatch22 1.0.2` in a separate locked Conda environment and study root. The original `0.4.5` extraction was paused after 35 operation checkpoints. Its code, environment, artifacts and pause record remain under the original branch and study root.

The original 1.0.2 upgrade retained 128 Hz EEG, the signal-quality protocol, and the grouped validation design. It recomputes all five waveform groups with the native 1.0.2 descriptor definitions and order. Explicit `mask_nans=False` preserves undefined descriptors and their window aggregation behavior. Descriptor values can change across versions, including periodicity and embedding distance. Historical feature, model, and split artifacts are version-specific. Verified raw track responses and the frozen track catalog can be copied independently.

In the outcome-blinded comparison, whole-operation Catch24 on one 4-hour-25-minute 128 Hz record took 21 seconds with 1.0.2 and 19 minutes 40 seconds in the 0.4.5 pilot. Three 10-minute excerpts showed 9–14× speedups. The new routine can exit early after the first qualifying periodicity peak, so the gain varies by waveform. The other pinned dependencies passed the lock audit and carry over to this revision.

## Execution checklist

- [x] Preserve the manuscript baseline (`ab39e021468c692fd31e9b3d62f7637d24c4cfaa`) and historical core fitting revision (`fcff7c7c9794e0ea8405814c68176760a2eb9afc`). The local baseline tag is `joms-manuscript-pre-eeg-2026-11-25`. The verified recovery copy is at `/home/exouser/codex-handoffs/joms-manuscript-pre-eeg-2026-11-25`, with a file and display-source inventory, Git bundles, binary replay inputs, and the author document at revision 3160. The release checksum catalog identifies the read-only waveform files.
- [x] Implement the isolated EEG extractor upgrade. The original branch and study remain available. The historical studies read the four comparator waveforms from frozen public-track CSVs and EEG from native packets.
- [ ] Complete and inspect the blinded pilot. Review `pilot/pilot_cases.csv`, the raw/cleaned examples, QC records, and the protocol fingerprint. Review timestamps, units, gap shape, and resources before preparing the definitive cohort.
- [ ] Complete both feature branches and the joint split preflight. Review `data/processed/eeg_attrition.json` and `control/eeg_split_preflight.json`. A split failure in any combination blocks fitting for the entire study.
- [ ] Complete isolated diagnostic fits and reporting in `diagnostic/`. The diagnostic marker binds to the exact code and validated split gate.
- [ ] Complete all 414 configurations and rebuild all displays and companion exports. Confirm that each scope's run manifest is validated and the EEG display manifest traces to the saved artifacts.
- [ ] Review Word and PDF books, rerun protected-source checksum checks, and record definitive resource use and paired EEG effects.

## Amplitude-screened EEG rerun

The strict `eeg-qc-v1` study combined waveform gaps, nonfinite samples, low or unavailable BIS SQI, and amplitude excursions under a 5% limit. The saved-mask audit attributed 1,534 of its 1,958 signal-quality rejections to operations where SQI below 50 alone exceeded 5% of the operative interval. In outcome-blind raw-trace spot checks, some complete low-SQI segments had similar amplitude to nearby unflagged segments, while large excursions also appeared at SQI 100. These observations motivate treating waveform completeness and monitor-reported quality separately.

The `eeg-qc-amplitude-v1` protocol flags missing or nonfinite samples and raw absolute amplitudes above 100 µV. Their union may cover at most 5% of the expected operative interval. It uses linear interpolation with nearest endpoint fill before the existing zero-phase 0.5–50 Hz Butterworth filter. BIS SQI is descriptive metadata and is excluded from the mask, eligibility and predictors. Native 128 Hz sampling, source selection, the variability guard, Catch24, and both extraction branches retain their established settings.

Amplitude excursions can affect direct amplitude statistics and the standardized series used by other Catch24 descriptors. [Seo et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC8040410/), [Giattino et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC5420579/), and [Xi et al.](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0199120) support a ±100 µV screening heuristic for segments or epochs. Our sample-level mask, interpolation, and 5% case rule are adaptations. The cutoff can also flag physiological high-amplitude activity. The protocol was selected on methodological grounds and the outcome-blind trace review, without comparing model performance across QC settings. The earlier strict study is the sensitivity reference. A same-operation comparison would be needed to separate preprocessing effects from selection effects.

The replay projected 5,088 cases passing the EEG screen. With the original four modalities and outcome eligibility applied, it projected 3,153 shared operations in 3,048 patients, with 173 AKI events and 756 ICU admissions, and 5,010 broader ICU operations in 4,851 patients, with 936 ICU admissions. Adding the amplitude mask reduced the projected shared cohort by 36 operations (1.1%) relative to raw completeness alone. Those counts describe the historical hybrid-source run. The native run derives its counts from the verified local inventory and strict-reference replay.

Use `AKI_EEG_QC_PROTOCOL=eeg-qc-amplitude-v1` with a separate study root.
Set `AKI_EEG_W4_REFERENCE` to a
verified strict native study root with the same inventory and extraction
settings. A strict native preparation and split preflight suffice to establish
this reference. After feature extraction and the split preflight, the supervisor checks the new case identities and counts against an independent replay from the strict masks before admitting diagnostic or definitive fits. The confirmation is recorded in `control/eeg_amplitude_cohort_confirmation.json`.

## Native five-waveform run with harmonized sampling

The harmonized profile uses the existing windows' preprocessing for both
feature representations. ECG and PPG use 100 Hz after anti-alias resampling,
Primus capnography and airway pressure use 62.5 Hz, and BIS EEG uses 128 Hz.
The filters, amplitude-only EEG QC, 10-second windows, and aggregation remain
as specified in [METHODS.md](../../METHODS.md#channel-specific-filtering-and-resampling).

Establish the strict native reference first using the verified local inventory:

```bash
source /home/exouser/miniforge3/etc/profile.d/conda.sh
conda activate aki_prediction_project_vitaldb_offline
export RAW_DIR=/media/volume/catch22/projects/aki_prediction_project/data/raw
export AKI_VITALDB_INVENTORY=/media/volume/catch22/projects/aki_prediction_project/data/vitaldb-1.0.0.inventory.json
export AKI_WAVEFORM_SAMPLING=harmonized-v1
export AKI_EEG_QC_PROTOCOL=eeg-qc-v1
export AKI_ARTIFACT_ROOT=/media/volume/catch22/data/aki_prediction_project/studies/eeg-vitaldb-native-harmonized-v1
unset AKI_EEG_W4_REFERENCE
python -B -m run_catch22 eeg-pilot
python -B -m run_catch22 experiments --study-profile eeg --preflight-only
```

Then use the strict native reference for the four non-EEG waveforms in the amplitude run:

```bash
export AKI_EEG_W4_REFERENCE="$AKI_ARTIFACT_ROOT"
export AKI_ARTIFACT_ROOT=/media/volume/catch22/data/aki_prediction_project/studies/eeg-vitaldb-native-amplitude-harmonized-v1
export AKI_EEG_QC_PROTOCOL=eeg-qc-amplitude-v1
python -B -m run_catch22 eeg-pilot
bash experimental/eeg/run_study.sh
```

The harmonized pilots time all five native waveforms on short, median, and long operations. The strict preflight freezes the non-EEG features at the same rates and on the same inventory. Use the supervisor in a dedicated tmux session from a clean, committed worktree. The supervisor records its stage and exit status in `control/eeg-supervisor.status`. The launcher logs to `logs/experiment_log.txt`. A preflight status of `blocked` records a preparation, source, or operational failure. A status of `infeasible` records a scientifically unsupported split. Resumption uses the same code, artifact root, and protocol.

Extraction defaults to one worker per available CPU, bounded by affinity, CPU quota, and remaining operations. `AKI_EXTRACTION_WORKERS` can lower that count.

`results/catch22/eeg_report/` contains the manuscript-layout EEG Word and PDF books, vector figure assets, source tables, paired comparisons, curve data, and numerical explanation exports. The PDF books and standalone table proofs are exported from Word with LibreOffice Writer. Set `AKI_EEG_SOFFICE` to the Writer executable if `soffice` is outside `PATH`. The figure assets remain available as standalone vector PDFs.

To build the five-waveform manuscript package, select the completed amplitude-screened study as `AKI_ARTIFACT_ROOT` and use a separate output directory:

```bash
python -B -m reporting.eeg_study --artifact-root "$AKI_ARTIFACT_ROOT" \
  --processed-dir "$AKI_ARTIFACT_ROOT/data/processed" \
  --manuscript-output "$AKI_ARTIFACT_ROOT/results/catch22/five_waveform_manuscript"
```

This uses the original manuscript display structure with the definitive amplitude-screened results. It writes the two Word and PDF books, standalone displays, plotted data, ablation comparisons, and the display manifest using saved fits and statistics.

The display manifest lists three submission supplement files. The Word
supplement reports predictor missingness in Table S1. Two aggregate CSVs supply
the full ML performance grid and the paired comparisons, respectively. The
second CSV includes the exploratory age and sex results. It also includes
the matched clinical benchmarks and recorded-EBL sensitivity when clinical
scores are supplied. Paired estimates in that CSV are candidate minus reference.

To include clinical scores, add `--clinical-score-root` with the completed
`vitaldb-clinical-comparators-v5` study root and choose a separate
`--manuscript-output` directory for this layout. Table 2 includes clinical
scores before the model rows for each outcome, and Figure 3 includes ASA.
The standalone clinical score results and
ASA precision–recall figure are in `companion/clinical_scores/` outside the
selected supplemental book.

For exploratory subgroup review, the manuscript display manifest also supports
an on-demand aggregate report from the verified held-out predictions:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -B -m reporting.eeg_subgroup_performance /path/to/display_manifest.json \
  /path/to/Exploratory_Sex_and_Age_Performance.csv --workers 4
```

The report uses recorded sex and age under 65 versus 65 or older. It covers the
whole-operation preoperative and combined models in both cohorts, with AP,
AUROC, Brier score, mean predicted risk minus observed risk, and paired
discrimination differences. Intervals use 5,000 patient-cluster draws within
each subgroup. The export includes denominators and counts of unavailable
subgroup values. The numeric-age rule treats source ages masked as `>89` as
unavailable. Empty or single-class subgroups retain their counts and report
only the metrics that can be estimated.

Companion fold explanations export in separate processes. The default uses the available CPU allocation and budgets 1 GiB of available RAM per process. Each parallel worker uses one native compute thread. Set `AKI_REPORT_CPU_BUDGET` to lower the limit. To rebuild displays directly from validated saved fits and comparison tables, run the following command with the study paths set above. Use `--fold-workers 1` for a serial export.

```bash
python -B -m reporting.eeg_study --artifact-root "$AKI_ARTIFACT_ROOT" \
  --processed-dir "$AKI_ARTIFACT_ROOT/data/processed" --fold-workers 8
```

A local benchmark on 120 copied folds across both cohorts, both branches, and all three model families took 143.9 seconds with one worker, 25.5 seconds with eight, and 22.6 seconds with 16. All 400 export files matched after decompressing the gzip CSVs. These timings cover fold export and worker startup.

A completed display manifest records the fold exporter fingerprint and output checksums. Later rebuilds reuse fold explanations when the saved modeling inputs, fold bundle, exporter, and output checksums match. The first rebuild of an older report populates this fingerprint. Missing or damaged exports are regenerated individually. Numerical fold CSVs use gzip level 6.
On the 120-fold benchmark copy, a fresh eight-worker export took 24.0 seconds and verified reuse took 0.55 seconds. The 400 reused files matched byte for byte.

Bootstrap reporting indexes saved draws by configuration for confidence intervals, deltas, and comparisons. It retains the existing draw order, inputs, and provenance checks.

## Fixed study settings

The experimental scope uses the handoff's 23 named configurations and the three cohort–outcome combinations. All 414 configurations are fit independently, including the branch-specific clinical baselines. The shared whole-operation core runs first. Fit LR, XGBoost and EBM with 50 trials, training-partition balancing, and deterministic patient-grouped 5/3/5 validation. Report 5,000 patient-clustered bootstrap draws with seed 0 from the saved outer-test predictions.

The experimental manifests use `eeg_main_shared_v1` and `eeg_icu_waveform_sensitivity_v1` with the existing internal scope keys. Sidecars carry selected EEG source, QC, descriptor availability, both-branch success, immutable inputs and split provenance. The model registry selects clinical variables from the approved whitelist and waveform descriptors from the exact five groups.

### Add the monitor-numeric sensitivity analysis

Use the saved shared and broader ICU monitor-numeric studies with the
clinical manuscript inputs. The manuscript command appends Table S11 and
extends the two existing supplementary CSVs when both roots are supplied.
Select a new output directory for the combined package.

```bash
studies=/media/volume/catch22/data/aki_prediction_project/studies
eeg="$studies/eeg-vitaldb-native-amplitude-harmonized-v1"
python -B -m reporting.eeg_study \
  --artifact-root "$eeg" --processed-dir "$eeg/data/processed" \
  --clinical-score-root "$studies/vitaldb-clinical-comparators-v5" \
  --physiologic-roots "$studies/monitor-numeric-sensitivity-v1" \
                      "$studies/monitor-numeric-icu-waveform-sensitivity-v1" \
  --manuscript-output "$eeg/results/catch22/clinical_physiologic_manuscript"
```

This reads the saved predictions and verifies the comparison cases, folds,
and report checksums. The [manuscript handoff](../monitor_numeric/MANUSCRIPT_HANDOFF.md)
contains suggested Results and Discussion text.
