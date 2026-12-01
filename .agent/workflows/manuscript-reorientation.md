# VitalDB manuscript handoff

Start here when resuming the five-waveform manuscript. The integration work is
paused on `codex/vitaldb-physiologic-manuscript`. Its reporting implementation
was committed at `463cf81`. The live author manuscript is **VitalDB Catch22
Draft** in Google Docs. The reporting code, author manuscript, and generated
drafts are stored separately.

## Branches and run status

| Workstream | Branch and revision | State |
| --- | --- | --- |
| EEG and manuscript baseline | `codex/eeg-amplitude-qc` at `ee0e12c` | The amplitude-screened five-waveform study is complete. Both scopes have validated manifests for the 414 configurations. |
| Clinical predictors and benchmarks | `codex/vitaldb-clinical-comparators` at `ee0e12c` | Complete and already incorporated into the EEG baseline. The saved v5 evaluation supplies ASA-PS, Surgical Apgar Score, and adapted SPARK. |
| Shared-cohort monitor numerics | `codex/vitaldb-monitor-numeric-parallel` at `d983b36` | Complete. Exact replay uses this revision and the shared study root. |
| Broader ICU monitor numerics | `codex/vitaldb-monitor-numeric-broader-icu` at `043781c` | Complete. Exact replay uses this revision and the broader study root. |
| Manuscript integration | `codex/vitaldb-physiologic-manuscript` | Includes the EEG baseline, both replay revisions, and the combined saved-result exporter. The final Table 2 layout and manuscript wording are editorial work in progress. |

The EEG and clinical branch tips above are the saved local revisions. If the
remote EEG branch points to an earlier commit, recover `ee0e12c` from this
integration branch or the checkpoint bundle.

The shared cohort has 3,156 operations from 3,050 patients, with 174 AKI
events and 757 ICU admissions. The broader ICU cohort has 5,012 operations
from 4,852 patients, with 940 ICU admissions. The four monitor-numeric
configurations use identical operations, outcomes, and patient-grouped outer
folds within each cohort. The broader ICU cohort includes the shared
operations and tests sensitivity to cohort eligibility.

## Where to find the work

The attached research volume holds the saved inputs and study artifacts.
All four study directories are under
`/media/volume/catch22/data/aki_prediction_project/studies/`.

| Study directory | Saved material |
| --- | --- |
| `eeg-vitaldb-native-amplitude-harmonized-v1` | Frozen five-waveform features, manifests, fits, held-out predictions, and manuscript outputs |
| `vitaldb-clinical-comparators-v5` | Validated clinical score audit and matched comparisons |
| `monitor-numeric-sensitivity-v1` | Shared AKI and ICU results |
| `monitor-numeric-icu-waveform-sensitivity-v1` | Broader ICU results |

Look under `results/catch22/` inside the EEG study for these outputs:

- `clinical_comparator_manuscript/` contains the verified manuscript baseline.
  Table 2 has grouped model rows and clinical scores. Figure 3 includes ASA-PS.
  Table S1 includes missingness, and Supplementary Data 2 includes age and sex.
- `physiologic_manuscript_draft/` contains the draft Word supplement with
  **Table S11** after Figure S10 and both expanded supplementary CSVs.
  Data 1 adds the two numeric-containing model configurations. Data 2 adds
  all 72 paired monitor-numeric AP and AUROC contrasts.
- `physiologic_ap_gain_exploration/` contains the procedure, department, and
  ASA-PS exploration, its replay script, and Table 2 layout proofs. Start
  with **`Table_2_consistent_input_labels_proof.docx`** or its PDF. It lists
  each input combination directly, pairs both waveform summaries under a
  shared label, and fits the 35 baseline and 12 new rows on one page. The earlier
  `Table_2_windowing_and_sensitivity_proof` used a separate paired AP panel. The
  procedure and ASA-PS exploration is a standalone file.

The checkpoint at
`/media/volume/catch22/checkpoints/vitaldb-physiologic-manuscript-463cf81/`
contains the verified artifact archive, including the scratch combined
build, the editable drafts, and the earlier Table 2 alternatives. The latest bundle is linked from
`/media/volume/catch22/checkpoints/vitaldb-physiologic-manuscript-latest.md`.

## Resume the manuscript

1. Review the latest Table 2 proof and settle its final layout. The current
   exporter produces the clinical version of Table 2 and Figure 3 and puts
   the monitor-numeric sensitivity results in Table S11 and the CSVs.
   The new Table 2 proof is an editorial draft, with its implementation in
   the exporter pending a layout decision.
2. Use the [EEG combined rebuild command](../../experimental/eeg/README.md#add-the-monitor-numeric-sensitivity-analysis)
   with both completed numeric studies and the v5 clinical inputs. Give
   each package a separate output path. The verified scratch build used
   saved predictions and reproduced the baseline clinical displays while
   appending Table S11 and the CSV rows. The manuscript rebuild requires no
   new model fits.
3. Review the manuscript wording and package before deciding when to merge
   the integration branch into the EEG manuscript branch.

## Interpretation for the draft

The numeric sensitivity analysis uses six operation-level summaries of each
of 16 recorded monitor tracks. Estimates are paired using 5,000 patient
cluster bootstrap draws conditional on the saved fits. See the
[monitor-numeric runbook](../../experimental/monitor_numeric/README.md) for
feature definitions and replay commands.

The manuscript's strongest incremental waveform finding is ICU admission.
Adding whole-operation waveforms to preoperative predictors and monitor
numerics improved AP for XGBoost and EBM in both cohorts. For AKI, that
waveform increment lowered AP for logistic regression and XGBoost. The EBM
interval included zero. Adding numerics to preoperative predictors improved
XGBoost AKI AP, with the observed gain concentrated in transplant operations.
Interpret the transplant and ASA-PS findings as post hoc observations about
discrimination. The paired intervals are nominal and exploratory.
The matched clinical benchmark result concerns the evaluated scores on
scorable operations. The age and sex sensitivity estimates can be summarized
briefly with the details in Supplementary Data 2.

## Earlier work

Use [METHODS](../../METHODS.md) for the scientific protocol, [RESULTS](../../RESULTS.md)
for the earlier study artifacts, and the [November 4 archive](../../archive/docs/manuscript-reorientation-2026-11-04.md)
for the original four-waveform workflow. The historical display exports and
revision record are under `outputs/manuscript-revision/`. The
[window-duration pilot](window-duration-pilot.md) and INSPIRE mortality-label
timing review are separate research threads.
