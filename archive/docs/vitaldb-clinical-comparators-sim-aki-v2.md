# Archived VitalDB clinical comparator protocol v2

This protocol records the completed outcome-blinded SIM-AKI feasibility work. The active manuscript registry is in the [current comparator protocol](../../results_recreation/clinical_comparators.md). Use commit `000f944` for the exact v2 code, tests, and reproduction commands.

This supplemental analysis benchmarks three clinical instruments against saved
five-waveform model predictions. The whole-operation comparisons use the
shared cohort for any AKI and ICU admission. The broader waveform-qualified
ICU cohort provides a sensitivity analysis. [Methods](../../METHODS.md) defines
the labels, scopes and nested validation.

## Sources and prediction time

| Score | VitalDB inputs | Published definitions and analysis choices |
| --- | --- | --- |
| ASA physical status | Raw `asa` before surgery | Ordinal class I–IV for AP/AUROC, positive at ≥III. Emergency status is separate. Invalid or missing class is unavailable. |
| SIM-AKI | `age`, `sex`, `asa`, `preop_dm`, `emop`, `preop_hb`, `preop_alb`, `preop_cr`, `intraop_rbc`, `opstart`, `opend`, and the procedure mapping | Use the published PI1 and PI2 with the no-AKI logit fixed at zero. The two AKI probabilities from a single softmax sum to the any-AKI prediction. Risk groups are <2%, 2% to <10%, and ≥10% on the unrounded probability. |
| Surgical Apgar Score | Native `Solar8000/HR`, `Solar8000/ART_MBP`, `Solar8000/NIBP_MBP`, operation bounds and `intraop_ebl` | Use the published point components with fractional medians scored on continuous intervals. Use `10 − SAS` for AP/AUROC and SAS ≤7 for classification. |

**SIM-AKI.** Table 2 and the final equations specify all coefficients,
hypoalbuminemia at <3.5 g/dL, and eGFR categories. Use 30 to <45, 45 to <60,
and ≥60 mL/min/1.73 m². The main article leaves the anemia cutoff and CKD-EPI
version unspecified. The supplement link and public Shiny calculator did not
provide independently verifiable definitions in the source review. Use the
documented VitalDB adaptations of preoperative hemoglobin <13 g/dL for recorded
male sex and <12 g/dL for recorded female sex (nonpregnant reference), and the
race-free CKD-EPI 2021 creatinine equation. Treat the sex and age inputs as
recorded. An age recorded as `>89` is unavailable for the continuous equation.
Interpret RBC units >0 as transfused and recorded zero as no transfusion.
Missing or invalid amounts remain unavailable. Use positive operative duration
`(opend - opstart) / 3600` in hours.

Restrict SIM-AKI to adults with scorable inputs and demonstrable major
noncardiac operations. Exclude definite nephrectomy, kidney transplantation,
baseline dialysis, creatinine ≥2 mg/dL, and eGFR <30. Unknown dialysis status
is recorded separately because VitalDB lacks a complete baseline dialysis
field. Retain repeated operations and the study's existing 72-hour
ascertainment rules. The source used the first operation per patient, excluded
early deaths, and targeted any AKI within seven days. The SNUH validation
period spans VitalDB collection, so the degree of cohort overlap is unknown.

The versioned procedure mapping uses `dx`, `opname`, and contextual
`optype`, `approach`, and `department`. Cancer surgery requires an operative
indication of confirmed or suspected malignancy. VitalDB's recorded diagnosis
has no verified assignment timestamp and serves as a proxy for the operative
indication. Major abdominal surgery requires intraperitoneal access and organ
resection. The v2 dictionary uses reviewed procedure names and anatomically
corroborated indications. An exact thoracic metastasectomy can corroborate an
active malignancy recorded at a distant primary site. A named
pancreaticoduodenectomy can corroborate an explicitly duodenal malignancy
because that operation includes duodenal resection. Generic nodules, ambiguous
operation extent, and conflicts remain unknown.

The review queue prioritizes cases where the procedure mapping is the only
barrier to scoring. Review those records using dated preoperative indications
or operative reports before consulting outcomes. The v1 audit remains
available under its original study root and commit `53715cd`. Use a separate
root for each frozen mapping revision.

**Surgical Apgar.** Use recorded EBL in mL, retaining documented zero and
excluding missing, negative and nonfinite amounts. Use original scalar
observations relative to the native case-start EVENT clock within
`[opstart, opend)`. Retain HR 20–200 bpm and MAP 25–180 mmHg. Compute medians
within consecutive, operation-anchored 300-second bins, including the
observed portion of the last bin. Use arterial MAP where valid samples exist
in the bin, then cuff MAP. The native monitor repeats its last cuff MAP.
Identify new cuff readings before cropping from a changed value or a gap
longer than 10 seconds, following the VitalDB metrology analysis. This
limits held-value overcounting and can miss an unchanged repeat cuff cycle.
Duplicate timestamps count once and conflicting values at a timestamp are
discarded. The minimum usable median for each
measure requires at least two distinct usable timestamps across the case.
Record sampling cadence, source mix, artifacts and coverage separately.

EBL points are 3 through 100 mL, 2 through 600, 1 through 1,000, and 0 above
1,000. MAP points are 0 below 40 mmHg, 1 from 40 to <55, 2 from 55 to <70, and
3 from 70. HR points are 4 through 55 bpm, 3 through 65, 2 through 75, 1 through
85, and 0 above 85. The native release has no adjudicated pathological
bradyarrhythmia data for applying the original rhythm exception. The output
is a numeric Surgical Apgar approximation. VitalDB supplies intraoperative EBL
and RBC case totals without time-stamped administration records for these
fields. Availability at the exact operative cutoff is unverified. Interpret
both end-of-operation estimates as retrospective benchmarks.

## Reproduction

Run from the comparator worktree with the locked native environment. All
outputs, including case-level scores and the procedure review queue, belong
in the separate study root on the research volume.

```bash
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate aki_prediction_project_vitaldb_offline
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export AKI_VITALDB_INVENTORY=/media/volume/catch22/projects/aki_prediction_project/data/vitaldb-1.0.0.inventory.json
studies=/media/volume/catch22/data/aki_prediction_project/studies
comparator_args=(
  --study-root "$studies/eeg-vitaldb-native-amplitude-harmonized-v1"
  --raw-dir /media/volume/catch22/projects/aki_prediction_project/data/raw
  --output-root "$studies/vitaldb-clinical-comparators-v2"
)
python -B -m results_recreation.clinical_comparators audit "${comparator_args[@]}"
python -B -m results_recreation.clinical_comparators score "${comparator_args[@]}"
python -B -m results_recreation.clinical_comparators evaluate "${comparator_args[@]}"
```

- `audit` reads the confirmed roster and whitelisted predictors and samples
  native tracks across source combinations and operative durations. Review
  `feasibility.json`, `procedure_review.csv`, `native_smoke.json` and the
  full ASA and SIM-AKI extract in `tabular_scores.csv`.
  `protocol.json` records the coefficients, thresholds, frozen specification
  and source identities, and the checksums of the audit outputs.
- `score` writes `scores.csv` and `score_manifest.json` with availability
  and QC. An interrupted extraction resumes from the protocol-bound SQLite
  checkpoint. Use `--limit-cases 12` for a bounded smoke. The next full run
  can reuse the checkpoint. A bounded extract is incomplete for evaluation.
- `evaluate` validates each definitive native amplitude-harmonized scope
  and its comparison inventory, aligns case, patient, label and fold
  identities, and uses saved calibrated probabilities and class labels.
  It reports model-minus-score AP and AUROC with nominal 95% percentile
  intervals from 5,000 shared, unstratified patient-cluster draws (seed 0).
  Each pair uses exactly the scorable operations for that comparator. Raw
  ASA and SAS probability metrics are inapplicable. SIM-AKI Brier score
  describes transfer to the 72-hour label. The fixed thresholds are research
  operating points for observed outcomes.
- The evaluation exports `metrics.csv`, `paired_comparisons.csv`,
  `matched_coverage.csv`, a Word supplement, manuscript text and provenance
  in `evaluation_manifest.json`. Exit status 2 identifies pending scopes.
  Valid scopes can be reported while another scope is pending. Scientific
  and integrity failures return status 1.

## References

1. [Sim et al. SIM-AKI development and validation, Table 2 and equations](https://pmc.ncbi.nlm.nih.gov/articles/PMC13429003/).
2. [WHO adult hemoglobin thresholds, Table 1](https://iris.who.int/bitstream/handle/10665/85839/WHO_NMH_NHD_MNM_11.1_eng.pdf).
3. [Gawande et al. Original Surgical Apgar Score](https://pubmed.ncbi.nlm.nih.gov/17254923/).
4. [Regenbogen et al. SAS validation and electronic-record extraction](https://jamanetwork.com/journals/jamasurgery/fullarticle/404409).
5. [Lavezzo et al. ASA and SAS operating points in postoperative ICU planning](https://pmc.ncbi.nlm.nih.gov/articles/PMC11995668/).
6. [VitalDB parameter definitions](https://vitaldb.net/docs/?documentId=OpenDataset/Overview.md) and [PhysioNet release](https://physionet.org/content/vitaldb/1.0.0/).
7. [VitalDB metrology atlas cuff measurement analysis and open implementation](https://vitaldb.metrology-atlas.org/examples/cuff-vs-arterial.html).
8. [NCI description of the organs resected during pancreaticoduodenectomy](https://www.cancer.gov/publications/dictionaries/cancer-terms/def/whipple-procedure).
9. [NCI definition of metastasectomy](https://www.cancer.gov/publications/dictionaries/cancer-terms/def/metastasectomy).
