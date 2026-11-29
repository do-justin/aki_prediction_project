# VitalDB clinical comparator protocol v5

This supplemental analysis benchmarks established clinical instruments against
saved five-waveform model predictions. The whole-operation comparisons use the
shared cohort for any AKI and ICU admission. The broader waveform-qualified
ICU cohort provides a sensitivity analysis. [Methods](../METHODS.md) defines
the labels, scopes and nested validation.

| Comparator | Outcomes | Discrimination and fixed operating points |
| --- | --- | --- |
| ASA physical status | Any AKI and ICU admission | Recorded preoperative ASA I–IV as an ordinal score. Positive at ASA ≥III for both outcomes. |
| Numeric Surgical Apgar Score | Any AKI and ICU admission | The same operation-level score supplies `10 − SAS` for both discrimination analyses. The AKI cutoff is SAS ≤4. The ICU cutoff is SAS ≤7. The principal comparisons include eligible zero-EBL imputations. A recorded-EBL-only sensitivity repeats the matched comparisons. |
| Adapted SPARK index (9 components) | Any AKI | Raw sum of the nine observed components at operation completion. Positive at ≥40 points. |

SIM-AKI was retired from the manuscript registry based on its outcome-blinded
57.0% scorable coverage and the burden and uncertainty of indication and
procedure-extent adjudication. The [archived protocol](../archive/docs/vitaldb-clinical-comparators-sim-aki-v2.md)
and commit `000f944` preserve its implementation, tests, and reproduction
commands. Its frozen `vitaldb-clinical-comparators-v1` and
`vitaldb-clinical-comparators-v2` study roots retain the prior audits. The v3 SPARK feasibility audit is frozen at commit `1be9025` and under
`vitaldb-clinical-comparators-v3`.

## Adapted SPARK index

Figure 4 of Park et al. supplies the component weights. Supplemental Method 1
and Table 5 confirm the laboratory definitions, creatinine-based CKD-EPI, and
continuous duration. The [authors’ calculator](https://github.com/SNUHnephrology/postop/blob/d740a2968317361b2f878bbc7ccd5996df52e355/src/App.tsx)
multiplies fractional hours by five and uses CKD-EPI 2009 creatinine constants.
We use its non-Black form for compatibility with the original Korean cohorts,
with numerical eGFR evaluated before display rounding. The original study
reported c-statistics of 0.81 in discovery and 0.72 in validation when
substituting actual duration for expected duration. The substitution here
makes this an end-of-operation benchmark.

| Component | VitalDB source | Published points |
| --- | --- | --- |
| Age | `age` in years | <40 gives 0, 40–<60 gives 6, 60–<80 gives 9, ≥80 gives 13 |
| Sex | `sex` | Female 0, male 8 |
| Actual operative duration | `(opend - opstart) / 3600` | Five points per hour, retaining fractional hours |
| Emergency surgery | `emop` | 7 if present |
| Diabetes | `preop_dm` | 4 if present |
| Baseline eGFR | CKD-EPI 2009 from `preop_cr` in mg/dL, age and sex | ≥60 gives 0, 45–<60 gives 8, 30–<45 gives 15, 15–<30 gives 22 |
| Hypoalbuminemia | `preop_alb` in g/dL | 8 for <3.5 |
| Anemia | `preop_hb` in g/dL | 4 for <12 in females or <13 in males |
| Hyponatremia | `preop_na` in mmol/L | 3 for <135 |

The adapted score is the sum of these nine points. Use measured values as
recorded and leave incomplete or invalid retained predictors unavailable.
VitalDB's age of `>89` identifies the oldest age category but leaves numeric
age unavailable for eGFR. The original study selected its latest available
preoperative laboratory results from a three-month window. The VitalDB
clinical-table values serve as the preoperative measures here.

Preoperative dipstick albuminuria and RAAS inhibitor use each contribute six
points to the complete index. Both are unavailable in VitalDB and omitted
from the observed sum. The raw adapted score supplies AP and AUROC. The
published 40-point boundary between classes B and C supplies a fixed binary
operating point. The original numerical intervals A (<20), B (20–<40),
C (40–<60) and D (≥60) describe the observed distribution. Omitting two positive
components can lower the score and change classification at 40. These
numerical classes carry no estimated risk probabilities for VitalDB.

### Analysis population

Use the existing shared VitalDB AKI cohort wherever all nine components
can be scored. Keep all departments and operation types, including
operations shorter than one hour with valid positive elapsed duration.
The original study used selected surgical
departments, a one-hour minimum duration, and first operations. It also
excluded named renal procedures and established or recent kidney dysfunction.
The VitalDB analysis retains repeat operations and the existing 72-hour
creatinine outcome. The source assessed postoperative creatinine for up to
two weeks.

A missing or invalid required measurement leaves the score missing. The
adult CKD-EPI calculation is outside its supported age range below 18.
SPARK Figure 4 supplies no eGFR points below 15 mL/min/1.73 m². These values
leave the adapted score undefined. Keep missing and undefined scores in
the coverage denominator. Recorded department is used for coverage reporting.
[Adult CKD-EPI equations](https://www.niddk.nih.gov/research-funding/research-programs/kidney-clinical-research-epidemiology/laboratory/glomerular-filtration-rate-equations/adults)

## Surgical Apgar and ASA

Use the recorded ASA class I–IV and keep emergency status separate. Missing
or invalid class remains unavailable.

For the principal SAS analyses, use valid recorded estimated blood loss
(EBL), including documented zeros, regardless of transfusion status. When
EBL is blank, use 0 mL for scoring only if the intraoperative red-cell
transfusion field records zero units. Leave SAS unavailable when blank EBL
accompanies a transfusion or unknown transfusion status, or when recorded EBL
is invalid. Transfusion volume cannot recover EBL because transfusion also
depends on baseline anemia and physiological status.

Wanderer et al. benchmarked SAS for unplanned postoperative ICU admission
across 71,996 operations. EBL was undocumented in 28,776 (40.0%) and their
anesthesia system displayed those entries as zero. The authors assigned zero
EBL for SAS and used the nadirs of five-minute HR and MAP medians.

The outcome-blinded VitalDB check found recorded RBC values in every
operation with blank EBL. The median operative duration in the shared cohort
was 95 minutes with blank EBL and 165 minutes with recorded EBL.

| Cohort | Blank EBL | Recorded RBC transfusion among blank EBL | Eligible for zero-EBL imputation |
| --- | ---: | ---: | ---: |
| Shared AKI/ICU | 873 | 5 (0.57%) | 868 |
| Broader ICU | 1,801 | 9 (0.50%) | 1,792 |
| All VitalDB | 2,401 | 12 (0.50%) | 2,389 |

The rule raises EBL availability to 3,151 of 3,156 operations (99.84%) in
the shared cohort and 5,003 of 5,012 (99.82%) in broader ICU before waveform
quality checks. Assigning zero awards the same three points as any EBL
≤100 mL. With actual EBL of 101–600 mL it would raise SAS by one point.
Absence of red-cell transfusion does not establish EBL ≤100 mL, and the
imputation assumption has not been independently validated at SNUH.

Use the verified native `Solar8000/HR`, `Solar8000/ART_MBP` and
`Solar8000/NIBP_MBP` observations
relative to the case-start EVENT clock in `[opstart, opend)`. Retain HR
20–200 bpm and MAP 25–180 mmHg. Calculate the nadir of observed medians from
operation-anchored five-minute bins, including the observed portion of the
last bin. Prefer arterial MAP within a bin. Use cuff MAP for bins without
valid arterial observations. Detect new cuff readings before cropping from a
changed value or a gap longer than 10 seconds. Duplicate timestamps count
once and conflicting values at a timestamp are discarded. Require at least
two distinct usable timestamps for each operative measure.

The native data lack adjudicated pathological bradyarrhythmias, so SAS is a
numeric approximation. EBL is a recorded case summary with uncertain
availability at the exact end of surgery. SAS ≤4 was associated with AKI in
emergency abdominal or cerebral surgery, and the radical cystectomy study
also linked low SAS and AKI. SAS ≤7 is supported by consensus guidance for
elective major abdominal surgery. Use these as population-specific published
operating points for supplemental comparisons.

## Reproduction and reporting

Run from the comparator checkout with the locked native environment. Use the
new study root and keep all case-level artifacts on the research volume.

```bash
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate aki_prediction_project
conda activate aki_prediction_project_vitaldb_offline
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export AKI_VITALDB_INVENTORY=/media/volume/catch22/projects/aki_prediction_project/data/vitaldb-1.0.0.inventory.json
studies=/media/volume/catch22/data/aki_prediction_project/studies
comparator_args=(
  --study-root "$studies/eeg-vitaldb-native-amplitude-harmonized-v1"
  --raw-dir /media/volume/catch22/projects/aki_prediction_project/data/raw
  --output-root "$studies/vitaldb-clinical-comparators-v5"
)
python -B -m results_recreation.clinical_comparators audit "${comparator_args[@]}"
python -B -m results_recreation.clinical_comparators score "${comparator_args[@]}"
python -B -m results_recreation.clinical_comparators evaluate "${comparator_args[@]}"
```

- `audit` reads the confirmed roster and whitelisted inputs. It freezes the
  protocol and tabular scores. `feasibility.json` reports blinded input
  availability, coverage, score distribution, and numerical classes.
  Native smoke checks use a bounded case sample.
- `score` writes `scores.csv` and `score_manifest.json`. Its resumable
  operation-level checkpoint stores one SAS extraction for both outcomes.
  SAS `components_json` includes the recorded `ebl_ml`, the scoring value
  `ebl_used_ml`, the boolean `ebl_imputed`, and the recorded `rbc_units`.
  Use `--limit-cases 12` for an isolated smoke. A bounded run remains
  incomplete for evaluation.
- `evaluate` validates each definitive native amplitude-harmonized scope
  and comparison inventory and aligns case, patient, label and outer-fold
  identities. It reports AP, AUROC and paired model-minus-comparator
  differences from 5,000 shared, unstratified patient-cluster draws (seed 0).
  Every comparison uses the same operations for the clinical score and ML
  configurations. Report matched and original cohort prevalence and ML AP
  and AUROC to describe selection. Use saved ML classifications and the
  fixed comparator cutoffs for binary performance. Include the SPARK
  predictor mapping in the supplemental report.
- Repeat SAS and matched ML evaluation with only scored operations that have
  recorded EBL. The `sas_recorded_ebl_` versions of the three result CSVs
  retain the full sensitivity results. Summarize the sensitivity briefly in
  the supplement.
- The evaluation produces `metrics.csv`, `paired_comparisons.csv`,
  `matched_coverage.csv`, a Word supplement, manuscript text and provenance
  in `evaluation_manifest.json`. Exit status 2 identifies pending scopes.
  Valid scopes can be reported while another scope is pending. Integrity
  failures or incomplete extraction return status 1.

## References

1. [Park et al. SPARK development and validation, Figure 4](https://pmc.ncbi.nlm.nih.gov/articles/PMC6317608/).
2. [Park et al. SPARK supplemental methods and coefficient tables](https://cdn-links.lww.com/permalink/jsn/d/jsn_30_1_2022_12_08_park_2018070757_sdc1.pdf).
3. [Nishimoto et al. independent SPARK validation](https://doi.org/10.1001/jamanetworkopen.2021.27362).
4. [Gawande et al. original Surgical Apgar Score](https://pubmed.ncbi.nlm.nih.gov/17254923/).
5. [Regenbogen et al. electronic-record SAS extraction](https://jamanetwork.com/journals/jamasurgery/fullarticle/404409).
6. [Wanderer JP, Anderson-Dam J, Levine W, Bittner EA. Development and validation of an intraoperative predictive model for unplanned postoperative intensive care. Anesthesiology. 2013, 119(3), 516–524.](https://doi.org/10.1097/ALN.0b013e31829ce8fd)
7. [Toyonaga et al. SAS and AKI after emergency surgery](https://pubmed.ncbi.nlm.nih.gov/28849594/).
8. [Lone et al. SAS and AKI after radical cystectomy](https://doi.org/10.1016/j.urolonc.2021.09.006).
9. [Lavezzo et al. postoperative ICU consensus](https://pmc.ncbi.nlm.nih.gov/articles/PMC11995668/).
10. [VitalDB parameter definitions](https://vitaldb.net/docs/?documentId=OpenDataset/Overview.md) and [PhysioNet release](https://physionet.org/content/vitaldb/1.0.0/).
11. [VitalDB metrology atlas cuff measurement analysis and implementation](https://vitaldb.metrology-atlas.org/examples/cuff-vs-arterial.html).
