# VitalDB clinical comparator protocol v3

This supplemental analysis benchmarks established clinical instruments against
saved five-waveform model predictions. The whole-operation comparisons use the
shared cohort for any AKI and ICU admission. The broader waveform-qualified
ICU cohort provides a sensitivity analysis. [Methods](../METHODS.md) defines
the labels, scopes and nested validation.

| Comparator | Outcomes | Discrimination and fixed operating points |
| --- | --- | --- |
| ASA physical status | Any AKI and ICU admission | Recorded preoperative ASA I–IV as an ordinal score. Positive at ASA ≥III for both outcomes. |
| Numeric Surgical Apgar Score | Any AKI and ICU admission | The same operation-level score supplies `10 − SAS` for both discrimination analyses. The AKI cutoff is SAS <5. The ICU cutoff is SAS ≤7. |
| Adapted SPARK index (9 components) | Any AKI | Raw sum of the nine observed components at operation completion. Discrimination only. |

SIM-AKI was retired from the manuscript registry based on its outcome-blinded
57.0% scorable coverage and the burden and uncertainty of indication and
procedure-extent adjudication. The [archived protocol](../archive/docs/vitaldb-clinical-comparators-sim-aki-v2.md)
and commit `000f944` preserve its implementation, tests, and reproduction
commands. Its frozen `vitaldb-clinical-comparators-v1` and
`vitaldb-clinical-comparators-v2` study roots retain the prior audits. The
current analysis uses the longstanding named renal exclusions only.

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

Preoperative dipstick albuminuria and RAAS inhibitor use are structurally
unavailable and contribute six points each to the complete index. Conditional
on the observed definitions and duration substitution, the hypothetical full
score ranges from the observed sum to the observed sum plus 12. Store both
bounds and record whether both land in the same original class (edges 20, 40,
and 60). At the 40-point boundary, a lower bound ≥40 is definite at or above
40, an upper bound <40 is definite below 40, and all others are indeterminate.
These scenarios describe uncertainty from the two omitted components. The
adapted sum has no binary operating point, clinical risk category, or
probability mapping.

### Eligibility reconstruction

Apply SPARK-specific screening to the matched AKI subset. Restrict to adults
in the original surgical departments. General surgery, gynecology, and
urology are represented in VitalDB. Thoracic surgery is outside the source
department categories. Require actual operative duration of at least one hour.
Exclude named nephrectomy or kidney transplant, known baseline dialysis,
explicit deceased-donor procurement, preoperative creatinine ≥4 mg/dL and
eGFR <15 mL/min/1.73 m².

VitalDB provides limited donor and dialysis histories. A record that passes
the observable screen can have unascertained source criteria. The audit
reports these separately from a missing observable eligibility field. We
retain repeat operations and the existing 72-hour creatinine outcome. The
original study used the first operation, excluded recent preoperative
creatinine increases, and followed postoperative creatinine for up to two
weeks. We lack comparable complete preoperative trajectories and use the
existing study's baseline measurement and outcome ascertainment. These
differences and the omitted predictors limit inference to the adapted
instrument on the matched VitalDB subset.

## Surgical Apgar and ASA

Use the recorded ASA class I–IV and keep emergency status separate. Missing
or invalid class remains unavailable.

For SAS, use recorded EBL in mL, retaining documented zero and excluding
missing, negative and nonfinite amounts. Use the verified native
`Solar8000/HR`, `Solar8000/ART_MBP` and `Solar8000/NIBP_MBP` observations
relative to the case-start EVENT clock in `[opstart, opend)`. Retain HR
20–200 bpm and MAP 25–180 mmHg. Calculate the nadir of observed medians from
operation-anchored five-minute bins, including the observed portion of the
last bin. Prefer arterial MAP within a bin. Use cuff MAP for bins without
valid arterial observations. Detect new cuff readings before cropping from a
changed value or a gap longer than 10 seconds. Duplicate timestamps count
once and conflicting values at a timestamp are discarded. Require at least
two distinct usable timestamps for each operative measure. Preserve the
existing component cut points, artifact checks, and missingness policies.

The native data lack adjudicated pathological bradyarrhythmias, so SAS is a
numeric approximation. EBL is a recorded case summary with uncertain
availability at the exact end of surgery. SAS <5 was associated with AKI in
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
  --output-root "$studies/vitaldb-clinical-comparators-v3"
)
python -B -m results_recreation.clinical_comparators audit "${comparator_args[@]}"
python -B -m results_recreation.clinical_comparators score "${comparator_args[@]}"
python -B -m results_recreation.clinical_comparators evaluate "${comparator_args[@]}"
```

- `audit` reads the confirmed roster and whitelisted inputs. It freezes the
  protocol, tabular scores, and blinded availability, eligibility, score
  distribution, ties, and class-boundary analysis in `feasibility.json`.
  Native smoke checks use a bounded case sample.
- `score` writes `scores.csv` and `score_manifest.json`. Its resumable
  operation-level checkpoint stores one SAS extraction for both outcomes.
  Use `--limit-cases 12` for an isolated smoke. A bounded run remains
  incomplete for evaluation.
- `evaluate` validates each definitive native amplitude-harmonized scope
  and comparison inventory and aligns case, patient, label and outer-fold
  identities. It reports AP, AUROC and paired model-minus-comparator
  differences from 5,000 shared, unstratified patient-cluster draws (seed 0).
  Every comparison uses the same operations for the clinical score and ML
  configurations. Report matched and original cohort prevalence and ML AP
  and AUROC to describe selection. Use saved ML classifications and the
  fixed ASA and SAS cutoffs for binary performance.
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
6. [Toyonaga et al. SAS and AKI after emergency surgery](https://pubmed.ncbi.nlm.nih.gov/28849594/).
7. [Lone et al. SAS and AKI after radical cystectomy](https://doi.org/10.1016/j.urolonc.2021.09.006).
8. [Lavezzo et al. postoperative ICU consensus](https://pmc.ncbi.nlm.nih.gov/articles/PMC11995668/).
9. [VitalDB parameter definitions](https://vitaldb.net/docs/?documentId=OpenDataset/Overview.md) and [PhysioNet release](https://physionet.org/content/vitaldb/1.0.0/).
10. [VitalDB metrology atlas cuff measurement analysis and implementation](https://vitaldb.metrology-atlas.org/examples/cuff-vs-arterial.html).
