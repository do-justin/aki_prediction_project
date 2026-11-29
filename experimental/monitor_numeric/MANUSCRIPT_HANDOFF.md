# Monitor-numeric sensitivity analysis

Keep Table 2 and Figure 3 focused on the primary models and clinical
benchmarks. Place the monitor-numeric sensitivity analysis after the broader
ICU sensitivity paragraph in Results. Table S11 follows Figure S10 in the
supplement. Supplementary Data 1 adds the two numeric-containing input
configurations. The two other arms already appear there. Supplementary Data 2
adds the four paired contrasts for AP and AUROC in each outcome, cohort, and
model family.

## Suggested Methods text

For the monitor-numeric sensitivity analysis, we summarized 16 recorded
monitor measurements from ECG, pulse oximetry, capnography, airway pressure
monitoring, and processed EEG over the operation. We calculated the mean,
median, sample standard deviation, interquartile range, and 5th and 95th
percentiles for each measurement.
We compared models with preoperative predictors and these 96 summaries
with and without whole-operation waveform features. Within each cohort
and outcome, the models used the same operations and patient-grouped folds.
We estimated paired differences using 5,000 patient-cluster bootstrap draws
conditional on saved fits.

## Suggested Results text

When added to preoperative predictors and conventional monitor numerics,
whole-operation waveform features increased average precision for ICU
admission with XGBoost and EBM in both cohorts (paired ΔAP, +0.032 to
+0.045). For AKI, average precision decreased with logistic regression and
XGBoost, and the EBM interval included zero (Table S11).

## Discussion and interpretation

The waveform comparison supports an incremental ICU finding for
XGBoost and EBM beyond the selected conventional monitor summaries. The
AKI results make the overall interpretation outcome- and model-dependent.
The broader ICU cohort overlaps the shared cohort and provides a
sensitivity check on cohort eligibility. The contrast quantifies adding
these waveform descriptors to these numeric summaries. Separate device
processing and missingness may contribute to the observed differences.

In the broader ICU cohort, the preoperative-plus-waveform models had slightly
higher AP than their counterparts that also used numerics for XGBoost and EBM.
Keep this directional comparison separate from the waveform increment over
preoperative predictors plus numerics in Table S11. The paired intervals are
nominal, exploratory, and conditional on the saved fits.

## Replay and rebuild

The saved shared and broader ICU analyses ran at `d983b36` and `043781c`,
respectively. Both commits remain in the consolidated branch history for exact
replay. The [EEG manuscript command](../eeg/README.md#add-the-monitor-numeric-sensitivity-analysis)
uses their saved predictions and reports. Run it after the merge from the
EEG checkout with its configured Word-to-PDF renderer.
