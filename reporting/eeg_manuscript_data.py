"""Build the two aggregate supplementary data attachments from verified study outputs."""

import numpy as np
import pandas as pd

from results_recreation.comparisons import METRICS


PERFORMANCE_FILE = "Supplementary_Data_1_ML_Performance.csv"
COMPARISON_FILE = "Supplementary_Data_2_Paired_Comparisons_and_Clinical_Benchmarks.csv"
STUDY_KEYS = ["cohort_scope", "outcome"]
CONTEXT = [*STUDY_KEYS, "branch"]
CLINICAL_KEYS = [*CONTEXT, "comparator", "matched_case_hash", "evaluation_case_hash"]
CANDIDATE = ["candidate_model", "candidate_feature_set"]
DENOMINATORS = ["n_operations", "n_patients", "n_events", "prevalence"]
SUBGROUP = ["subgroup_variable", "subgroup"]
SUBGROUP_COUNTS = ["n_unknown_subgroup_operations", "n_unknown_subgroup_events"]
COMPARISON_COLUMNS = [
    "analysis", "record_type", "comparison_type", "designation", *CONTEXT, *SUBGROUP, "metric",
    *DENOMINATORS, "n_eligible_operations", *SUBGROUP_COUNTS, "clinical_score",
    "reference_model", "reference_feature_set", *CANDIDATE,
    "reference_estimate", "candidate_estimate", "estimate_type", "estimate", "ci_lower", "ci_upper",
    "confidence_level", "interval_status", "bootstrap_replicates", "bootstrap_valid", "bootstrap_seed",
    "threshold", "threshold_policy",
]
MODELS = {"logistic_regression": "Logistic regression", "xgboost": "XGBoost",
          "ebm": "Explainable boosting machine", "clinical_score": "Clinical score"}
CLINICAL_SCORES = {"asa": "ASA-PS", "sas": "Surgical Apgar Score", "spark": "Adapted SPARK"}
CHANNELS = {"ecg": "ECG", "pleth": "PPG", "co2": "capnography (CO₂)", "awp": "airway pressure", "eeg": "EEG"}
INPUTS = {
    "preop_only": "Preoperative only",
    "original_four_waveforms": "Original four waveforms",
    "all_five_waveforms": "All five waveforms",
    "preop_and_original_four": "Preoperative + original four waveforms",
    "preop_and_all_five": "Preoperative + all five waveforms",
    "preop_and_monitor_numerics": "Preoperative + monitor numerics",
    "preop_and_monitor_numerics_and_all_five": "Preoperative + monitor numerics + all five waveforms",
    **{f"{key}_only": f"{name[:1].upper() + name[1:]} only" for key, name in CHANNELS.items()},
    **{f"preop_and_{key}": f"Preoperative + {name}" for key, name in CHANNELS.items()},
    **{f"preop_and_{panel}_minus_{key}": f"Preoperative + {label} waveforms, excluding {name}"
       for panel, label in (("four", "original four"), ("five", "all five"))
       for key, name in CHANNELS.items() if key != "eeg"},
    **CLINICAL_SCORES,
}
CONTEXT_LABELS = {
    "cohort_scope": {"main_shared": "Shared AKI/ICU cohort", "icu_waveform_sensitivity": "Broader ICU cohort"},
    "outcome": {"any_aki": "Any postoperative AKI", "icu_admission": "Postoperative ICU admission"},
    "branch": {"non_windowed": "Whole-operation", "windowed": "Windowed"},
}
COMPARISON_LABELS = {
    **CONTEXT_LABELS,
    "analysis": {"ml": "ML model comparisons", "clinical_matched": "Clinical benchmarks, primary matched analysis",
                 "sas_recorded_ebl": "Surgical Apgar Score, recorded EBL only",
                 "subgroup": "Exploratory subgroup analysis",
                 "physiologic": "Monitor-numeric sensitivity analysis"},
    "record_type": {"paired_comparison": "Paired comparison", "clinical_benchmark": "Matched performance",
                    "subgroup_performance": "Subgroup performance"},
    "comparison_type": {"input": "Input configuration", "ablation": "Reduced waveform panel vs preoperative only",
                        "eeg_increment": "Addition of EEG", "ablation_parent": "Reduced vs full waveform panel",
                        "family": "Model family", "matched_population": "Performance on matched operations",
                        "ml_vs_clinical_score": "ML model vs clinical score",
                        "subgroup_performance": "Performance within subgroup",
                        "subgroup_input": "Combined vs preoperative within subgroup",
                        "waveform_increment_given_numerics": "Waveform increment beyond preoperative inputs and monitor numerics",
                        "waveform_vs_numeric": "Waveforms vs monitor numerics, with preoperative inputs",
                        "numeric_increment_over_preop": "Monitor-numeric increment beyond preoperative inputs",
                        "numeric_increment_given_waveforms": "Monitor-numeric increment beyond preoperative inputs and waveforms"},
    "designation": {"primary": "Primary", "secondary": "Secondary", "exploratory": "Exploratory"},
    "subgroup_variable": {"sex": "Recorded sex", "age_years": "Age at operation"},
    "metric": {"auprc": "Average precision (AP)", "ap": "Average precision (AP)", "auroc": "AUROC",
               "brier": "Brier score", "sensitivity": "Sensitivity", "specificity": "Specificity",
               "precision": "Precision", "f1": "F1 score", "accuracy": "Accuracy",
               "mean_predicted_minus_observed": "Mean predicted risk minus observed event rate"},
    "clinical_score": CLINICAL_SCORES,
    "reference_model": MODELS,
    "candidate_model": MODELS,
    "reference_feature_set": INPUTS,
    "candidate_feature_set": INPUTS,
    "estimate_type": {"candidate_minus_reference": "Candidate minus reference", "performance": "Performance estimate"},
    "interval_status": {"estimated": "Estimated", "not_estimated": "Not estimated"},
    "threshold_policy": {"asa_ge_3": "Positive at ASA-PS III or IV", "sas_le_4": "Positive at SAS ≤4",
                         "sas_le_7": "Positive at SAS ≤7", "spark_ge_40": "Positive at adapted SPARK ≥40",
                         "saved_fold_local_median": "Fold-specific Youden J, threshold shown as median across operations"},
}
INTERVAL_METHOD = "Nominal patient-cluster percentile bootstrap, conditional on saved fits"


def _label_columns(frame, mappings):
    for name, labels in mappings.items():
        values = frame[name]
        labeled = values.map(labels)
        unknown = values.notna() & labeled.isna()
        if unknown.any():
            raise ValueError(f"Unlabeled release values for {name}: {sorted(set(values[unknown]))}")
        frame[name] = labeled
    return frame


def _event_counts(attrition):
    return pd.DataFrame(
        [(scope, outcome, counts["positive_operations"], counts["eligible_operations"])
         for scope, cohort in attrition["scopes"].items() for outcome, counts in cohort["outcomes"].items()],
        columns=[*STUDY_KEYS, "n_events", "n_eligible_operations"],
    )


def _with_counts(frame, events):
    joined = frame.merge(events, on=STUDY_KEYS, how="left", validate="many_to_one")
    if not joined.n_operations.eq(joined.n_eligible_operations).all():
        raise ValueError("Supplementary ML denominators disagree with the validated cohort counts.")
    return joined


def _performance(studies, events):
    frames = pd.concat([study["metrics"] for study in studies.values()], ignore_index=True)
    frames = _with_counts(frames.rename(columns={"n": "n_operations", "threshold": "median_operation_threshold"}),
                          events)
    metrics = [metric + suffix for metric in METRICS for suffix in ("", "_lower", "_upper")]
    columns = [*CONTEXT, "validation_scheme", "model_type", "model_name", "feature_set",
               *DENOMINATORS, "median_operation_threshold", "bootstrap_replicates", *metrics]
    return frames[columns].rename(columns={name: name.replace("auprc", "ap") for name in metrics}).assign(
        confidence_level=.95,
    )


def _ml_comparisons(studies, events):
    rows = pd.concat([study["comparisons"]["paired"] for study in studies.values()], ignore_index=True)
    rows = _with_counts(rows, events)
    return rows.rename(columns={"delta": "estimate", "lower": "ci_lower", "upper": "ci_upper"}).assign(
        analysis="ml", record_type="paired_comparison", estimate_type="candidate_minus_reference",
        prevalence=rows.n_events / rows.n_operations,
    )


def _clinical_comparisons(analysis, metrics, pairs, coverage):
    coverage_keys = [*STUDY_KEYS, "comparator"]
    coverage = coverage.rename(columns={"n_source_operations": "n_eligible_operations"})
    model_keys = [*CLINICAL_KEYS, *DENOMINATORS, *CANDIDATE]
    metrics = metrics.rename(columns={"model_type": "candidate_model", "feature_set": "candidate_feature_set"}).merge(
        coverage[[*coverage_keys, "n_eligible_operations"]], on=coverage_keys, how="left", validate="many_to_one",
    )
    if metrics.n_eligible_operations.isna().any():
        raise ValueError("Clinical benchmark coverage is incomplete.")
    metrics = metrics.assign(analysis=analysis, record_type="clinical_benchmark",
                             comparison_type="matched_population", estimate_type="performance",
                             clinical_score=metrics.comparator)
    for metric in ("sensitivity", "specificity", "precision", "f1", "accuracy"):
        yield metrics.assign(estimate=metrics[metric], metric=metric, interval_status="not_estimated")
    for metric in ("ap", "auroc"):
        benchmarks = metrics.rename(columns={
            metric: "estimate", f"{metric}_ci_lower": "ci_lower", f"{metric}_ci_upper": "ci_upper",
            "n_bootstrap_requested": "bootstrap_replicates", f"{metric}_n_bootstrap_valid": "bootstrap_valid",
        })
        benchmarks = benchmarks.assign(metric=metric, confidence_level=.95,
                                       interval_status=np.where(benchmarks.ci_lower.notna(), "estimated", "not_estimated"))
        yield benchmarks

        comparisons = pairs.loc[pairs.metric.eq(metric)].rename(columns={
            "model_type": "candidate_model", "feature_set": "candidate_feature_set",
            "delta": "estimate", "n_bootstrap_requested": "bootstrap_replicates", "n_bootstrap_valid": "bootstrap_valid",
        }).merge(benchmarks[[*model_keys, "estimate", "n_eligible_operations"]].rename(
            columns={"estimate": "candidate_estimate"}), on=model_keys, how="left", validate="one_to_one")
        score = benchmarks.loc[benchmarks.candidate_model.eq("clinical_score"), [*CLINICAL_KEYS, "estimate"]]
        comparisons = comparisons.merge(score.rename(columns={"estimate": "reference_estimate"}),
                                        on=CLINICAL_KEYS, how="left", validate="many_to_one")
        if not np.allclose(comparisons.candidate_estimate - comparisons.reference_estimate,
                           comparisons.estimate, rtol=0, atol=1e-12):
            raise ValueError("Clinical paired differences disagree with the matched performance estimates.")
        yield comparisons.assign(
            analysis=analysis, record_type="paired_comparison", comparison_type="ml_vs_clinical_score",
            estimate_type="candidate_minus_reference", clinical_score=comparisons.comparator,
            reference_model="clinical_score", reference_feature_set=comparisons.comparator,
            confidence_level=.95, interval_status=np.where(comparisons.ci_lower.notna(), "estimated", "not_estimated"),
        )


def _subgroup_comparisons(results, events):
    rows = results.rename(columns={"model_type": "candidate_model", "feature_set": "candidate_feature_set"}).merge(
        events[[*STUDY_KEYS, "n_eligible_operations"]], on=STUDY_KEYS, how="left", validate="many_to_one",
    )
    if rows.n_eligible_operations.isna().any():
        raise ValueError("Subgroup outcomes disagree with the validated cohort counts.")
    rows = rows.assign(
        analysis="subgroup", designation="exploratory",
        interval_status=np.where(rows.ci_lower.notna(), "estimated", "not_estimated"),
    )
    absolute = rows.loc[rows.estimate_type.eq("performance")]
    pairs = rows.loc[rows.estimate_type.eq("combined_minus_preoperative")]
    if len(absolute) + len(pairs) != len(rows):
        raise ValueError("Unexpected type of subgroup estimate.")
    keys = [*CONTEXT, *SUBGROUP, "candidate_model", "metric"]
    estimates = absolute.pivot(index=keys, columns="candidate_feature_set", values="estimate")
    paired = pairs.join(estimates.rename(columns={"preop_only": "reference_estimate",
                                                   "preop_and_all_five": "candidate_estimate"}), on=keys, validate="one_to_one")
    if not np.allclose(paired.candidate_estimate - paired.reference_estimate, paired.estimate,
                       rtol=0, atol=1e-12, equal_nan=True):
        raise ValueError("Subgroup paired differences disagree with their performance estimates.")
    return [
        absolute.assign(record_type="subgroup_performance", comparison_type="subgroup_performance"),
        paired.assign(record_type="paired_comparison", comparison_type="subgroup_input",
                      reference_model=paired.candidate_model, reference_feature_set="preop_only",
                      estimate_type="candidate_minus_reference"),
    ]


def _physiologic_performance(physiologic, events):
    from experimental.monitor_numeric.reference import NUMERIC_ARMS

    rows = physiologic.metrics.loc[physiologic.metrics.feature_set.isin(NUMERIC_ARMS)]
    rows = rows.assign(model_name=rows.model_type.map(MODELS))
    return _performance({"physiologic": {"metrics": rows}}, events)


def _physiologic_comparisons(physiologic, events):
    keys = [*CONTEXT, "model_type"]
    estimates = physiologic.metrics.melt(
        id_vars=[*keys, "feature_set"], value_vars=["auprc", "auroc"],
        var_name="metric", value_name="point_estimate",
    )
    counts = physiologic.metrics[[*CONTEXT, "n", "n_patients", "prevalence"]].drop_duplicates()
    rows = _with_counts(physiologic.paired.merge(
        counts.rename(columns={"n": "n_operations"}), on=CONTEXT, how="left", validate="many_to_one",
    ), events)
    for arm in ("candidate", "reference"):
        rows = rows.merge(
            estimates.rename(columns={"feature_set": f"{arm}_feature_set", "point_estimate": f"{arm}_estimate"}),
            on=[*keys, "metric", f"{arm}_feature_set"], how="left", validate="many_to_one",
        )
    if not np.allclose(rows.candidate_estimate - rows.reference_estimate, rows.difference, rtol=0, atol=1e-12):
        raise ValueError("Monitor-numeric paired differences disagree with their performance estimates.")
    return rows.rename(columns={
        "contrast": "comparison_type", "difference": "estimate", "lower": "ci_lower", "upper": "ci_upper",
    }).assign(
        analysis="physiologic", designation="exploratory", record_type="paired_comparison",
        estimate_type="candidate_minus_reference", candidate_model=rows.model_type,
        reference_model=rows.model_type, confidence_level=.95, interval_status="estimated",
    )


def _release_performance(performance):
    performance = _label_columns(performance.drop(columns="model_name"), {
        **CONTEXT_LABELS, "model_type": MODELS, "feature_set": INPUTS,
        "validation_scheme": {"nested_cv": "Patient-grouped nested cross-validation"},
    }).rename(columns={"model_type": "model", "branch": "waveform_extraction_branch",
                       "feature_set": "input_configuration"})
    performance["ci_method"] = INTERVAL_METHOD
    performance["classification_threshold_policy"] = "Fold-specific Youden J"
    return performance


def _release_comparisons(parts):
    comparisons = pd.concat([part.reindex(columns=COMPARISON_COLUMNS) for part in parts], ignore_index=True)
    comparisons[[*SUBGROUP_COUNTS, "bootstrap_seed"]] = comparisons[[*SUBGROUP_COUNTS, "bootstrap_seed"]].astype("Int64")
    comparisons = _label_columns(comparisons, COMPARISON_LABELS).rename(columns={
        "branch": "waveform_extraction_branch", "reference_feature_set": "reference_input_configuration",
        "candidate_feature_set": "candidate_input_configuration",
    })
    comparisons["ci_method"] = INTERVAL_METHOD
    comparisons.loc[comparisons.ci_lower.isna(), "ci_method"] = None
    return comparisons


def write_supplementary_data(out, studies, attrition, clinical_tables=None, *, subgroups=None, physiologic=None):
    events = _event_counts(attrition)
    performance = _performance(studies, events)
    parts = [_ml_comparisons(studies, events)]
    for analysis, tables in (clinical_tables or {}).items():
        parts.extend(_clinical_comparisons(analysis, *tables))
    if subgroups is not None:
        parts.extend(_subgroup_comparisons(subgroups, events))
    if physiologic is not None:
        performance = pd.concat([performance, _physiologic_performance(physiologic, events)], ignore_index=True)
        parts.append(_physiologic_comparisons(physiologic, events))
    _release_performance(performance).to_csv(out / PERFORMANCE_FILE, index=False, encoding="utf-8-sig")
    _release_comparisons(parts).to_csv(out / COMPARISON_FILE, index=False, encoding="utf-8-sig")
    return [PERFORMANCE_FILE, COMPARISON_FILE]
