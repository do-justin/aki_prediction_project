from itertools import product

import pandas as pd
import pytest

from experimental.monitor_numeric.reference import FAMILIES, NUMERIC_ARMS
from experimental.monitor_numeric.report import ARMS, CONTRASTS
from reporting.eeg_manuscript_data import (
    COMPARISON_FILE, PERFORMANCE_FILE, _physiologic_comparisons, write_supplementary_data,
)
from reporting.eeg_physiologic import PhysiologicResults, _exact_rows
from reporting.eeg_study import SUPPLEMENT, _supplement_labels
from results_recreation.comparisons import METRICS


def test_physiologic_rows_extend_the_two_existing_supplements(tmp_path):
    scope, outcome = "icu_waveform_sensitivity", "icu_admission"
    points = dict(zip(ARMS, (.30, .35, .40, .43), strict=True))
    metrics = pd.DataFrame([
        {"cohort_scope": scope, "outcome": outcome, "model_type": family, "feature_set": arm,
         "branch": "non_windowed", "validation_scheme": "nested_cv", "model_name": family,
         "n": 10, "n_patients": 9, "prevalence": .3, "threshold": .2, "bootstrap_replicates": 5000,
         **{metric + suffix: point for metric in METRICS for suffix, point in
            (("", points[arm]), ("_lower", points[arm] - .01), ("_upper", points[arm] + .01))}}
        for family, arm in product(FAMILIES, ARMS)
    ])
    pairs = pd.DataFrame([
        {"cohort_scope": scope, "outcome": outcome, "model_type": family, "contrast": contrast,
         "branch": "non_windowed", "metric": metric, "candidate_feature_set": candidate,
         "reference_feature_set": baseline, "difference": points[candidate] - points[baseline],
         "lower": points[candidate] - points[baseline] - .02, "upper": points[candidate] - points[baseline] + .02,
         "bootstrap_replicates": 5000, "bootstrap_seed": 0, "bootstrap_valid": 5000}
        for family, (contrast, (candidate, baseline)), metric in
        product(FAMILIES, CONTRASTS.items(), ("auprc", "auroc"))
    ])
    physiologic = PhysiologicResults(metrics, pairs, {})
    events = pd.DataFrame([{"cohort_scope": scope, "outcome": outcome, "n_events": 3, "n_eligible_operations": 10}])
    prior_comparisons = _physiologic_comparisons(physiologic, events).iloc[:1].rename(
        columns={"estimate": "delta", "ci_lower": "lower", "ci_upper": "upper"},
    ).drop(columns=["n_events", "n_eligible_operations"])
    baseline = {
        "metrics": metrics.loc[~metrics.feature_set.isin(NUMERIC_ARMS)],
        "comparisons": {"paired": prior_comparisons},
    }
    attrition = {"scopes": {scope: {"outcomes": {outcome: {"positive_operations": 3, "eligible_operations": 10}}}}}
    assert write_supplementary_data(tmp_path, {scope: baseline}, attrition, physiologic=physiologic) == [
        PERFORMANCE_FILE, COMPARISON_FILE,
    ]
    performance, comparisons = (pd.read_csv(tmp_path / name) for name in (PERFORMANCE_FILE, COMPARISON_FILE))
    assert (len(performance), len(comparisons)) == (12, 25)
    assert len(physiologic.primary_ap) == 3
    released = comparisons.loc[comparisons.analysis.eq("Monitor-numeric sensitivity analysis")]
    assert len(released) == 24
    assert released.n_operations.eq(10).all() and released.n_events.eq(3).all()
    assert released.bootstrap_valid.eq(5000).all()
    assert released.estimate.to_numpy() == pytest.approx(
        (released.candidate_estimate - released.reference_estimate).to_numpy(), abs=1e-12, rel=0,
    )
    assert not performance.duplicated(["cohort_scope", "outcome", "model", "input_configuration"]).any()


def test_physiologic_report_rejects_wrong_scope_and_preserves_display_order():
    rows = pd.DataFrame([{"outcome": "icu_admission", "cohort_scope": "main_shared", "diagnostic": False}])
    with pytest.raises(ValueError, match="another scope"):
        _exact_rows(rows, ("outcome",), {("icu_admission",)}, "icu_waveform_sensitivity")
    assert _supplement_labels({}) == SUPPLEMENT
    assert _supplement_labels({"Table S11": ()}) == (*SUPPLEMENT, "Table S11")
