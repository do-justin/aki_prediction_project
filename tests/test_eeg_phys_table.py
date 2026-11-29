import pandas as pd
import pytest

from reporting.eeg_manuscript_tables import add_table_display, physiologic_delta_ap_table
from reporting.manuscript_workspace.revise_publication import document


def _primary_contrasts():
    return pd.DataFrame(
        [
            (scope, outcome, family, delta, delta - 0.02, delta + 0.02)
            for scope, outcome, offset in (
                ("icu_waveform_sensitivity", "icu_admission", 0.03),
                ("main_shared", "icu_admission", 0.02),
                ("main_shared", "any_aki", 0.00),
            )
            for family, delta in (
                ("ebm", offset + 0.01),
                ("xgboost", offset),
                ("logistic_regression", offset - 0.04),
            )
        ],
        columns=["cohort_scope", "outcome", "model_type", "difference", "lower", "upper"],
    )


def test_physiologic_delta_ap_display_groups_the_nine_contrasts():
    frame = physiologic_delta_ap_table(_primary_contrasts())
    assert list(frame) == ["Outcome and cohort", "LR", "XGBoost", "EBM"]
    assert frame["Outcome and cohort"].tolist() == [
        "AKI, shared cohort", "ICU admission, shared cohort", "ICU admission, broader cohort",
    ]
    assert frame.loc[0, "LR"] == "−0.040\n(−0.060 to −0.020)"
    assert frame.loc[2, "EBM"] == "+0.040\n(+0.020 to +0.060)"

    doc = document("Table S11")
    assert add_table_display(doc, "Table S11", (frame,), manuscript=True) == 1
    assert len(doc.tables) == 1 and len(doc.tables[0].rows) == 4
    assert doc.tables[0].cell(1, 1).text == frame.loc[0, "LR"]
    assert any("same operations and outer folds" in paragraph.text for paragraph in doc.paragraphs)


def test_physiologic_delta_ap_display_rejects_a_missing_or_invalid_contrast():
    primary = _primary_contrasts()
    with pytest.raises(ValueError, match="one primary physiologic AP contrast"):
        physiologic_delta_ap_table(primary.iloc[1:])
    primary.loc[0, "upper"] = primary.loc[0, "lower"] - 0.01
    with pytest.raises(ValueError, match="Invalid physiologic AP"):
        physiologic_delta_ap_table(primary)
