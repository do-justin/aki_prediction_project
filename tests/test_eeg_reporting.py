import json
import pickle
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

from model_creation.utils import EEG_FEATURE_SETS
from reporting import eeg_study
from reporting.display_dictionary import load_display_dictionary
from reporting.eeg_explanations import _case_explanation, _chosen_cases, heldout_figure
from reporting.feature_set_display import FeatureSetDisplay
from results_recreation.comparisons import EEG_INCREMENT_PAIRS, FAMILIES, _eeg_inventory
from results_recreation.metrics_summary import PredictionSet


def test_eeg_full_and_diagnostic_contrast_inventories():
    context = ("main_shared", "nested_cv", "any_aki", "non_windowed")
    full = {(family, feature) for family in FAMILIES for feature in EEG_FEATURE_SETS}
    inventory = _eeg_inventory(context, full, full)
    assert len({row["comparison_id"] for row in inventory}) == len(inventory)
    increment = [row for row in inventory if row["comparison_type"] == "eeg_increment"]
    assert {tuple(row[k] for k in ("reference_feature_set", "candidate_feature_set")) for row in increment} == set(EEG_INCREMENT_PAIRS)
    assert len(increment) == 6 and all(row["designation"] == "primary" for row in increment)
    ablations = [row for row in inventory if row["comparison_type"] == "ablation_parent"]
    assert len(ablations) == 24
    assert all(row["reference_feature_set"].split("_minus_")[0] in {"preop_and_four", "preop_and_five"} for row in ablations)
    diagnostic = {("ebm", "preop_only"), ("ebm", "preop_and_all_five")}
    smoke = _eeg_inventory(context, diagnostic, diagnostic)
    assert len(smoke) == 1 and smoke[0]["availability"] == "available"


def test_manuscript_uses_ordinary_ablations_for_both_four_to_five_comparisons():
    comparisons = pd.DataFrame([
        {"reference_feature_set": ref, "candidate_feature_set": candidate,
         "comparison_type": "eeg_increment", "designation": "primary", "delta": .02}
        for ref, candidate in EEG_INCREMENT_PAIRS
    ])
    studies = {"main_shared": {"comparisons": {"paired": comparisons}}}
    manuscript = eeg_study._ablation(studies, manuscript=True)
    assert len(manuscript) == 2
    assert manuscript.comparison_type.eq("ablation_parent").all()
    assert manuscript.designation.eq("exploratory").all()
    assert manuscript.ablation_parent.eq("W5").all()
    assert manuscript.source_comparison_type.eq("eeg_increment").all()
    assert manuscript.source_designation.eq("primary").all()
    assert manuscript.delta.eq(.02).all()
    assert len(eeg_study._ablation(studies)) == 1


def test_manuscript_destination_preserves_existing_packages(tmp_path):
    study = tmp_path / "study"
    processed = study / "data/processed"
    eeg_report = study / "results/catch22/eeg_report"
    for path in (eeg_report, eeg_report / "subdirectory", processed, study):
        with pytest.raises(ValueError, match="must be separate"):
            eeg_study._manuscript_destination(path, study, processed)

    original = tmp_path / "original_manuscript"
    original.mkdir()
    manifest = original / "display_manifest.json"
    manifest.write_text(json.dumps({"display_layout": "manuscript-revision"}))
    with pytest.raises(ValueError, match="Expected an empty output directory"):
        eeg_study._manuscript_destination(original, study, processed)

    manuscript = tmp_path / "five_waveform_manuscript"
    assert eeg_study._manuscript_destination(manuscript, study, processed) == manuscript
    manuscript.mkdir()
    (manuscript / manifest.name).write_text(json.dumps({"display_layout": eeg_study.MANUSCRIPT_LAYOUT}))
    assert eeg_study._manuscript_destination(manuscript, study, processed) == manuscript
    with pytest.raises(ValueError, match="Expected an empty output directory"):
        eeg_study._manuscript_destination(manuscript, study, processed, layout=eeg_study.CLINICAL_SCORE_LAYOUT)


def test_clinical_scores_bind_table_and_roc_to_verified_eeg_rows(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt
    from data_preparation.artifact_metadata import file_sha256
    from data_preparation.cohort_scopes import selected_case_hash
    from reporting import eeg_manuscript_tables as tables
    from reporting.eeg_clinical_scores import load_clinical_scores
    from reporting.eeg_manuscript_figures import MANUSCRIPT_INPUTS, discrimination
    from reporting.manuscript_workspace.revision_data import FAMILIES, OUTCOMES
    from reporting.manuscript_workspace.revise_publication import document
    from results_recreation.clinical_comparator_evaluation import OUTCOME_COMPARATORS, _point_rank_metrics
    from results_recreation.metrics_summary import _evaluation_hash

    reference = pd.DataFrame({
        "caseid": [1, 2, 3, 4], "subjectid": [10, 20, 30, 40],
        "y_true": [0, 1, 0, 1], "repeat_id": 0, "outer_fold_id": [0, 1, 1, 0],
    })
    eeg_manifest = tmp_path / "run_manifest.json"
    eeg_manifest.write_text("{}")
    clinical, score_rows = [], []
    for comparator, scores, risks, flags, n in (
        ("asa", [1, 2, 3, 4], [1, 2, 3, 4], [0, 0, 1, 1], 4),
        ("sas", [8, 7, 5, 1], [2, 3, 5, 9], [0, 1, 1, 1], 4),
        ("spark", [20, 40, 60, np.nan], [20, 40, 60, np.nan], [0, 1, 1, np.nan], 3),
    ):
        score_rows.append(reference[["caseid", "subjectid"]].assign(
            comparator=comparator, score=scores, risk_score=risks, positive=flags,
            status=["available" if i < n else "missing" for i in range(4)], in_main_shared=True,
        ))
        matched = reference.head(n)
        for outcome in [name for name, registered in OUTCOME_COMPARATORS.items() if comparator in registered]:
            clinical.append({
                "cohort_scope": "main_shared", "outcome": outcome, "comparator": comparator,
                "model_type": "clinical_score", "feature_set": comparator, "branch": "non_windowed",
                "n_operations": n, "n_events": int(matched.y_true.sum()), "prevalence": matched.y_true.mean(),
                "matched_case_hash": selected_case_hash(matched), "evaluation_case_hash": _evaluation_hash(matched),
                **_point_rank_metrics(matched.y_true.to_numpy(), np.array(risks[:n])),
                "ap_ci_lower": .1, "ap_ci_upper": 1., "auroc_ci_lower": .1, "auroc_ci_upper": 1.,
            })
    pd.concat(score_rows).to_csv(tmp_path / "scores.csv", index=False)
    pd.DataFrame(clinical).to_csv(tmp_path / "metrics.csv", index=False)
    supplement = tmp_path / "clinical_comparator_supplement.docx"
    document("Clinical score supplement").save(supplement)
    case_hash = selected_case_hash(reference)
    (tmp_path / "evaluation_manifest.json").write_text(json.dumps({
        "scopes": {"main_shared": {"status": "evaluated", "source": {
            "selected_case_hash": case_hash, "run_manifest_sha256": file_sha256(eeg_manifest),
        }}},
        "scores_sha256": file_sha256(tmp_path / "scores.csv"),
        "artifacts": {name: file_sha256(tmp_path / name) for name in ("metrics.csv", supplement.name)},
    }))
    models = {
        "manifest_path": eeg_manifest,
        "manifest": {"branch_rosters": {"non_windowed": {"selected_case_hash": case_hash}}},
        "predictions": {("ebm", outcome, "non_windowed", "preop_only"): SimpleNamespace(df=reference)
                        for outcome in OUTCOMES},
        "metrics": pd.DataFrame([
            {"outcome": outcome, "model_type": family, "branch": branch, "feature_set": features,
             **{name: value for metric in ("auprc", "auroc", "brier")
                for name, value in ((metric, .6), (metric + "_lower", .4), (metric + "_upper", .7))}}
            for outcome in OUTCOMES for family in FAMILIES for branch in ("non_windowed", "windowed")
            for features in MANUSCRIPT_INPUTS
        ]),
    }
    sealed = load_clinical_scores(tmp_path, models)
    assert sealed.metrics.n_source_operations.eq(4).all()
    monkeypatch.setattr(tables, "Study", lambda *_: None)
    monkeypatch.setattr(tables, "verify_baselines", lambda *_: {"predictions_equal": True, "fitting_metadata_equal": True})
    baseline, _ = tables.performance_table(models, artifact_root=tmp_path, manuscript=True)
    table_2, table_sources = tables.performance_table(
        models, artifact_root=tmp_path, manuscript=True, clinical_scores=sealed.metrics,
    )
    clinical_rows = table_2.Model.eq("Clinical score")
    assert set(table_sources.branch) == {"non_windowed", "windowed"}
    pd.testing.assert_frame_equal(table_2.loc[~clinical_rows].reset_index(drop=True), baseline)
    for _, outcome in table_2.groupby("Outcome", sort=False):
        assert outcome.iloc[0].Model == "Clinical score"
        assert outcome.loc[outcome.Model.eq("Clinical score"), "Brier score"].eq("—").all()
    word = document("Table 2")
    assert tables.add_table_display(word, "Table 2", (table_2,), manuscript=True) == 2
    assert [p.text for p in word.paragraphs[:2]] == [
        "AKI  |  2/4 operations (50.0%)", "ICU admission  |  2/4 operations (50.0%)",
    ]
    after_rows = [row for table in word.tables for row in table.rows[1:]]
    score_labels = set(table_2.loc[clinical_rows, "Input configuration"])
    assert score_labels == {"ASA-PS (4/4)", "Surgical Apgar Score (4/4)", "Adapted SPARK (3/4)"}
    clinical_word_rows = [row for row in after_rows if row.cells[0].text.endswith(("*", "†", "‡"))]
    assert len(clinical_word_rows) == 5
    for row in clinical_word_rows:
        assert not row.cells[1].text and not row.cells[2].text
        assert "<w:shd " not in row._tr.xml and "<w:gridSpan " not in row._tr.xml
        assert not any(run.bold for cell in row.cells for paragraph in cell.paragraphs for run in paragraph.runs)
    for table in word.tables:
        assert [cell.text for cell in table.rows[0].cells[:3]] == ["Model or score", "Inputs", "Windowing"]
        assert "<w:tblHeader" in table.rows[0]._tr.xml
        first = next(i for i, row in enumerate(table.rows) if row.cells[0].text == "Logistic regression")
        assert table.rows[first].cells[0]._tc is table.rows[first + 4].cells[0]._tc
    assert [tuple(cell.text for cell in row.cells[3:]) for row in after_rows] == [
        tuple(value.replace("\n", " ") for value in values)
        for values in table_2[["AP", "AUROC", "Brier score"]].itertuples(index=False, name=None)
    ]
    curves = models["metrics"].assign(x=.1, y=.9, score=.6, prevalence=.5, operations=4, patients=4)
    fig, plotted = discrimination({"roc": curves}, "non_windowed", "roc", manuscript=True, asa_curve=sealed.asa_curves["roc"])
    pd.testing.assert_frame_equal(plotted.loc[plotted.model_type.eq("clinical_score"), sealed.asa_curves["roc"].columns]
                                  .reset_index(drop=True), sealed.asa_curves["roc"])
    assert sum("ASA-PS AUROC" in text.get_text() for ax in fig.axes for text in ax.texts) == 2
    assert [text.get_text() for text in fig.legends[0].texts] == [
        "Preoperative", "Whole-operation waveforms", "Combined", "ASA-PS", "Chance",
    ]
    assert "Logistic regression" in fig.axes[0].get_title(loc="left")
    assert "Explainable boosting machine" in fig.axes[2].get_title(loc="left")
    fig.canvas.draw()
    assert fig.bbox.contains(*fig.legends[0].get_window_extent().p0)
    assert fig.bbox.contains(*fig.legends[0].get_window_extent().p1)
    plt.close(fig)
    selected_pr, plotted = discrimination({"pr": curves}, "non_windowed", "pr", manuscript=True)
    assert not plotted.model_type.eq("clinical_score").any()
    plt.close(selected_pr)
    (tmp_path / "scores.csv").write_text("changed score file")
    with pytest.raises(ValueError, match="Clinical score artifact disagrees"):
        load_clinical_scores(tmp_path, models)


def test_eeg_plot_sources_keep_population_and_calibration_for_constant_risk():
    frame = pd.DataFrame({"caseid": [1, 2, 3], "subjectid": [10, 10, 20], "y_true": [0, 1, 1],
                          "y_prob_calibrated": [.92, .92, .92]})
    ps = PredictionSet(Path("prediction.csv"), frame, .5, "icu_admission", "windowed", "eeg_only",
                       "EBM", "catch22", "icu_waveform_sensitivity", "nested_cv", "definitive")
    key = ("ebm", "icu_admission", "windowed", "eeg_only")
    metrics = pd.DataFrame([{"model_type": key[0], "outcome": key[1], "branch": key[2], "feature_set": key[3],
                             "prediction_content_hash": "known-source", "auroc": .5, "auprc": 2/3,
                             "brier": (.92 ** 2 + 2 * .08 ** 2) / 3}])
    data = eeg_study._curve_tables({"predictions": {key: ps}, "metrics": metrics})
    cal = data["calibration"].iloc[0]
    assert len(data["calibration"]) == 1
    assert (cal.bin_n, cal.x, cal.y, cal.patients) == (3, .92, 2 / 3, 2)
    assert cal.prediction_content_hash == "known-source"
    assert data["pr"].prevalence.eq(2 / 3).all()
    assert data["risk_support"].bin_n.sum() == 3


def test_eeg_case_percentiles_keep_ties_and_replay_probability_clipping(tmp_path):
    frame = pd.DataFrame({"caseid": [6, 2, 1], "y_prob_calibrated": [.1, .1, .1]})
    assert list(_chosen_cases(frame)) == [(.1, .1, 1), (.9, .1, 1)]
    calibration = {"intercept": -.3, "slope": 1.2, "eps": .01}
    (tmp_path / "calibration.json").write_text(json.dumps(calibration))
    risk = expit(-.3 + 1.2 * logit(.99))
    clf = SimpleNamespace(intercept_=np.array([10.0]), term_names_=["BIS_EEG1_WAV_DN_Mean"], term_features_=[(0,)],
                          eval_terms=lambda frame: np.array([[10.0]]),
                          predict_proba=lambda frame: np.array([[1-expit(20.0), expit(20.0)]]))
    pre = SimpleNamespace(numeric_columns_=clf.term_names_, categorical_columns_=[], transform=lambda frame: frame)
    test = pd.DataFrame({"caseid": [1], "y_prob_raw": [expit(20)], "y_prob_calibrated": [risk], "y_true": [1]})
    bundle = (pre, clf, None, test, {"model_bundle": str(tmp_path)})
    lookup = pd.DataFrame({clf.term_names_[0]: [2.5]}, index=pd.Index([1], name="caseid"))
    common, terms, plotted = _case_explanation(bundle, 1, lookup)
    assert terms.group.tolist() == ["EEG"]
    assert common["calibrated_probability"] == pytest.approx(risk)
    assert plotted["Probability clipping correction"] < 0
    assert expit(common["calibrated_intercept"] + sum(plotted.values())) == pytest.approx(risk)


def test_eeg_heldout_figure_uses_both_risk_percentiles():
    import matplotlib.pyplot as plt

    contributions = pd.DataFrame({
        "outcome": ["any_aki", "any_aki"],
        "quantile": [.1, .9],
        "group": ["EEG", "EEG"],
        "start": [0.0, 0.0],
        "contribution": [-.2, .4],
        "calibrated_probability": [.05, .4],
    })
    figure, source = heldout_figure({"case_contributions": contributions})
    try:
        pd.testing.assert_frame_equal(source, contributions)
        assert [axis.patches[0].get_width() for axis in figure.axes] == [-.2, .4]
        assert "10% risk percentile" in figure.axes[0].get_title()
        assert "90% risk percentile" in figure.axes[1].get_title()
    finally:
        plt.close(figure)


def test_eeg_labels_have_units_only_for_dimensional_statistics(monkeypatch):
    labels = load_display_dictionary()
    assert "µV" in labels.feature_label("BIS_EEG1_WAV_DN_Mean_std", include_unit=True)
    assert "µV" not in labels.feature_label("BIS_EEG1_WAV_CO_f1ecac", include_unit=True)
    monkeypatch.delenv("AKI_STUDY_PROFILE", raising=False)
    assert "eeg" not in FeatureSetDisplay.from_defaults().config.component_keys
    monkeypatch.setenv("AKI_STUDY_PROFILE", "eeg")
    configs = FeatureSetDisplay.from_defaults().config
    assert "eeg" in configs.feature_set_map["all_five_waveforms"]
    assert "eeg" not in configs.feature_set_map["all_waveforms"]


def test_eeg_report_rejects_paths_outside_study(tmp_path):
    root = tmp_path / "experiment"
    root.mkdir()
    outside = tmp_path / "prior-manuscript.csv"
    outside.write_text("protected values")
    path = root / "predictions.csv"
    path.symlink_to(outside)
    with pytest.raises(ValueError, match="outside its study"):
        eeg_study._within(path, root)


def test_eeg_parallel_fold_exports_match_serial(tmp_path):
    from sklearn.linear_model import LogisticRegression

    from data_preparation.artifact_metadata import file_sha256
    from model_creation.preprocessing import FoldPreprocessor
    from model_creation.validation import CHECKPOINT_BUNDLE_PROTOCOL_VERSION

    raw = pd.DataFrame({"caseid": [1, 2, 3, 4], "age": [40, 60, 50, 70]})
    matrix = tmp_path / "modeling.csv"
    raw.to_csv(matrix, index=False)
    digest = file_sha256(matrix)
    preprocessor = FoldPreprocessor()
    training = preprocessor.fit_transform(raw.loc[:1, ["age"]])
    model = LogisticRegression().fit(training, [0, 1])
    config = tmp_path / "results" / "models" / "preop_only"
    for index in range(5):
        fold = config / "artifacts" / "folds" / "repeat_00" / f"outer_{index:02d}"
        fold.mkdir(parents=True)
        pd.DataFrame({"caseid": [3, 4], "y_true": [0, 1]}).to_csv(fold / "test_predictions.csv", index=False)
        pd.DataFrame({"caseid": [1, 2]}).to_csv(fold / "train_oof.csv", index=False)
        for name in ("calibration.json", "threshold.json", "best_params.json"):
            (fold / name).write_text("{}")
        (fold / "preprocessor.pkl").write_bytes(pickle.dumps(preprocessor))
        (fold / "model.pkl").write_bytes(pickle.dumps(model))
        hashes = {p.name: file_sha256(p) for p in fold.iterdir()}
        (fold / "metadata.json").write_text(json.dumps({
            "status": "completed", "model_type": "logistic_regression", "model_path": "model.pkl",
            "checkpoint_bundle_protocol_version": CHECKPOINT_BUNDLE_PROTOCOL_VERSION,
            "validation_fingerprint": {"dataset_hash": digest,
                                       "checkpoint_bundle_protocol_version": CHECKPOINT_BUNDLE_PROTOCOL_VERSION},
            "model_sha256": hashes["model.pkl"], "preprocessor_sha256": hashes["preprocessor.pkl"],
            "artifact_sha256": hashes,
        }))
    key = ("logistic_regression", "any_aki", "non_windowed", "preop_only")
    study = {
        "root": tmp_path / "results",
        "matrix_paths": {"non_windowed": matrix},
        "manifest": {"branch_rosters": {"non_windowed": {"dataset_sha256": digest}}},
        "predictions": {key: SimpleNamespace(path=config / "predictions" / "test.csv")},
    }
    published = tmp_path / "published"
    serial = published / "companion" / "main_shared" / "fold_explanations"
    parallel = tmp_path / "parallel"
    eeg_study._export_fold_sources(study, serial, workers=1)
    eeg_study._export_fold_sources(study, parallel, workers=2)

    serial_files = {p.relative_to(serial): p.read_bytes() for p in serial.rglob("*") if p.is_file()}
    parallel_files = {p.relative_to(parallel): p.read_bytes() for p in parallel.rglob("*") if p.is_file()}
    assert serial_files == parallel_files
    assert len([p for p in parallel_files if p.name == "coefficients.csv"]) == 5
    output_metadata = parallel.joinpath(*key, "repeat_00", "outer_00", "explanation_metadata.json")
    assert json.loads(output_metadata.read_text())["caseids"] == [3, 4]

    fingerprint = {"exporter": "verified"}
    assert eeg_study._published_fold_cache(published, fingerprint) == {}
    (published / "display_manifest.json").write_text(json.dumps({
        "fold_export_fingerprint": fingerprint,
        "files_sha256": {str((serial / p).relative_to(published)): file_sha256(serial / p) for p in serial_files},
    }))
    assert eeg_study._published_fold_cache(published, {"exporter": "new version"}) == {}
    cache = eeg_study._published_fold_cache(published, fingerprint)["main_shared"]
    bad_csv = next(p for p in serial_files if p.name == "coefficients.csv")
    (serial / bad_csv).write_text("invalid cache")
    rebuilt = tmp_path / "rebuilt"
    assert eeg_study._export_fold_sources(study, rebuilt, workers=2, cache=cache) == 4
    assert serial_files == {p.relative_to(rebuilt): p.read_bytes() for p in rebuilt.rglob("*") if p.is_file()}

    (config / "artifacts/folds/repeat_00/outer_00/model.pkl").write_bytes(b"broken fold")
    with pytest.raises(ValueError, match="checkpoint failed verification"):
        eeg_study._export_fold_sources(study, tmp_path / "invalid", workers=1, cache=cache)


def test_eeg_fold_workers_respect_report_budget_and_available_resources(monkeypatch):
    resources = {"available_cpus": 64, "memory_available_bytes": 128 * 1024 ** 3}
    monkeypatch.setattr(eeg_study, "resource_snapshot", lambda: resources)
    monkeypatch.delenv("AKI_REPORT_CPU_BUDGET", raising=False)
    assert eeg_study._fold_worker_count(None) == 64
    assert eeg_study._fold_worker_count(8) == 8
    assert eeg_study._fold_worker_count(128) == 64
    with pytest.raises(ValueError, match="must be positive"):
        eeg_study._fold_worker_count(0)
    monkeypatch.setenv("AKI_REPORT_CPU_BUDGET", "12")
    assert eeg_study._fold_worker_count(None) == 12
    assert eeg_study._fold_worker_count(32) == 12
    resources["memory_available_bytes"] = 3 * 1024 ** 3
    assert eeg_study._fold_worker_count(32) == 3


def test_eeg_descriptor_table_uses_frozen_extractor_definitions():
    import pycatch22
    from reporting.eeg_manuscript_tables import descriptor_table

    legacy = descriptor_table("0.4.5")
    assert legacy.attrs["pycatch22_version"] == "0.4.5"
    assert "DN_Mean" in legacy["Catch24 descriptor"].tolist()

    installed = version("pycatch22")
    with pytest.raises(ValueError, match=r"require the frozen pycatch22 9\.9\.9"):
        descriptor_table("9.9.9")
    if installed == "0.4.5":
        return

    current = descriptor_table(installed)
    definition = pycatch22.feature_table(catch24=True)
    assert current["Catch24 descriptor"].tolist() == [row["name"] for row in definition]
    assert current["hctsa reference call"].tolist() == [row["hctsa_call"] for row in definition]
    assert "SP_Summaries_fft_wq_50" in current["Catch24 descriptor"].tolist()
    assert current.attrs["pycatch22_version"] == installed


@pytest.mark.parametrize("group, operations", [("Female", 2), ("Male", 0)])
def test_subgroup_report_keeps_counts_when_discrimination_is_undefined(monkeypatch, group, operations):
    from reporting import eeg_subgroup_performance as subgroup

    monkeypatch.setattr(subgroup, "BOOTSTRAP_REPLICATES", 4)
    cases = pd.DataFrame({"subjectid": [1, 2], "y_true": [0, 0], "sex": ["Female", "Female"]})
    risks = {(family, feature): np.array([.2, .4]) for family in subgroup.FAMILIES for feature in subgroup.FEATURES}
    rows = pd.DataFrame(subgroup._group("main_shared", "any_aki", cases, risks, "sex", group))

    assert rows.n_operations.eq(operations).all() and rows.n_events.eq(0).all()
    discrimination = rows.loc[rows.metric.isin(["ap", "auroc"])]
    assert discrimination[["estimate", "ci_lower", "ci_upper"]].isna().all().all()
    brier = rows.loc[rows.metric.eq("brier"), "estimate"].to_numpy()
    if operations:
        np.testing.assert_allclose(brier, .1)
    else:
        assert np.isnan(brier).all()


def test_standalone_subgroup_uses_verified_reused_prediction_path(tmp_path, monkeypatch):
    from data_preparation.artifact_metadata import file_sha256
    from reporting import eeg_subgroup_performance as subgroup

    monkeypatch.setattr(subgroup, "FAMILIES", ("ebm",))
    monkeypatch.setattr(subgroup, "FEATURES", ("preop_only",))
    reuse = tmp_path / "reused-fit"
    manifest = tmp_path / "run_manifest.json"
    manifest.write_text(json.dumps({"configurations": [{
        "model_type": "ebm", "outcome": "any_aki", "branch": "non_windowed",
        "feature_set": "preop_only", "artifact_path": str(reuse),
    }]}))
    path = reuse / "predictions/test.csv"
    source = {"run_manifest": str(manifest), "run_manifest_sha256": file_sha256(manifest),
              "predictions": {str(path): "sealed-hash"}}
    monkeypatch.setattr(subgroup, "_load_predictions", lambda path, strict: path)
    monkeypatch.setattr(subgroup, "_prediction_content_hash", lambda path: "sealed-hash")
    assert subgroup._outcome_predictions(source, "any_aki")[("ebm", "preop_only")] == path
    source["predictions"][str(path)] = "changed"
    with pytest.raises(ValueError, match="Predictions changed"):
        subgroup._outcome_predictions(source, "any_aki")


def test_eeg_assembles_numbered_word_and_pdf_proofs(tmp_path, monkeypatch):
    import shutil
    import subprocess

    import matplotlib.pyplot as plt
    from reporting.manuscript_workspace.revise_publication import add_frame

    try:
        writer = eeg_study._pdf_renderer()
    except RuntimeError:
        pytest.skip("LibreOffice Writer is needed to render the Word proofs")
    if not shutil.which("pdftotext"):
        pytest.skip("Poppler is needed to read the proofs")

    def add_table(doc, label, frames):
        add_frame(doc, frames[0], (3, 2))
        return 1

    monkeypatch.setattr(eeg_study, "add_table_display", add_table)
    fig, ax = plt.subplots(figsize=(7.8, 1.5))
    ax.plot([0, 1], [0, 1])
    eeg_study._save_figure(fig, tmp_path, "Figure 1", pd.DataFrame({"x": [0, 1], "y": [0, 1]}))
    for label in (*eeg_study.MAIN[3:], *eeg_study.SUPPLEMENT[2:]):
        stem = label.replace(" ", "_")
        for suffix in (".pdf", ".png"):
            shutil.copyfile(tmp_path / f"Figure_1{suffix}", tmp_path / f"{stem}{suffix}")
    table = pd.DataFrame({"Characteristic": ["Age, years"], "Overall": ["61 (53, 69)"]})
    books = eeg_study._books(tmp_path, {label: (table,) for label in ("Table 1", "Table 2", "Table S1", "Table S2")},
                            pdf_renderer=writer)
    assert len(books["Main_Figures_and_Tables"]["placed_dpi"]) == 5
    assert len(books["Supplementary_Figures_and_Tables"]["placed_dpi"]) == 8
    proof = subprocess.check_output(["pdftotext", str(tmp_path / "Main_Figures_and_Tables.pdf"), "-"], text=True)
    assert "61 (53, 69)" in proof
    assert "Pooled held-out predictions" in proof
