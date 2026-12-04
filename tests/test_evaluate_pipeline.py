"""Tests for the Stage 3 decision overlay and control arm in evaluate_pipeline.py.

Pure-logic tests against small synthetic DataFrames / arrays. The rest of
evaluate_pipeline.py needs a trained Stage 1 artifact and real feature
matrix, so isn't covered here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.model.evaluate_pipeline import (
    _apply_stage3_decisions,
    _both_agree_report,
    _conditional_predictions,
    _conditional_triggering_report,
    _control_arm_report,
    _pipeline_report,
)


def test_no_stage3_file_returns_unchanged_prediction(tmp_path):
    """Without a batch Stage 3 result, the C9-corrected prediction must pass through untouched."""
    hadm_test = np.array([1, 2, 3, 4])
    pipeline_pred_full = np.array([1, 0, 1, 1])
    flagged = np.array([True, False, True, True])

    pred, info = _apply_stage3_decisions(tmp_path, hadm_test, pipeline_pred_full, flagged)

    assert np.array_equal(pred, pipeline_pred_full)
    assert info["available"] is False


def test_stage3_decision_overrides_stage2_confirmed(tmp_path):
    """Where Stage 3 has a decision, it must win over the prior C9-corrected prediction."""
    (tmp_path / "stage3_batch_results.csv").write_text(
        "hadm_id,decision_model\n1,override\n2,uphold\n"
    )
    hadm_test = np.array([1, 2, 3])
    # Prior prediction (stage2_confirmed / C9): all positive.
    pipeline_pred_full = np.array([1, 1, 1])
    flagged = np.array([True, True, True])

    pred, info = _apply_stage3_decisions(tmp_path, hadm_test, pipeline_pred_full, flagged)

    assert pred[0] == 0  # Stage 3 overrode admission 1's alert
    assert pred[1] == 1  # Stage 3 upheld admission 2's alert
    assert pred[2] == 1  # no Stage 3 result for admission 3 -- prior prediction kept
    assert info["available"] is True
    assert info["n_test_with_stage3_decision"] == 2


def test_admissions_without_stage3_result_keep_prior_prediction(tmp_path):
    """Admissions not covered by Stage 3 (no note, or annotation_failed) must be untouched."""
    pd.DataFrame({"hadm_id": [1], "decision_model": ["override"]}).to_csv(
        tmp_path / "stage3_batch_results.csv", index=False
    )
    hadm_test = np.array([1, 2])
    pipeline_pred_full = np.array([1, 1])  # admission 2's prior C9 fallback
    flagged = np.array([True, True])

    pred, _info = _apply_stage3_decisions(tmp_path, hadm_test, pipeline_pred_full, flagged)

    assert pred[1] == 1  # unchanged -- Stage 3 never audited this admission


def test_annotation_failed_rows_do_not_override(tmp_path):
    """A row with decision_model=None (annotation_failed) must not count as a Stage 3 decision."""
    pd.DataFrame({"hadm_id": [1], "decision_model": [None]}).to_csv(
        tmp_path / "stage3_batch_results.csv", index=False
    )
    hadm_test = np.array([1])
    pipeline_pred_full = np.array([1])
    flagged = np.array([True])

    pred, info = _apply_stage3_decisions(tmp_path, hadm_test, pipeline_pred_full, flagged)

    assert pred[0] == 1  # unchanged -- no usable Stage 3 decision
    assert info["n_test_with_stage3_decision"] == 0


def test_insufficient_evidence_rows_do_not_override(tmp_path):
    """decision_model='insufficient_evidence' must fall back like no coverage --

    not miscounted as an uphold (which (decision_arr == 'uphold') would
    otherwise silently do)."""
    pd.DataFrame({"hadm_id": [1], "decision_model": ["insufficient_evidence"]}).to_csv(
        tmp_path / "stage3_batch_results.csv", index=False
    )
    hadm_test = np.array([1])
    pipeline_pred_full = np.array([1])
    flagged = np.array([True])

    pred, info = _apply_stage3_decisions(tmp_path, hadm_test, pipeline_pred_full, flagged)

    assert pred[0] == 1  # unchanged -- insufficient_evidence is not usable coverage
    assert info["n_test_with_stage3_decision"] == 0
    assert info["n_insufficient_evidence"] == 1


def test_never_flagged_admissions_stay_negative(tmp_path):
    """Admissions Stage 1 never flagged must be 0 regardless of any Stage 3 row."""
    pd.DataFrame({"hadm_id": [1], "decision_model": ["uphold"]}).to_csv(
        tmp_path / "stage3_batch_results.csv", index=False
    )
    hadm_test = np.array([1])
    pipeline_pred_full = np.array([1])
    flagged = np.array([False])  # Stage 1 never flagged this admission

    pred, _info = _apply_stage3_decisions(tmp_path, hadm_test, pipeline_pred_full, flagged)

    assert pred[0] == 0


def test_coverage_fraction_computed_correctly(tmp_path):
    """coverage_of_flagged must be n_with_stage3 / n_flagged."""
    pd.DataFrame({"hadm_id": [1, 2], "decision_model": ["uphold", "override"]}).to_csv(
        tmp_path / "stage3_batch_results.csv", index=False
    )
    hadm_test = np.array([1, 2, 3, 4])
    pipeline_pred_full = np.array([1, 1, 1, 0])
    flagged = np.array([True, True, True, False])  # 3 flagged, 2 with a Stage 3 decision

    _pred, info = _apply_stage3_decisions(tmp_path, hadm_test, pipeline_pred_full, flagged)

    assert info["coverage_of_flagged"] == 2 / 3


def test_apply_stage3_decisions_outcome_categories_sum_to_stage3_rows(tmp_path):
    """The four outcome categories (decided / insufficient / LLM-failed /
    prep-failed) must partition the Stage 3 rows and sum to their count."""
    pd.DataFrame({
        "hadm_id": [1, 2, 3, 4],
        "decision_model": ["uphold", "insufficient_evidence", np.nan, np.nan],
        "discordance_mode": ["CONCORDANT", "NOTE_MITIGATES", "NOTE_AMPLIFIES", "PREP_FAILED"],
        "annotation_failed": [False, False, True, True],
    }).to_csv(tmp_path / "stage3_batch_results.csv", index=False)
    hadm_test = np.array([1, 2, 3, 4])

    _pred, info = _apply_stage3_decisions(
        tmp_path, hadm_test, np.array([1, 1, 1, 1]), np.array([True, True, True, True])
    )

    assert info["n_test_with_stage3_decision"] == 1   # hadm 1 uphold
    assert info["n_insufficient_evidence"] == 1       # hadm 2
    assert info["n_llm_annotation_failed"] == 1       # hadm 3 (failed, not prep)
    assert info["n_prep_failed"] == 1                 # hadm 4
    assert info["n_stage3_rows_outside_test"] == 0
    total = (info["n_test_with_stage3_decision"] + info["n_insufficient_evidence"]
             + info["n_llm_annotation_failed"] + info["n_prep_failed"])
    assert total == 4  # == number of Stage 3 rows


def test_apply_stage3_decisions_warns_on_rows_outside_test(tmp_path, capsys):
    """A Stage 3 row whose hadm_id isn't in the test partition must be counted
    and warned about loudly (it should never happen)."""
    pd.DataFrame({
        "hadm_id": [1, 999],  # 999 not in hadm_test
        "decision_model": ["uphold", "uphold"],
        "discordance_mode": ["CONCORDANT", "CONCORDANT"],
        "annotation_failed": [False, False],
    }).to_csv(tmp_path / "stage3_batch_results.csv", index=False)
    hadm_test = np.array([1, 2])

    _pred, info = _apply_stage3_decisions(
        tmp_path, hadm_test, np.array([1, 1]), np.array([True, True])
    )

    assert info["n_stage3_rows_outside_test"] == 1
    assert "WARNING" in capsys.readouterr().out


# ── _control_arm_report ───────────────────────────────────────────────────────

@pytest.fixture
def subgroups_20():  # pylint: disable=missing-function-docstring
    return pd.DataFrame({"age_band": ["18-40", "41-55", "56-70", "70+"] * 5})


def test_control_arm_matches_target_alert_rate(subgroups_20):  # pylint: disable=redefined-outer-name
    """The primary arm selects exactly m = round(rate * n) by raw score, so
    its realised alert count matches the target to within one admission."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 20)
    s1_raw = rng.uniform(0.0, 1.0, 20)
    target_rate = 0.25

    report = _control_arm_report(y, s1_raw, s1_raw, target_rate, subgroups_20)

    assert report["realised_alert_count"] == 5  # round(0.25 * 20)
    assert report["realised_alert_rate"] == pytest.approx(0.25)
    assert report["confirmed_rate"] == pytest.approx(0.25)
    assert report["target_alert_rate"] == target_rate
    assert report["selection"] == "top_m_by_raw_stage1_score"


def test_control_arm_top_m_by_raw_de_ties(subgroups_20):  # pylint: disable=redefined-outer-name
    """When the calibrated score is tied but the raw score is not, the primary
    (top-m by raw) arm hits the target exactly while the secondary
    (quantile on calibrated) overshoots -- the whole reason for the switch."""
    n = 20
    y = np.array([i % 2 for i in range(n)])
    # Calibrated score collapses to two tied blocks; raw score is distinct.
    calibrated = np.array([0.4] * 10 + [0.6] * 10, dtype=float)
    raw = np.linspace(0.01, 0.99, n)
    target_rate = 0.25  # want 5 alerts

    report = _control_arm_report(y, raw, calibrated, target_rate, subgroups_20)

    assert report["realised_alert_count"] == 5
    # The secondary calibrated-threshold arm cannot hit 5 on a tied block --
    # it overshoots to the whole top tie block (10).
    assert report["secondary_threshold_arm_calibrated"]["realised_alert_count"] == 10


def test_control_arm_is_pipeline_report_shaped(subgroups_20):  # pylint: disable=redefined-outer-name
    """Output must have the _pipeline_report shape plus the new selection fields."""
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 20)
    s1_raw = rng.uniform(0.0, 1.0, 20)

    report = _control_arm_report(y, s1_raw, s1_raw, 0.5, subgroups_20)

    for key in ("n", "pos_rate", "confirmed_rate", "precision", "recall",
                "f1", "f2", "by_age_band", "threshold", "target_alert_rate",
                "selection", "realised_alert_count", "realised_alert_rate",
                "secondary_threshold_arm_calibrated"):
        assert key in report


def test_control_arm_full_capacity_flags_everyone(subgroups_20):  # pylint: disable=redefined-outer-name
    """target_alert_rate=1.0 must flag the entire population."""
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 20)
    s1_raw = rng.uniform(0.0, 1.0, 20)

    report = _control_arm_report(y, s1_raw, s1_raw, 1.0, subgroups_20)

    assert report["confirmed_rate"] == pytest.approx(1.0)
    assert report["realised_alert_count"] == 20


# ── precision/recall CI wiring (audit finding 2026-09-18 2.2) ────────────────
# Fast, synthetic-data tests -- the real ~104k-admission population is slow
# (bootstrap.py's per-group resampling isn't vectorized; confirmed taking
# 25+ minutes of real CPU time in a live sanity check, not currently
# optimized). These exist so the CI wiring's *correctness* doesn't depend on
# ever running that slow real-data path -- previously nothing exercised
# `groups=` at all, real or synthetic.

def test_pipeline_report_without_groups_has_no_ci(subgroups_20):  # pylint: disable=redefined-outer-name
    """groups=None (the default) must skip CI computation -- backward
    compatible with the notes-cohort/conditional-triggering call sites that
    don't pass it."""
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 20)
    pred = rng.integers(0, 2, 20)

    report = _pipeline_report(y, pred, subgroups_20)

    assert "precision_ci" not in report
    assert "recall_ci" not in report


def test_pipeline_report_with_groups_has_sane_ci(subgroups_20):  # pylint: disable=redefined-outer-name
    """groups= must attach precision_ci/recall_ci whose point_estimate
    matches the report's own precision/recall, with ci_lower <= point <=
    ci_upper."""
    rng = np.random.default_rng(4)
    y = rng.integers(0, 2, 20)
    pred = rng.integers(0, 2, 20)
    groups = np.arange(20)  # one admission per patient -- no clustering

    report = _pipeline_report(y, pred, subgroups_20, groups=groups)

    for metric, ci_key in (("precision", "precision_ci"), ("recall", "recall_ci")):
        assert ci_key in report
        ci = report[ci_key]
        assert ci["point_estimate"] == pytest.approx(report[metric])
        assert ci["ci_lower"] <= ci["point_estimate"] <= ci["ci_upper"]


def test_pipeline_report_ci_single_cluster_has_zero_width(subgroups_20):  # pylint: disable=redefined-outer-name
    """If every admission belongs to the same one patient, every bootstrap
    resample is identical to the original data (only one group exists to
    sample from, with replacement) -- a deterministic property, and a much
    more robust way to confirm groups= actually drives the resampling than
    comparing CI widths across random data (a width-comparison version of
    this test was tried first and dropped: too degenerate to hold reliably
    at just 2 clusters)."""
    rng = np.random.default_rng(5)
    y = rng.integers(0, 2, 20)
    pred = rng.integers(0, 2, 20)
    groups = np.zeros(20, dtype=int)  # all 20 admissions belong to one patient

    report = _pipeline_report(y, pred, subgroups_20, groups=groups)

    assert report["precision_ci"]["ci_lower"] == pytest.approx(
        report["precision_ci"]["ci_upper"]
    )
    assert report["recall_ci"]["ci_lower"] == pytest.approx(report["recall_ci"]["ci_upper"])


def test_control_arm_report_with_groups_has_ci(subgroups_20):  # pylint: disable=redefined-outer-name
    """_control_arm_report must thread groups= through to its internal
    _pipeline_report call, same contract as testing _pipeline_report
    directly above."""
    rng = np.random.default_rng(6)
    y = rng.integers(0, 2, 20)
    s1_raw = rng.uniform(0.0, 1.0, 20)
    groups = np.arange(20)

    report = _control_arm_report(y, s1_raw, s1_raw, 0.5, subgroups_20, groups=groups)

    assert "precision_ci" in report
    assert "recall_ci" in report


# ── _conditional_triggering_report ──────────────────────────────────────────

def test_conditional_triggering_returns_none_without_batch_results(tmp_path):
    """Must return None (not raise) before any batch Stage 3 run exists --

    this is a post-hoc analysis of an existing run, not a new execution mode."""
    hadm_test = np.array([1, 2])
    result = _conditional_triggering_report(
        tmp_path, hadm_test, np.array([1, 1]), np.array([True, True]),
        np.array([0, 1]), pd.DataFrame({"age_band": ["18-40", "18-40"]}),
    )
    assert result is None


def test_conditional_triggering_concordant_cases_default_to_flag_stands(tmp_path):
    """A covered CONCORDANT case must be treated as if Stage 3 had never run --

    i.e. the Stage 1 flag simply stands (prediction 1), regardless of what
    decision_model happened to say -- conditional triggering means skipping
    the call entirely, not calling it and ignoring the answer."""
    pd.DataFrame({
        "hadm_id": [1, 2],
        "decision_model": ["override", "override"],  # would flip to 0 if applied
        "discordance_mode": ["CONCORDANT", "NOTE_MITIGATES"],
    }).to_csv(tmp_path / "stage3_batch_results.csv", index=False)

    hadm_test = np.array([1, 2])
    # pred_with_stage3 = the array AFTER Stage 3 applied: admission 2 is a
    # discordant override -> 0. The conditional arm keeps that for the
    # discordant case and forces the concordant case to alert-stands (1).
    pred_with_stage3 = np.array([0, 0])
    flagged = np.array([True, True])
    y_test = np.array([0, 1])
    sub_test = pd.DataFrame({"age_band": ["18-40", "18-40"]})

    result = _conditional_triggering_report(
        tmp_path, hadm_test, pred_with_stage3, flagged, y_test, sub_test
    )

    assert result is not None
    assert result["llm_calls_saved"] == 1  # the concordant case
    assert result["conditional_llm_calls"] == 1  # the discordant case
    assert result["blanket_llm_calls"] == 2
    # admission 1 (concordant, flag stands) -> predicted positive despite "override"
    # admission 2 (discordant, real decision kept) -> pred_with_stage3[1]=0 -> negative
    assert result["report"]["confirmed_rate"] == pytest.approx(0.5)


def test_conditional_triggering_uncovered_admissions_keep_prior_prediction(tmp_path):
    """An admission the blanket run never covered must keep pipeline_pred_full,
    same as the real (non-conditional) pipeline's fallback behaviour."""
    pd.DataFrame({
        "hadm_id": [1],
        "decision_model": ["uphold"],
        "discordance_mode": ["NOTE_AMPLIFIES"],
    }).to_csv(tmp_path / "stage3_batch_results.csv", index=False)

    hadm_test = np.array([1, 2])
    pipeline_pred_full = np.array([1, 0])  # admission 2's prior C9 fallback is negative
    flagged = np.array([True, True])
    y_test = np.array([0, 0])
    sub_test = pd.DataFrame({"age_band": ["18-40", "18-40"]})

    result = _conditional_triggering_report(
        tmp_path, hadm_test, pipeline_pred_full, flagged, y_test, sub_test
    )

    assert result["blanket_llm_calls"] == 1
    assert result["llm_calls_saved"] == 0  # the one covered case was discordant, not saved
    assert result["conditional_llm_calls"] == 1


def test_conditional_triggering_concordant_insufficient_still_alert_stands(tmp_path):
    """A CONCORDANT case whose auditor returned insufficient_evidence (no
    uphold/override) must still be treated as alert-stands and counted as a
    saved call -- decided from discordance_mode alone, NOT gated by whether a
    real decision came back. And blanket == conditional + saved must hold even
    though one covered case has no uphold/override decision."""
    pd.DataFrame({
        "hadm_id": [1, 2],
        "decision_model": ["insufficient_evidence", "override"],
        "discordance_mode": ["CONCORDANT", "NOTE_MITIGATES"],
    }).to_csv(tmp_path / "stage3_batch_results.csv", index=False)

    hadm_test = np.array([1, 2])
    pred_with_stage3 = np.array([0, 0])  # blanket pipeline's applied predictions
    flagged = np.array([True, True])
    y_test = np.array([1, 0])
    sub_test = pd.DataFrame({"age_band": ["18-40", "18-40"]})

    result = _conditional_triggering_report(
        tmp_path, hadm_test, pred_with_stage3, flagged, y_test, sub_test
    )

    assert result["llm_calls_saved"] == 1        # concordant counted as saved...
    assert result["conditional_llm_calls"] == 1  # ...the discordant one as a call...
    assert result["blanket_llm_calls"] == 2      # ...and blanket == saved + conditional
    assert (result["blanket_llm_calls"]
            == result["conditional_llm_calls"] + result["llm_calls_saved"])
    # concordant insufficient -> alert stands (1) despite pred_with_stage3[0]=0;
    # discordant override -> keeps pred_with_stage3[1]=0 -> conditional_pred=[1,0].
    assert result["report"]["confirmed_rate"] == pytest.approx(0.5)


def test_both_agree_withdraws_only_when_model_and_rule_override(tmp_path):
    """N4 secondary policy: an alert is withdrawn only when decision_model AND
    decision_rule both say override; a model override that the rule doesn't
    confirm leaves the alert standing (unlike the primary chain)."""
    pd.DataFrame({
        "hadm_id": [1, 2, 3],
        "decision_model": ["override", "override", "uphold"],
        "decision_rule":  ["override", "uphold",   "uphold"],
    }).to_csv(tmp_path / "stage3_batch_results.csv", index=False)

    hadm_test = np.array([1, 2, 3])
    pred_with_stage3 = np.array([0, 0, 1])  # primary withdrew both overrides (1 and 2)
    flagged = np.array([True, True, True])
    y = np.array([0, 1, 1])
    sub = pd.DataFrame({"age_band": ["18-40", "18-40", "18-40"]})
    raw = np.array([0.9, 0.8, 0.7])

    res = _both_agree_report(
        tmp_path, hadm_test, pred_with_stage3, flagged, y, sub,
        s1_scores_raw=raw, s1_scores=raw,
    )

    # hadm1 both-override -> withdrawn (0); hadm2 model-override/rule-uphold ->
    # alert stands (1); hadm3 uphold -> 1. Secondary rate = 2/3 (primary was 1/3).
    assert res["n_alerts_withdrawn"] == 1
    assert res["report"]["confirmed_rate"] == pytest.approx(2 / 3)
    # Its control arm is volume-matched to the secondary's realised rate.
    ctrl = res["control_arm_stage1_matched"]
    assert abs(ctrl["realised_alert_count"] - round(res["report"]["confirmed_rate"] * 3)) <= 1


def test_both_agree_returns_none_without_batch_results(tmp_path):
    """No batch Stage 3 result yet -> None, not a crash."""
    assert _both_agree_report(
        tmp_path, np.array([1]), np.array([1]), np.array([True]), np.array([0]),
        pd.DataFrame({"age_band": ["18-40"]}),
        s1_scores_raw=np.array([0.5]), s1_scores=np.array([0.5]),
    ) is None


def test_conditional_predictions_discordant_keeps_stage3_mapping():
    """Locks the discordant mapping: a discordant row keeps pred_with_stage3,
    which the pipeline builds as uphold->1, override->0, insufficient->that
    row's stage2_confirmed. A concordant row is forced to alert-stands (1)."""
    def _stage3_applied(decision, stage2_confirmed):
        if decision == "uphold":
            return 1
        if decision == "override":
            return 0
        return int(stage2_confirmed)  # insufficient_evidence / failed -> Stage 2 fallback

    rows = [  # (decision, stage2_confirmed, discordance_mode)
        ("uphold", 0, "NOTE_MITIGATES"),
        ("override", 1, "NOTE_AMPLIFIES"),
        ("insufficient_evidence", 1, "NOTE_MITIGATES"),  # -> stage2_confirmed == 1
        ("override", 1, "CONCORDANT"),                   # concordant -> alert stands
    ]
    mode_arr = np.array([r[2] for r in rows], dtype=object)
    pred_with_stage3 = np.array([_stage3_applied(r[0], r[1]) for r in rows])
    flagged = np.array([True, True, True, True])

    out = _conditional_predictions(mode_arr, pred_with_stage3, flagged)

    assert list(out) == [1, 0, 1, 1]
