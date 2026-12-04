"""End-to-end pipeline evaluation on the Stage 1 held-out test set.

Both Stage 1 and Stage 2 models are evaluated on patients that neither model
has ever seen:

- Stage 1 is evaluated on ``artifact["test_idx"]`` — its standard held-out split.
- Stage 2 scores for those same patients come from ``stage2_results.csv``.
  Because Stage 2 was fine-tuned only on Stage 1's *training* partition, any
  patient in Stage 1's test partition is also out-of-sample for Stage 2.

The script reports four evaluation blocks:

1. **Stage 1 alone** — AUROC / AUPRC / recall / precision on the test partition.
2. **Stage 2 alone** — AUROC / recall / precision on the subset of test-partition
   patients that were Stage 1-flagged *and* had a discharge note (the Stage 2
   inference population).
3. **Full pipeline** — the final binary prediction for all test-partition
   patients: Stage 3's uphold/override decision (see ``src/stage3/batch.py``);
   Stage 2's age-band decision where the auditor gives no usable decision
   (abstention, invalid answer, input not prepared); flagged admissions
   without a summary keep their Stage 1 alert. Reports pipeline-level
   precision / recall / F1 / F2.
4. **Control arm** — Stage 1 alone, thresholded to match the full pipeline's
   own alert volume (block 3 above). The load-bearing comparison for RQ3:
   without it there is no answer to whether the cascade + audit caught more
   than simply tightening Stage 1's threshold to the same alert budget would
   have. Always report alongside the full pipeline, never omit.

Per-age-band breakdowns are included for all four blocks.

Also reports ``pipeline.conditional_triggering``: a post-hoc analysis (not a
different execution mode) of what discordant-only Stage 3 triggering would
have cost/saved versus the real blanket run — see
``_conditional_triggering_report``.

Output: ``models/pipeline_evaluation.json`` (printed summary + JSON).

Usage::

    python -m src.model.evaluate_pipeline
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config import get_model_dir, load_config
from src.config_schema import AppConfig
from src.data.features import load_feature_matrix, split_xy
from src.model.bootstrap import bootstrap_ci
from src.model.calibration import apply_calibration
from src.model.metrics import auprc as compute_auprc
from src.model.metrics import select_threshold_for_capacity


# ── helpers ───────────────────────────────────────────────────────────────────

def _precision_recall_f(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Return precision, recall, F1, F2 from binary arrays."""
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    f2   = 5 * prec * rec / (4 * prec + rec) if (4 * prec + rec) > 0 else 0.0
    return {
        "precision": round(prec, 5), "recall": round(rec, 5),
        "f1": round(f1, 5), "f2": round(f2, 5),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def _precision_metric(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """precision, as a bare float -- bootstrap_ci's metric_fn contract."""
    return _precision_recall_f(y_true, y_pred)["precision"]


def _recall_metric(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """recall, as a bare float -- bootstrap_ci's metric_fn contract."""
    return _precision_recall_f(y_true, y_pred)["recall"]


def _add_precision_recall_ci(
    report: dict, y_true: np.ndarray, pred: np.ndarray, groups: np.ndarray
) -> dict:
    """Attach patient-clustered bootstrap CIs for precision/recall to a
    report dict in place, returning it.

    Added 2026-09-18: the RQ3 headline comparison (pipeline.full_cohort vs.
    pipeline.control_arm_stage1_matched) previously reported bare point
    estimates only -- unlike RQ1's compare_stages.py, which correctly uses
    a paired bootstrap for the AUROC difference. Without this it was
    impossible to tell whether e.g. 0.437 vs 0.431 precision was a real
    difference or noise around two close numbers. Patient-clustered
    (``subject_id``, via ``groups``) for the same reason RQ1's resampling
    is patient-level, not admission-level -- see src/model/bootstrap.py.
    """
    report["precision_ci"] = bootstrap_ci(y_true, pred, _precision_metric, groups=groups)
    report["recall_ci"] = bootstrap_ci(y_true, pred, _recall_metric, groups=groups)
    return report


def _band_breakdown(
    y_true: np.ndarray,
    scores: np.ndarray | None,
    pred: np.ndarray,
    subgroups: pd.DataFrame,
) -> dict:
    """Per-age-band metrics breakdown."""
    bands: dict = {}
    for band in sorted(subgroups["age_band"].dropna().unique(), key=str):
        mask = (subgroups["age_band"] == band).values
        yt = y_true[mask]
        yp = pred[mask]
        entry: dict = {"n": int(mask.sum()), "pos_rate": float(yt.mean())}
        if scores is not None and len(np.unique(yt)) > 1:
            entry["auroc"] = float(roc_auc_score(yt, scores[mask]))
        entry.update(_precision_recall_f(yt, yp))
        bands[str(band)] = entry
    return bands


def _stage1_report(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    subgroups: pd.DataFrame,
) -> dict:
    """Stage 1 evaluation report dict."""
    pred = (scores >= threshold).astype(int)
    report: dict = {
        "n": int(len(y_true)),
        "pos_rate": float(y_true.mean()),
        "auroc": float(roc_auc_score(y_true, scores)),
        "auprc": float(compute_auprc(y_true, scores)),
        "threshold": float(threshold),
    }
    report.update(_precision_recall_f(y_true, pred))
    report["by_age_band"] = _band_breakdown(y_true, scores, pred, subgroups)
    return report


def _stage2_report(
    y_true: np.ndarray,
    s2_scores: np.ndarray,
    s2_confirmed: np.ndarray,
    subgroups: pd.DataFrame,
) -> dict:
    """Stage 2 evaluation report dict (only Stage 1-flagged patients with notes)."""
    report: dict = {
        "n": int(len(y_true)),
        "pos_rate": float(y_true.mean()),
    }
    if len(np.unique(y_true)) > 1:
        report["auroc"] = float(roc_auc_score(y_true, s2_scores))
        report["auprc"] = float(compute_auprc(y_true, s2_scores))
    else:
        report["auroc"] = None
        report["auprc"] = None
    report.update(_precision_recall_f(y_true, s2_confirmed))
    report["by_age_band"] = _band_breakdown(y_true, s2_scores, s2_confirmed, subgroups)
    return report


def _pipeline_report(
    y_true: np.ndarray,
    pipeline_pred: np.ndarray,
    subgroups: pd.DataFrame,
    groups: np.ndarray | None = None,
) -> dict:
    """Pipeline-level evaluation treating Stage 2 confirmed as the final label.

    ``groups`` (subject_id, optional): when given, attaches patient-
    clustered bootstrap CIs for precision/recall (see
    _add_precision_recall_ci). Optional and defaults to ``None`` (no CIs)
    so existing callers that don't need this -- the notes-cohort and
    conditional-triggering post-hoc reports -- are unaffected; only the
    two RQ3 headline call sites (full_cohort, control_arm) pass it.
    """
    report: dict = {
        "n": int(len(y_true)),
        "pos_rate": float(y_true.mean()),
        "confirmed_rate": float(pipeline_pred.mean()),
    }
    report.update(_precision_recall_f(y_true, pipeline_pred))
    report["by_age_band"] = _band_breakdown(y_true, None, pipeline_pred, subgroups)
    if groups is not None:
        _add_precision_recall_ci(report, y_true, pipeline_pred, groups)
    return report


def _control_arm_report(
    y_true: np.ndarray,
    s1_scores_raw: np.ndarray,
    s1_scores_calibrated: np.ndarray,
    target_alert_rate: float,
    subgroups: pd.DataFrame,
    groups: np.ndarray | None = None,
) -> dict:
    """Stage 1 alone, selected to match the full system's alert volume.

    The load-bearing comparison for RQ3 (internal review, 2026-08-27):
    without this, there is no answer to "did the cascade + audit add
    anything, or would tightening Stage 1's own threshold to the same alert
    budget have caught as much?" Distinct from compare_stages.py's matched-
    capacity operating point, which matches Stage 2 to Stage 1's *pre-audit*
    flag rate for RQ1 -- this matches Stage 1 to the whole system's
    *post-audit* rate (Stage 3's decision, not Stage 2's threshold) for RQ3.

    Primary selection is the top ``m = round(target_alert_rate * n)``
    admissions by RAW Stage 1 score (stable descending argsort), NOT a
    quantile threshold on the calibrated score: the isotonic-calibrated score
    has only ~47 distinct values at the top, so a quantile threshold lands on
    a big tie block and flags far more than the target, making the "matched
    alert volume" comparison not actually matched. The raw probability breaks
    those ties, so the realised alert count equals the pipeline's to within
    one admission. The old calibrated-threshold arm is kept as a secondary,
    clearly-labelled field for comparison.

    Args:
        y_true:                ground-truth labels for the test partition.
        s1_scores_raw:         raw (uncalibrated) Stage 1 scores -- the
                               primary selection ranks on these.
        s1_scores_calibrated:  calibrated Stage 1 scores -- the secondary
                               threshold arm uses these.
        target_alert_rate:     the full system's final alert rate to match
                               (``pipeline.full_cohort.confirmed_rate``).
        subgroups:             age-band subgroup dataframe, aligned to y_true.
        groups:                optional subject_id array -- see
                               _pipeline_report's groups docstring.

    Returns:
        A `_pipeline_report`-shaped dict for the primary top-m arm, plus
        ``selection``, ``target_alert_rate``, ``realised_alert_count``,
        ``realised_alert_rate``, ``threshold`` (the raw-score cutoff), and
        ``secondary_threshold_arm_calibrated`` (the old arm).
    """
    raw = np.asarray(s1_scores_raw, dtype=float)
    n = len(y_true)
    m = round(target_alert_rate * n)
    order = np.argsort(-raw, kind="stable")
    pred = np.zeros(n, dtype=int)
    if m > 0:
        pred[order[:m]] = 1
    report = _pipeline_report(y_true, pred, subgroups, groups=groups)
    report["selection"] = "top_m_by_raw_stage1_score"
    report["target_alert_rate"] = float(target_alert_rate)
    report["realised_alert_count"] = int(pred.sum())
    report["realised_alert_rate"] = float(pred.sum() / n) if n else 0.0
    report["threshold"] = float(raw[order[m - 1]]) if m > 0 else float("inf")

    # Secondary (old behaviour, kept for comparison): quantile threshold on
    # the CALIBRATED score. Its realised alert count overshoots the target
    # when the calibrated score is tied -- that overshoot is exactly why the
    # primary arm switched to top-m-by-raw.
    calibrated = np.asarray(s1_scores_calibrated, dtype=float)
    sec_threshold = select_threshold_for_capacity(calibrated, max(target_alert_rate, 1e-6))
    sec_pred = (calibrated >= sec_threshold).astype(int)
    sec = _pipeline_report(y_true, sec_pred, subgroups, groups=groups)
    sec["threshold"] = float(sec_threshold)
    sec["realised_alert_count"] = int(sec_pred.sum())
    sec["realised_alert_rate"] = float(sec_pred.sum() / n) if n else 0.0
    report["secondary_threshold_arm_calibrated"] = sec
    return report


def _load_test_partition(
    artifact: dict, cfg: AppConfig
) -> tuple[object, np.ndarray, pd.DataFrame, np.ndarray, np.ndarray]:
    """Load Stage 1 test partition features, labels, subgroups, hadm_ids,
    and subject_ids (for patient-clustered bootstrap resampling -- see
    src/model/bootstrap.py; previously discarded here, so the RQ3
    pipeline-vs-control-arm comparison had no CIs at all, unlike RQ1's
    compare_stages.py which does this correctly).

    Returns:
        (x_test, y_test, sub_test, hadm_test, groups_test)
    """
    matrix = load_feature_matrix(cfg, artifact["mode"])
    features, y, groups, subgroups, _ = split_xy(matrix)
    idx = artifact["test_idx"]
    x_test = features.iloc[idx][artifact["feature_cols"]]
    y_test = y[idx]
    sub_test = subgroups.iloc[idx].reset_index(drop=True)
    hadm_test = matrix.iloc[idx]["hadm_id"].values
    groups_test = groups[idx]
    return x_test, y_test, sub_test, hadm_test, groups_test


def _eval_stage2(
    model_dir: object,
    hadm_test: np.ndarray,
    y_test: np.ndarray,
    sub_test: pd.DataFrame,
    s1_scores: np.ndarray,
    s1_threshold: float,
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """Load Stage 2 results for the test partition and compute evaluation report.

    C9 fallback (2026-08-25): 6,313 of 16,212 (38.9%) of Stage 1-flagged
    patients have no discharge note and therefore no Stage 2 score. The old pipeline_pred
    silently scored these as negative (0), which is wrong — they were never
    seen by Stage 2 at all, so Stage 1's own flag is the only available
    prediction for them. ``pipeline_pred_full`` now uses, per admission:
    not flagged -> 0; flagged + has note -> stage2_confirmed;
    flagged + no note -> 1 (Stage 1 fallback).

    Args:
        model_dir:     path to models directory.
        hadm_test:     hadm_ids for the Stage 1 test partition.
        y_test:        ground-truth labels aligned to hadm_test.
        sub_test:      subgroup dataframe aligned to hadm_test.
        s1_scores:     Stage 1 probability scores aligned to hadm_test.
        s1_threshold:  Stage 1 classification threshold.

    Returns:
        (s2_report, pipeline_pred_full, has_s2, flagged) — ``pipeline_pred_full``
        is the C9-corrected final binary output over the whole test partition;
        ``has_s2`` and ``flagged`` are boolean masks used to build the
        notes-cohort vs. full-cohort split.
    """
    flagged = s1_scores >= s1_threshold
    s2_path = model_dir / "stage2_results.csv"
    if not s2_path.exists():
        print("[pipeline_eval] stage2_results.csv not found — skipping Stage 2.")
        return {"available": False}, flagged.astype(int), np.zeros_like(flagged), flagged

    s2_all = pd.read_csv(s2_path)
    s2_rows = s2_all[s2_all["hadm_id"].isin(set(hadm_test))].set_index("hadm_id")

    s2_scores_arr = np.array([s2_rows["stage2_score"].get(h, float("nan")) for h in hadm_test])
    s2_conf_arr = np.array([s2_rows["stage2_confirmed"].get(h, 0) for h in hadm_test], dtype=int)
    has_s2 = ~np.isnan(s2_scores_arr)

    # C9: flagged-but-no-note patients fall back to Stage 1's own positive flag.
    pipeline_pred_full = np.where(has_s2, s2_conf_arr, flagged.astype(int))
    pipeline_pred_full = np.where(flagged, pipeline_pred_full, 0)

    if has_s2.sum() == 0:
        return {"available": False}, pipeline_pred_full, has_s2, flagged

    sub_s2 = sub_test[has_s2].reset_index(drop=True)
    report = _stage2_report(y_test[has_s2], s2_scores_arr[has_s2], s2_conf_arr[has_s2], sub_s2)
    report["available"] = True
    report["n_test_with_s2_scores"] = int(has_s2.sum())
    report["n_flagged_no_note"] = int((flagged & ~has_s2).sum())
    report["note_coverage_of_flagged"] = (
        float(has_s2.sum() / flagged.sum()) if flagged.sum() else 0.0
    )
    print(f"[pipeline_eval] Stage 2 (flagged+notes n={has_s2.sum():,}, "
          f"note coverage of flagged={report['note_coverage_of_flagged']:.1%}): "
          f"AUROC={report.get('auroc', 'n/a')}  "
          f"recall={report['recall']:.3f}  precision={report['precision']:.3f}")
    return report, pipeline_pred_full, has_s2, flagged


def _apply_stage3_decisions(
    model_dir: object,
    hadm_test: np.ndarray,
    pipeline_pred_full: np.ndarray,
    flagged: np.ndarray,
) -> tuple[np.ndarray, dict]:
    """Overlay Stage 3's decision onto the final prediction, where available.

    Per docs/ARCHITECTURE.md, the pipeline's final prediction should be
    Stage 3's own uphold/override decision (``decision_model`` — renamed from
    ``decision``), not Stage 2's confirm/reject threshold
    — Stage 2's score is evidence Stage 3 reasons over, not the final word.
    Requires a batch Stage 3 run (``src/stage3/batch.py``); where it doesn't
    cover an admission (not flagged, no note, an ``annotation_failed``
    audit, or an explicit ``insufficient_evidence`` verdict), the existing
    C9-corrected prediction (``stage2_confirmed``, falling back to Stage 1's
    flag for note-less admissions) is left unchanged.
    ``insufficient_evidence`` is treated the same as "no coverage", not
    silently counted as either uphold or override — this function only ever
    narrows the gap between "what's implemented" and "what the design calls
    for", never silently drops or miscounts coverage.

    Returns:
        (pipeline_pred_with_stage3, info) — ``info`` reports coverage and the
        four mutually-exclusive outcome categories, counted over ``hadm_test``
        (the thesis reports test-partition numbers): ``n_test_with_stage3_decision``
        (decided: uphold/override), ``n_insufficient_evidence``,
        ``n_llm_annotation_failed`` (the LLM was called but returned
        unparseable output; excludes PREP_FAILED), and ``n_prep_failed`` (prep
        failed before any call). These four sum to the number of Stage 3 rows,
        ON THE ASSUMPTION that every Stage 3 row's hadm_id is in the test
        partition -- true because the batch only scores flagged test
        admissions with a note. ``n_stage3_rows_outside_test`` counts any that
        aren't (should be 0; a loud warning fires if not, since the four
        categories would then stop summing to the CSV row count). If no batch
        Stage 3 result exists yet, ``pipeline_pred_full`` is returned unchanged
        and ``info["available"]`` is ``False``.
    """
    s3_path = model_dir / "stage3_batch_results.csv"
    if not s3_path.exists():
        return pipeline_pred_full, {
            "available": False,
            "note": (
                "stage3_batch_results.csv not found -- final prediction is "
                "stage2_confirmed (+ C9 Stage 1 fallback), not yet Stage 3's "
                "decision. Run `python -m src.stage3.batch` first."
            ),
        }

    s3_all = pd.read_csv(s3_path)
    s3_rows = s3_all.set_index("hadm_id")
    decisions = (
        s3_rows["decision_model"] if "decision_model" in s3_rows.columns
        else pd.Series(dtype=object)
    )
    modes = (
        s3_rows["discordance_mode"] if "discordance_mode" in s3_rows.columns
        else pd.Series(dtype=object)
    )
    annotation_failed = (
        s3_rows["annotation_failed"] if "annotation_failed" in s3_rows.columns
        else pd.Series(dtype=object)
    )

    decision_arr = np.array([decisions.get(h, None) for h in hadm_test], dtype=object)
    mode_arr = np.array([modes.get(h, None) for h in hadm_test], dtype=object)
    failed_arr = np.array([bool(annotation_failed.get(h, False)) for h in hadm_test])
    has_s3 = np.array([d in ("uphold", "override") for d in decision_arr])
    is_insufficient = decision_arr == "insufficient_evidence"
    is_prep_failed = mode_arr == "PREP_FAILED"
    is_llm_failed = failed_arr & ~is_prep_failed  # LLM called but output unparseable

    pred = np.where(has_s3, (decision_arr == "uphold").astype(int), pipeline_pred_full)
    pred = np.where(flagged, pred, 0)  # never-flagged admissions always stay negative

    # Stage 3 rows whose hadm_id isn't in the test partition (should be 0).
    hadm_set = {int(h) for h in hadm_test}
    n_outside = int(sum(1 for h in s3_rows.index if int(h) not in hadm_set))
    if n_outside:
        print(f"[pipeline_eval] WARNING: {n_outside} Stage 3 row(s) have a hadm_id NOT in "
              "the test partition. The decided/insufficient/LLM-failed/prep-failed counts "
              "will not sum to the Stage 3 CSV row count. This should be 0 -- the batch "
              "only scores flagged test admissions with a note.")

    coverage = float(has_s3.sum() / flagged.sum()) if flagged.sum() else 0.0
    info = {
        "available": True,
        "n_test_with_stage3_decision": int(has_s3.sum()),
        "coverage_of_flagged": coverage,
        "n_insufficient_evidence": int(is_insufficient.sum()),
        "n_llm_annotation_failed": int(is_llm_failed.sum()),
        "n_prep_failed": int(is_prep_failed.sum()),
        "n_stage3_rows_outside_test": n_outside,
    }
    print(f"[pipeline_eval] Stage 3 decisions applied to {has_s3.sum():,} / "
          f"{int(flagged.sum()):,} flagged admissions ({coverage:.1%} coverage). "
          f"Outcomes: {int(has_s3.sum()):,} decided, {int(is_insufficient.sum()):,} "
          f"insufficient_evidence, {int(is_llm_failed.sum()):,} LLM-failed, "
          f"{int(is_prep_failed.sum()):,} prep-failed.")
    return pred, info


# Conditional-triggering rule for CONCORDANT cases: under discordant-only
# triggering the auditor is never called on a concordant case, so its alert is
# left standing (Stage 1's flag = positive). Decided from discordance_mode
# alone, never from what the auditor happened to return. The team may later
# switch this to the Stage 2 decision.
_CONCORDANT_ALERT_STANDS = 1


def _conditional_predictions(
    mode_arr: np.ndarray, pred_with_stage3: np.ndarray, flagged: np.ndarray
) -> np.ndarray:
    """Per-admission prediction under discordant-only Stage 3 triggering.

    CONCORDANT (decided from ``discordance_mode`` alone) -> Stage 1's alert
    stands (``_CONCORDANT_ALERT_STANDS``), regardless of what the auditor
    returned. Everything else -- discordant, PREP_FAILED, or no Stage 3 row --
    keeps ``pred_with_stage3``, the array AFTER Stage 3 was applied, so a
    discordant case keeps its real decision (uphold -> 1, override -> 0,
    insufficient_evidence / failed -> that admission's Stage 2 decision via
    the pipeline's fallback chain). Not flagged -> 0.
    """
    is_concordant = mode_arr == "CONCORDANT"
    pred = np.where(is_concordant, _CONCORDANT_ALERT_STANDS, pred_with_stage3)
    return np.where(flagged, pred, 0)


def _conditional_triggering_report(
    model_dir: object,
    hadm_test: np.ndarray,
    pred_with_stage3: np.ndarray,
    flagged: np.ndarray,
    y_test: np.ndarray,
    sub_test: pd.DataFrame,
    groups: np.ndarray | None = None,
) -> dict | None:
    """Report what the pipeline would look like under conditional (discordant-
    only) Stage 3 triggering — computed post-hoc from a completed BLANKET
    batch run. Does NOT change ``run_batch_audit``'s targeting logic
    (docs/ARCHITECTURE.md §5): whether Stage 3 should only be called on
    discordant cases was an open, undecided question, and committing to it
    as the execution mode would mean never learning what auditing concordant
    cases would have found. This answers the question empirically instead —
    a CONCORDANT case (by discordance_mode alone, not gated by what the
    auditor returned) is treated as if Stage 3 had never been called (Stage
    1's flag stands); every other admission keeps ``pred_with_stage3``.

    ``pred_with_stage3`` MUST be the prediction array AFTER Stage 3 was
    applied (``_apply_stage3_decisions``), not the Stage-2-only array
    ``_eval_stage2`` returns under the same name. The caller currently passes
    the post-Stage-3 array; if that call is ever moved above
    ``_apply_stage3_decisions``, the auditor's decisions would silently vanish
    from the discordant rows of this analysis.

    Args:
        groups: optional subject_id array -- see ``_pipeline_report``'s
                ``groups`` docstring. Passed through so this arm gets the
                same patient-clustered bootstrap CIs as ``full_cohort`` and
                ``control_arm_stage1_matched``, instead of bare point
                estimates only.

    Returns:
        None if no batch Stage 3 result exists yet. Otherwise a dict with
        ``blanket_llm_calls`` (every call the blanket run made: all admissions
        with a real discordance mode, incl. insufficient/failed, excl.
        PREP_FAILED), ``conditional_llm_calls`` (discordant only),
        ``llm_calls_saved`` (concordant only; blanket == conditional + saved),
        and ``report`` (a ``_pipeline_report``-shaped dict under the
        conditional policy, directly comparable to ``pipeline.full_cohort``).
    """
    s3_path = model_dir / "stage3_batch_results.csv"
    if not s3_path.exists():
        return None

    s3_all = pd.read_csv(s3_path)
    s3_rows = s3_all.set_index("hadm_id")
    modes = (
        s3_rows["discordance_mode"] if "discordance_mode" in s3_rows.columns
        else pd.Series(dtype=object)
    )
    mode_arr = np.array([modes.get(h, None) for h in hadm_test], dtype=object)

    # Concordant vs discordant from discordance_mode ALONE. PREP_FAILED and
    # admissions with no Stage 3 row (mode None) are neither -- no real
    # discordance was computed and (for PREP_FAILED) no LLM call was made.
    is_concordant = mode_arr == "CONCORDANT"
    is_discordant = np.isin(mode_arr, ["NOTE_MITIGATES", "NOTE_AMPLIFIES"])

    conditional_pred = _conditional_predictions(mode_arr, pred_with_stage3, flagged)

    return {
        "blanket_llm_calls": int(is_concordant.sum() + is_discordant.sum()),
        "conditional_llm_calls": int(is_discordant.sum()),
        "llm_calls_saved": int(is_concordant.sum()),
        "report": _pipeline_report(y_test, conditional_pred, sub_test, groups=groups),
    }


def _both_agree_report(
    model_dir: object,
    hadm_test: np.ndarray,
    pred_with_stage3: np.ndarray,
    flagged: np.ndarray,
    y_test: np.ndarray,
    sub_test: pd.DataFrame,
    *,
    s1_scores_raw: np.ndarray,
    s1_scores: np.ndarray,
    groups: np.ndarray | None = None,
) -> dict | None:
    """Secondary, stricter withdrawal policy: an alert is withdrawn ONLY when
    the LLM's ``decision_model`` AND the code-computed ``decision_rule`` both
    say ``override``. A model override that ``decision_rule`` doesn't confirm
    (its quote-verified grounds don't actually justify the override) leaves
    the alert standing. Every other admission follows the primary chain
    (``pred_with_stage3``): uphold stays, insufficient/no-decision keeps the
    Stage 2 fallback.

    Recomputed from the batch CSV (needs both decision columns), not derived
    from ``pred_with_stage3`` alone. Comes with its OWN top-m-by-raw control
    arm matched to this policy's realised alert volume, so it is comparable
    to Stage 1 alone on the same terms the primary policy is.

    Returns None if no batch Stage 3 result exists yet.
    """
    s3_path = model_dir / "stage3_batch_results.csv"
    if not s3_path.exists():
        return None
    s3 = pd.read_csv(s3_path).set_index("hadm_id")
    dec = s3["decision_model"] if "decision_model" in s3.columns else pd.Series(dtype=object)
    rule = s3["decision_rule"] if "decision_rule" in s3.columns else pd.Series(dtype=object)
    decision_arr = np.array([dec.get(h, None) for h in hadm_test], dtype=object)
    rule_arr = np.array([rule.get(h, None) for h in hadm_test], dtype=object)

    has_s3 = np.isin(decision_arr, ["uphold", "override"])
    both_override = (decision_arr == "override") & (rule_arr == "override")
    # Covered admissions: alert stands (1) unless BOTH decisions say override
    # (0). Everything else keeps the primary chain.
    pred = np.where(has_s3, (~both_override).astype(int), pred_with_stage3)
    pred = np.where(flagged, pred, 0)

    report = _pipeline_report(y_test, pred, sub_test, groups=groups)
    control = _control_arm_report(
        y_test, s1_scores_raw, s1_scores, report["confirmed_rate"], sub_test, groups=groups
    )
    return {
        "policy": "withdraw_only_if_decision_model_and_decision_rule_both_override",
        "n_alerts_withdrawn": int((both_override & flagged).sum()),
        "report": report,
        "control_arm_stage1_matched": control,
    }


def _print_pipeline_line(prefix: str, report: dict) -> None:
    """Print a pipeline/control-arm report line, with precision/recall CIs
    if the report carries them (see _add_precision_recall_ci). ``prefix``
    carries the report-specific context (n, cohort description) since
    full_cohort/control_arm each need different framing text.
    """
    p_ci, r_ci = report["precision_ci"], report["recall_ci"]
    print(f"{prefix}precision={report['precision']:.3f} "
          f"[{p_ci['ci_lower']:.3f}, {p_ci['ci_upper']:.3f}]  "
          f"recall={report['recall']:.3f} [{r_ci['ci_lower']:.3f}, {r_ci['ci_upper']:.3f}]  "
          f"F1={report['f1']:.3f}  F2={report['f2']:.3f}")


def _print_stage3_policy_reports(conditional_report: dict | None, both_agree: dict | None) -> None:
    """Print the two post-hoc Stage 3 policy reports (conditional triggering,
    and the N4 both-agree secondary policy with its matched control arm), each
    only if its batch result exists."""
    if conditional_report is not None:
        cr = conditional_report["report"]
        print(f"[pipeline_eval] Conditional triggering (discordant-only, post-hoc): "
              f"{conditional_report['conditional_llm_calls']:,} LLM calls "
              f"({conditional_report['llm_calls_saved']:,} saved vs. blanket "
              f"{conditional_report['blanket_llm_calls']:,}) -> "
              f"precision={cr['precision']:.3f}  recall={cr['recall']:.3f}")
    if both_agree is not None:
        ba, ba_ctrl = both_agree["report"], both_agree["control_arm_stage1_matched"]
        _print_pipeline_line(
            "[pipeline_eval] Secondary policy (withdraw only if model+rule both "
            f"override; {both_agree['n_alerts_withdrawn']:,} withdrawn): ", ba,
        )
        _print_pipeline_line(
            "[pipeline_eval]   its matched control arm (Stage 1 top-m by raw @ "
            f"{ba_ctrl['realised_alert_rate']:.1%}): ", ba_ctrl,
        )


# ── main evaluation ───────────────────────────────────────────────────────────

def evaluate_pipeline(cfg: AppConfig) -> dict:
    """Run the end-to-end pipeline evaluation and save the report.

    Args:
        cfg: validated project config.

    Returns:
        Dict with stage1, stage2, and pipeline sub-reports.
    """
    model_dir = get_model_dir()
    artifact = joblib.load(model_dir / f"stage1_{cfg.stage1.model}.joblib")

    x_test, y_test, sub_test, hadm_test, groups_test = _load_test_partition(artifact, cfg)
    s1_scores_raw = artifact["estimator"].predict_proba(x_test)[:, 1]
    s1_scores = apply_calibration(artifact, s1_scores_raw)
    s1_report = _stage1_report(y_test, s1_scores, artifact["threshold"], sub_test)
    print(f"\n[pipeline_eval] Stage 1 (test n={s1_report['n']:,}): "
          f"AUROC={s1_report['auroc']:.4f}  "
          f"recall={s1_report['recall']:.3f}  precision={s1_report['precision']:.3f}")

    s2_report, pipeline_pred_full, has_s2, flagged = _eval_stage2(
        model_dir, hadm_test, y_test, sub_test, s1_scores, artifact["threshold"]
    )
    pipeline_pred_full, s3_info = _apply_stage3_decisions(
        model_dir, hadm_test, pipeline_pred_full, flagged
    )

    # Full cohort (C9, primary): every test admission, note-less flagged
    # patients fall back to Stage 1's own flag rather than being silently
    # scored negative.
    full_report_ = _pipeline_report(y_test, pipeline_pred_full, sub_test, groups=groups_test)
    _print_pipeline_line(
        f"[pipeline_eval] Pipeline, full cohort (n={full_report_['n']:,}, "
        "C9 fallback applied): ",
        full_report_,
    )

    # Notes cohort (secondary): restricted to admissions Stage 2 actually saw
    # (not flagged, or flagged with a note) — matches how "+21% precision"
    # style claims were computed before the C9 fix. Kept for comparability;
    # never report this number alone (P2/C9 in the 2026-08-19 review).
    notes_mask = (~flagged) | has_s2
    sub_notes = sub_test[notes_mask].reset_index(drop=True)
    notes_report = _pipeline_report(
        y_test[notes_mask], pipeline_pred_full[notes_mask], sub_notes,
        groups=groups_test[notes_mask],
    )
    print(f"[pipeline_eval] Pipeline, notes cohort only (n={notes_report['n']:,}, "
          f"excludes {int((~notes_mask).sum()):,} flagged-no-note admissions): "
          f"precision={notes_report['precision']:.3f}  recall={notes_report['recall']:.3f}")

    # Control arm (internal review, 2026-08-27): Stage 1 alone, thresholded
    # to the full system's own alert volume. Load-bearing for RQ3 -- without
    # it there is no answer to "did the cascade + audit add anything, or
    # would tightening Stage 1's threshold alone have caught as much at the
    # same alert budget?"
    control_report = _control_arm_report(
        y_test, s1_scores_raw, s1_scores, full_report_["confirmed_rate"],
        sub_test, groups=groups_test
    )
    _print_pipeline_line(
        "[pipeline_eval] Control arm (Stage 1, top-m by raw score @ matched alert rate="
        f"{control_report['target_alert_rate']:.1%}, realised="
        f"{control_report['realised_alert_rate']:.1%}, "
        f"n={control_report['realised_alert_count']:,}): ",
        control_report,
    )

    # Conditional-triggering post-hoc analysis: what discordant-
    # only Stage 3 triggering would have cost/saved, computed from the real
    # blanket run -- does not change how the blanket run itself was targeted.
    conditional_report = _conditional_triggering_report(
        model_dir, hadm_test, pipeline_pred_full, flagged, y_test, sub_test,
        groups=groups_test,
    )
    # Secondary policy (N4): withdraw an alert only when decision_model AND
    # decision_rule both say override. Stricter than the primary chain, with
    # its own volume-matched control arm.
    both_agree_report = _both_agree_report(
        model_dir, hadm_test, pipeline_pred_full, flagged, y_test, sub_test,
        s1_scores_raw=s1_scores_raw, s1_scores=s1_scores, groups=groups_test,
    )
    _print_stage3_policy_reports(conditional_report, both_agree_report)

    report = {
        "note": (
            "Stage 1 test partition used for all three stages. Stage 2 scores "
            "come from stage2_results.csv — patients in Stage 1's test "
            "partition are out-of-sample for Stage 2. 'pipeline.full_cohort' "
            "is the primary, deployable number (100% of test admissions; "
            "flagged-no-note patients fall back to the Stage 1 flag per the "
            "C9 fix, 2026-08-25). 'pipeline.notes_cohort' excludes "
            "flagged-no-note admissions and must always be reported alongside "
            "full_cohort, never alone. The final prediction is Stage 3's "
            "uphold/override decision wherever a batch Stage 3 run covers the "
            "admission (see 'stage3' below for coverage); Stage 2's age-band "
            "decision is used only where the auditor gives no usable decision "
            "(abstention, invalid answer, input not prepared). "
            "'pipeline.control_arm_stage1_matched' is Stage 1 alone at the "
            "same alert volume as the full system — the single comparison "
            "that determines whether the cascade earns its complexity; "
            "report it alongside full_cohort every time, never omit it. "
            "'pipeline.conditional_triggering' is a post-hoc analysis (not a "
            "different execution mode -- the real batch run always audits "
            "every flagged+noted admission) of what discordant-only Stage 3 "
            "triggering would have cost/saved; null until a batch Stage 3 "
            "run exists."
        ),
        "stage1": s1_report,
        "stage2": s2_report,
        "stage3": s3_info,
        "pipeline": {
            "full_cohort": full_report_,
            "notes_cohort": notes_report,
            "control_arm_stage1_matched": control_report,
            "conditional_triggering": conditional_report,
            "secondary_both_agree": both_agree_report,
        },
    }
    _print_band_table(s1_report, s2_report, full_report_)

    out_path = model_dir / "pipeline_evaluation.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"[pipeline_eval] Saved -> {out_path}")
    return report


def _print_band_table(s1: dict, s2: dict, pipe: dict) -> None:
    """Print a per-age-band comparison table."""
    print("\n  Age band  │ S1 AUROC │ S1 Rec │ S2 AUROC │ S2 Prec │ Pipe F1")
    print("  " + "─" * 64)
    s1_bands = s1.get("by_age_band", {})
    s2_bands = s2.get("by_age_band", {}) if s2.get("available") else {}
    pi_bands = pipe.get("by_age_band", {})
    for band in sorted(s1_bands.keys(), key=str):
        s1b = s1_bands[band]
        s2b = s2_bands.get(band, {})
        pib = pi_bands.get(band, {})
        s1_auroc = f"{s1b.get('auroc', 0):.3f}" if s1b.get("auroc") else "  n/a"
        s2_auroc = f"{s2b.get('auroc', 0):.3f}" if s2b.get("auroc") else "  n/a"
        print(
            f"  {band:<9} │  {s1_auroc}  │  {s1b.get('recall', 0):.3f} "
            f"│   {s2_auroc} │  {s2b.get('precision', 0):.3f}  │  {pib.get('f1', 0):.3f}"
        )


def main() -> None:
    """CLI entry point for end-to-end pipeline evaluation."""
    cfg = load_config()
    evaluate_pipeline(cfg)


if __name__ == "__main__":
    main()
