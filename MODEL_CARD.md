# Model Card — Readmission Prediction Pipeline

> Stage 1 numbers are from the final September 2026 retrain, Stage 2 numbers
> from the September 2026 retrain with the November 2026 recalibration.
> Stage 3 numbers are from the final full audit of all 9,899
> flagged admissions with a discharge summary (rerun of 21 Nov 2026). Design
> rationale: `docs/ARCHITECTURE.md`.

## Model Details

- **Stage 1:** XGBoost on structured EHR features (logistic regression and HistGradientBoosting are supported in code but were not trained); isotonic-calibrated (since 2026-08-26); capacity-constrained operating point (primary, since 2026-08-25) with recall-floor kept as a secondary comparison table. Two label variants exist in the feature matrix, `readmission_30d` (all-cause) and `readmission_30d_unplanned` (excludes outcome admissions with a planned `admission_type`; added 2026-08-26) — **the model's actual target is `readmission_30d_unplanned`** as of 2026-09-05 (`MODEL_TARGET_COL` in `src/schemas.py`), matching this project's stated scope; every model trained before that date, including the original artifact, silently used all-cause instead
- **Stage 2:** Fine-tuned Clinical-Longformer (`yikuan8/Clinical-Longformer`), note-only (no structured features) — 4096-token context (raised from 2048 on 2026-08-25), trained on real MIMIC-IV-Note discharge summaries; produces an independent, note-based risk estimate, not a gate on Stage 1's flag. A jointly-trained structured+note "FusionLongformer" variant was built and dropped on 2026-08-26 without ever completing a training run — see `docs/ARCHITECTURE.md` §2.
- **Stage 3:** Independent LLM audit via HF `transformers.generate()` + `lm-format-enforcer` (`google/medgemma-27b-text-it`, temperature=0, switched from Ollama/phi4-mini 2026-09-10 once the batch run moved to cluster GPU hardware, then from vLLM 2026-09-15 after KISSKI's CUDA 12.8 driver ceiling proved incompatible with vLLM's kernel stack) — reaches its own uphold/override decision rather than explaining a decision Stage 2 already made
- **Developed by:** Nova SBE thesis team (M.Sc. Business Analytics)
- **Model type:** Three-stage LLM-auditing classification pipeline
- **Language:** English (clinical notes)
- **Total compute:** 335.99 GPU-hours across 57 jobs (all project users, all jobs since 1 Jan 2026) [sacct, measured 2026-11-22]. Split: **221.37 h up to 4 Nov** and **114.62 h since** (Stage 2 recalibration 3.44 h, the final Stage 3 run 104.84 h in four jobs, validation 6.34 h). By job state: completed 134.05 h, timeout 180.04 h (planned segment ends of long runs), failed 9.60 h, cancelled 12.30 h. The 221.37 h to 4 Nov breaks down (old run) as: old Stage 3 batch 136.29 h, Stage 2 training, calibration and scoring incl. failed attempts 43.66 h, Stage 1 tuning 26.74 h, old validation controls 7.63 h, Stage 3 dev/smoke 6.21 h, other 0.83 h.

## Intended Use

- **Primary use:** Predict unplanned 30-day hospital readmissions from MIMIC-IV data
- **Primary users:** Clinical decision support research
- **Out of scope:** Direct clinical deployment without further validation

## Training Data

- MIMIC-IV v3.1 (structured tables) — credentialed access via PhysioNet
- MIMIC-IV-Note v2.2 (discharge summaries) — credentialed access via PhysioNet
- Population: Adult patients (age >= 18). In-hospital deaths and elective *index* admissions are excluded from the cohort; and a *next* admission that is elective or same-day surgical counts as a **planned return, not an unplanned readmission** — the model's target is `readmission_30d_unplanned` (`src/data/features.py`: cohort filter at `exclude_in_hospital_death`/`exclude_elective`, label at `compute_readmission_label`)
- Cohort and partition sizes (admissions / patients):
  - Full cohort: 521,191 admissions, 216,395 patients. With a discharge summary: 313,740 admissions, 140,340 patients. Without a summary: 207,451 admissions, 116,660 patients. The two patient counts overlap — 40,605 patients have admissions both with and without a summary — so they sum to more than the 216,395 cohort patients.
  - Training partition: 416,949 admissions, 173,159 patients. Held-out test partition: 104,242 admissions, 43,236 patients; no patient is in both. Test admissions with a summary: 62,759 admissions, 27,996 patients.
  - Patient counts were counted on the KISSKI cluster on 8 Dec 2026; counts only, not in a committed JSON.

## Metrics

### Stage 1 — XGBoost on structured MIMIC-IV 3.1 (full mode, n=521,191, held-out test set, target=unplanned readmission)

Held-out test set: n=104,242, base rate 19.0%. Primary operating point is
capacity-constrained (top 15% by score), not a recall floor — see
`docs/ARCHITECTURE.md` §5 for why. Recall-floor rows kept below as the
secondary, literature-comparable view.

| Metric | Value |
|--------|-------|
| AUROC | 0.7215 [0.7147, 0.7293] (95% CI, patient-level bootstrap) |
| AUPRC | 0.3965 [0.3735, 0.4252] (95% CI) |
| Brier score | 0.1370 |
| Recall @ thr=0.3235 (capacity=15%) | 0.352 [0.3343, 0.3735] |
| Precision @ thr=0.3235 | 0.431 [0.4156, 0.4494] |
| Specificity @ thr=0.3235 | 0.891 |
| F2 @ thr=0.3235 | 0.366 |
| TP / FP / TN / FN | 6,989 / 9,223 / 75,186 / 12,844 |

Capacity trade-off: K=5% → precision=0.566, recall=0.149, lift=2.97x.
K=10% → precision=0.472, recall=0.267, lift=2.48x. K=20% → precision=0.401,
recall=0.423, lift=2.11x.

Recall-floor, secondary (for comparability with prior literature):
recall≥0.80 → precision=0.268 @ thr=0.1359. recall≥0.85 → precision=0.247 @
thr=0.1175. recall≥0.90 → precision=0.233 @ thr=0.1021.

Subgroup AUROC (fairness): Female=0.718 (n=54,512, pos_rate=17.7%),
Male=0.724 (n=49,730, pos_rate=20.5%) — near-equal. Age: 18–40=0.750,
41–55=0.737, 56–70=0.728, **70+=0.665** — elderly patients are
meaningfully harder to predict, and their recall at the primary operating
point is only 19.0% vs. 37.6–44.7% for the other three bands. This is the
documented "v1 recall gap" that Stage 2's age-group oversampling exists to
address — see `config.yaml`'s `stage2.age_group_train_targets` comment.

The isotonic calibrator has **47 distinct output levels at or above the
0.3235 flag threshold** [`np.unique(IsotonicRegression.y_thresholds_) >=
0.3235` on the calibrator in `models/stage1_xgboost.joblib`]. It is **not** a
47-value step function, though: scikit-learn's `IsotonicRegression`
interpolates linearly between those levels (`out_of_bounds="clip"`), so the
calibrated scores at or above 0.3235 actually take **~51 distinct values on
the out-of-fold training predictions** [recomputed with
`src.model.cv.oof_predict` using the stored params/seed and 5-fold grouped CV
(the final model's `cv_folds` in full mode) then `fit_isotonic_calibrator` —
approximate CPU reproduction (the original folds trained on cuda)] and
**58 distinct values on the held-out test
partition** [`apply_calibration` over `artifact["test_idx"]`]. The scores are
nonetheless heavily tied: on the test partition the **largest group of
flagged admissions sharing a single calibrated score is 2,535** (all at
0.3459) [`value_counts()` on the flagged calibrated scores]. This heavy tying
is why Stage 3's discordance ranking uses the raw (uncalibrated) score
instead. The model was trained with early stopping:
**best_iteration 1,386 (zero-indexed) of 1,437 boosted rounds, i.e. 1,387
trees used for prediction** [`models/stage1_xgboost.joblib`:
`estimator.best_iteration` and `get_booster().num_boosted_rounds()`].

### Stage 2 — Clinical-Longformer (real retrain, completed 2026-09-09/10, target=unplanned readmission)

Trained on 141,767 age-stratified notes (real per-band availability came in
lower than the config's targets across the board — every positive-label
cell hit the "use all available" fallback; see `config.yaml`'s
`age_group_train_targets` comment).
`EarlyStoppingCallback` (patience=3) stopped training at ~1.02 of the
configured 10 epochs once validation AUPRC peaked — Val AUPRC=0.372,
AUROC=0.704. A calibration-staleness bug (reused a pre-existing calibration
file without checking it matched this model) was found and fixed before
scoring; numbers below are post-fix.

**Test-set evaluation (notes cohort, n=9,899 Stage 1-flagged-with-note admissions):**

| Metric | Value |
|--------|-------|
| AUROC | 0.622 |
| AUPRC | 0.538 |
| Recall | 0.987 |
| Precision | 0.434 |
| F2 | 0.786 |
| ECE | 0.0835 |

Per-age-group:

| Band | N | AUROC | Recall | Precision | F2 | ECE |
|------|---|-------|--------|-----------|-----|-----|
| 18-40 | 1,570 | 0.626 | 0.979 | 0.502 | 0.823 | 0.1088 |
| 41-55 | 2,836 | 0.617 | 0.984 | 0.432 | 0.784 | 0.0685 |
| 56-70 | 3,514 | 0.632 | 0.993 | 0.430 | 0.786 | 0.0826 |
| 70+   | 1,979 | 0.581 | 0.987 | 0.390 | 0.756 | 0.0901 |

Fairness gaps: recall gap 0.013 (worst: 18-40), precision gap 0.112 (worst:
70+), AUROC gap 0.051. 70+ remains the hardest band for Stage 2 too, though
the recall gap specifically is small — the age-group oversampling fix
appears to have helped recall parity even though precision/AUROC gaps
remain, worth digging into further for the fairness discussion. (Per-band
ECE is on the 9,899 flagged admissions; the separate Stage 2 acceptance
check reports an ECE of 0.007 on all 62,759 test admissions with a summary,
`stage2_acceptance_check.json`.)

**Training config:**

| Parameter | Value |
|-----------|-------|
| Training notes | 141,767 (real availability; see note above) |
| GPU | NVIDIA A100-SXM4-80GB (GWDG KISSKI) |
| Precision | bf16 |
| Batch size | 8 (effective 16 with grad. accum. ×2) |
| Gradient checkpointing | disabled (80 GB VRAM sufficient) |
| Sequence length | 4096 tokens (raised from 2048 on 2026-08-25) |

**Realised training sample** [`results/stage2_training_log_excerpt.txt`]:
141,767 summaries, 20.5% readmitted. Per age band: 18-40 24,407 (19.0%),
41-55 33,685 (20.4%), 56-70 46,402 (20.2%), 70+ 37,273 (22.0%). Six age×label
cells fell short of their configured target counts: all four readmitted cells
by 41-42%, 41-55_0 by 8%, and 56-70_0 by 6%. Cause: the targets were derived
from the whole Stage 1 training partition,
but sampling draws only from the 60% fine-tuning split, so the intended
28.6–32.6% readmitted share was never reachable and the realised share is
20.5%.

**Validation set**: 49,855 summaries [`results/stage2_training_log_excerpt.txt`].
**Class weight**: 3.88 — the negative:positive ratio
[`results/stage2_training_log_excerpt.txt`: `neg=1.0 pos=3.88`; also
re-derives from the 20.5% readmitted share: (1 − 0.205) / 0.205 = 3.88].
**Optimiser** `adamw_torch`, **LR schedule** `linear` (lr 1e-5, warmup_ratio
0.1) [`models/stage2_longformer_best/training_args.bin`: `optim`,
`lr_scheduler_type`].

**Compute**: final run ~15.7 h; ~44 GPU-hours including failed runs
(43.66 h) [sacct AllocTRES, computed 2026-11-04].

### RQ1 — Do the structured and note-based models disagree on individual alerts?

RQ1 asks, beyond average discrimination, **to what extent the structured
and note-based models disagree on individual flagged admissions, and
whether that disagreement identifies alerts more likely to be false.**

**Background — average discrimination.** `compare_stages.py` scores Stage 1
and Stage 2 **independently, on the identical 62,759-admission notes-covered
population** (neither model gates or feeds the other):

| Model | AUROC |
|-------|-------|
| Stage 1 (structured) | 0.7093 |
| Stage 2 (notes-only) | 0.7102 |
| Difference (Stage 2 − Stage 1) | +0.0009 [−0.0040, +0.0056] (95% CI) |

The CI straddles zero: on average, the discharge note alone carries no more
(and no less) predictive signal than the structured record alone.

**Disagreement on individuals.** The average is of limited interest for an
auditor; what matters is whether the note points the other way for
particular patients, and whether those are disproportionately false alerts.
Among the 9,661 flagged admissions with a summary and an audit decision (238
without one are excluded), Stage 1's alerts are correct
less often where the two models disagree: the share of correct Stage 1
alerts is 0.412 on discordant admissions (n=5,144) versus 0.445 on
concordant admissions (n=4,517) (`discordance_subgroup_evaluation.json`).
Alerts on which the two models disagree are false slightly more often
(58.8% vs. 55.5%); the two confidence intervals overlap slightly. A
sensitivity sweep of the ±20 pp discordance threshold
(10/15/20/25/30 pp) is in `discordance_sensitivity.json`; at ±20 pp, 46.8%
of flagged admissions are concordant, 26.4% note-mitigated and 26.8%
note-amplified.

### Selection bias: does the notes-covered population look like the excluded one?

`scripts/analyze_selection_bias.py` (2026-10-26) compares baseline
characteristics between Stage 1's test-partition admissions that have a
discharge note (the population on which RQ1, RQ2 and the auditor's effect in RQ3 are evaluated) and those that
don't, using `has_discharge_note` (computed directly against the real
MIMIC-IV-Note file, not inferred). **They are clinically distinct
populations.** Of 104,242 test admissions, 60.2% (n=62,759) have a note,
39.8% (n=41,483) don't. The notes-covered group is older (59.7 vs. 52.1),
sicker (Charlson comorbidity index 2.24 vs. 1.43), far more often an
emergency admission (SMD=0.73 — the largest gap of any feature checked by
a wide margin), and more often discharged to a facility. Standardized
mean differences (Austin 2009; |SMD| ≥ 0.1 flags a meaningfully
imbalanced covariate, independent of sample size) exceed that threshold
on 8 of 12 baseline characteristics checked.

**The readmission outcome rate itself, however, is nearly balanced**
(19.8% covered vs. 17.8% excluded, SMD=0.053 — below the imbalance flag).
So the skew is real and worth disclosing as scope — RQ1, RQ2 and the
auditor's effect in RQ3 concern an older, sicker, more acutely-admitted
population, not all admissions equally — but it is not an outcome-rate
confound driving those results themselves.

### Stage 1+2+3 — Combined pipeline (real RQ3 result, rerun merged 2026-11-21)

All 9,899 flagged+noted admissions audited by Stage 3
(`google/medgemma-27b-text-it`, temperature=0). Of those, Stage 3 returned a
usable uphold/override decision on 9,661 (59.6% coverage of all flagged
admissions); 219 returned `insufficient_evidence`, 19 were LLM annotation
failures, and 0 were preparation failures — the 238 non-decisions fall back to
Stage 2's threshold per the documented fallback chain. 95% CIs are
patient-clustered bootstrap (1000 resamples). Numbers below are the
2026-11-21 rerun; the superseded 2026-10-06 run's headline figures are kept,
labelled old, in "Changes between the old run and the rerun".

| Metric | Value |
|--------|-------|
| Stage 1 alone (test n=104,242) | AUROC=0.7215, recall=0.352, precision=0.431 |
| Stage 2 alone (flagged+noted, n=9,899, 61.1% of flagged have a note) | AUROC=0.622, recall=0.987, precision=0.434 |
| Pipeline, full cohort (n=104,242; flagged admissions without a summary keep their Stage 1 alert) | precision=0.439 [0.423, 0.459], recall=0.324 [0.305, 0.345], F1=0.373, F2=0.342 |
| Pipeline, notes cohort only (n=97,929) | precision=0.441, recall=0.215 |
| Control arm (Stage 1 alone @ matched 14.0% alert rate, 14,638 alerts) | precision=0.444 [0.427, 0.463], recall=0.328 [0.309, 0.349], F1=0.377, F2=0.346 |
| Conditional triggering (discordant-only, post-hoc; 5,268/9,899 LLM calls, 4,631 saved) | precision=0.437 [0.422, 0.456], recall=0.336 [0.317, 0.356], F1=0.380, F2=0.352 |
| Secondary policy (withdraw only if decision_model AND decision_rule both override; 545 alerts withdrawn) | precision=0.432 [0.416, 0.451], recall=0.341 [0.322, 0.362]; its matched control precision=0.436 [0.420, 0.454], recall=0.344 [0.326, 0.365] |

**Headline RQ3 result: at matched alert volume, adding the full three-stage
cascade does not improve screening over Stage 1 alone — its precision is
lower.** The proper test is the patient-level **paired** bootstrap of the
pipeline-minus-control difference (`compare_pipeline_control_paired.py` →
`models/pipeline_paired_differences.json`; same 1000-resample, seed-42,
patient-cluster scheme as the rest of the project). It gives, for the full
pipeline minus its matched control (14,638 alerts):

- **Precision difference −0.0048, 95% CI [−0.0085, −0.0015]** — the interval
  excludes zero, so the cascade's precision is lower than Stage 1 alone (by
  about half a percentage point).
- **Recall difference −0.0035, 95% CI [−0.0076, +0.0003]** — the interval
  includes zero.

So at matched volume the cascade's precision is lower and its recall difference
is within interval noise. (The paired CI is tighter than the two independent
CIs in the table above, which overlap, and is the one to read for the
difference.) Applying Stage 3 to every flagged admission buys no screening gain
over simply tightening Stage 1's threshold to the same alert budget. The
secondary both-override policy is likewise below its own matched control on both
precision (Δ −0.0031, CI [−0.0051, −0.0010], excludes zero) and recall
(Δ −0.0025, CI [−0.0050, −0.0002], excludes zero); the conditional
discordant-only policy's differences both include zero (precision Δ −0.0026, CI
[−0.0055, +0.0001]; recall Δ −0.0020, CI [−0.0049, +0.0008]).

The **conditional-triggering** analysis (`scripts/analyze_discordance_subgroups.py`)
re-scores the same completed run under a different rule: a CONCORDANT
admission (Stage 1 and Stage 2 agree) is treated as if Stage 3 had never
been called — Stage 1's flag simply stands — while a DISCORDANT admission
keeps its real Stage 3 decision. This is not a different execution mode
(the real batch run always audits everyone; this is a post-hoc re-filter
of its output), run this way deliberately so Stage 3's actual decisions on
concordant cases were available to check, not just assumed useless. Under
this rule, recall improves versus the blanket pipeline while precision is
essentially unchanged (0.437/0.336 vs. 0.439/0.324) using 4,631 fewer LLM
calls (47% reduction) — i.e. leaving concordant alerts alone recovers some of
the recall the blanket audit gives up, at no precision cost.

**This full-cohort comparison only varies treatment on the concordant
group — it does not, by itself, show Stage 3 adds value on discordant
cases**, since the discordant group's treatment (Stage 3's real decision)
is identical in both the blanket and conditional numbers above. A direct
follow-up test — Stage 3's real decision vs. "Stage 1's flag stands,"
computed *within each subgroup separately* — gives the fuller, more honest
picture (95% CIs, patient-clustered bootstrap):

| Subgroup | Policy | Precision | Recall | F2 |
|---|---|---|---|---|
| Concordant (n=4,517) | Stage 1 alone | 0.445 [0.425, 0.466] | 1.000 | 0.800 |
| | Stage 3's decision | 0.453 [0.430, 0.476] | 0.888 [0.870, 0.905] | **0.745** |
| Discordant (n=5,144) | Stage 1 alone | 0.412 [0.395, 0.428] | 1.000 | 0.778 |
| | Stage 3's decision | 0.430 [0.413, 0.448] | 0.844 [0.826, 0.862] | **0.708** |

By F2 (β=2, which treats recall as twice as important as precision),
**Stage 3 still makes things
worse in both subgroups, but the drop is much smaller than in the old run
and is now larger on discordant cases (−0.070) than concordant (−0.056)** —
recall falls further there (16 points vs. 11 points) and F2 punishes that
hard. Stage 3 does buy a small precision gain on discordant cases (+1.9pp)
and a smaller one on concordant cases (+0.8pp) — but neither comes close to
compensating for the recall it gives up, in either subgroup. (In the old
run Stage 3 overrode far more aggressively; the rerun's bug fixes and the
tighter `planned_return` definition leave more alerts standing, so both the
recall loss and the F2 drop shrank.)

**The correct, complete statement**: Stage 3's overrides trade recall for
only a small precision gain almost everywhere they're applied. That trade
is bad on concordant cases (just +0.8pp precision for an 11-point recall
loss) and still a bad trade — a smaller, partially-compensated one — on
discordant cases (+1.9pp precision for a 16-point recall loss). The earlier framing ("auditing concordant cases is where
the harm concentrates") is not wrong about concordant cases being the
clean win from removing Stage 3, but it should not be read as "Stage 3
helps on discordant cases" — the subgroup analysis above directly tests
that claim and finds it doesn't hold on F2. See `models/
discordance_subgroup_evaluation.json` for the full numbers.

## Stage 3 — Independent LLM Audit (MedGemma-27B via HF transformers + lm-format-enforcer)

Rewritten 2026-08-25, extended 2026-08-28. Switched serving from
Ollama/phi4-mini to `google/medgemma-27b-text-it` on 2026-09-10, once the
batch run moved to cluster GPU hardware, first via vLLM (its
guided/structured decoding preserved the schema-constrained JSON
generation Ollama's `format=` provided), then to plain HF
`transformers.generate()` + `lm-format-enforcer`'s
`prefix_allowed_tokens_fn` on 2026-09-15 — same schema-constrained-JSON
guarantee, different serving mechanism — after KISSKI's CUDA 12.8 driver
ceiling proved structurally incompatible with vLLM's flashinfer/CUTLASS
kernels regardless of vLLM/torch version. MedGemma was the only candidate with
a reported evaluation on a MIMIC-IV-based benchmark (AgentClinic-MIMIC-IV, a
diagnostic task); see `config.yaml`'s `stage3.model_name` comment for the full model comparison
and license check. Available both on-demand (one patient per call, via the
API) and in batch (`src/stage3/batch.py`, every Stage 1-flagged,
note-covered admission) — the full batch run (rerun merged 2026-11-21)
covered all 9,899 flagged+noted admissions. For each patient, the model receives:
- Stage 1's score + top-k SHAP-ranked structured risk factors
- Stage 2's independently-derived, note-based score
- A quantitatively pre-computed discordance mode (never chosen by the LLM)
- The discharge note itself: shown in full up to 20,000 characters; a longer
  note is shown as its first 12,000 and last 8,000 characters with the middle
  omitted (`src/stage3/_notecap.py`) — not a 5-sentence attention summary. 795
  of the audited summaries (8.0%) exceeded the cap (`stage3_run_summary.json`).
- The five sentences Stage 2 attended to most (a labelled auxiliary hint, not
  an explanation of Stage 2's score)

The model reaches its **own** independent decision — it is not asked to
narrate or classify a decision Stage 2 already made.

**Output per patient:**

| Field | Description |
|-------|-------------|
| `mitigating_grounds`, `aggravating_grounds` | Two-sided grounds the model extracted from the note, each with its own verified quote |
| `decision_model` | `uphold` / `override` / `insufficient_evidence` — the model's own judgment |
| `decision_rule` | The same three-way decision, recomputed deterministically in code from the extracted grounds *restricted to quote-verified entries only* — a consistency check, not a second model opinion, and not driven by evidence that didn't check out |
| `all_quotes_verified` | True only if every extracted ground's quote was found verbatim in the note |
| `planned_return` | Independent yes/no/not_stated field on whether the note documents a scheduled return |
| `clinical_justification` | 2-4 sentence justification citing note content |
| `r1`, `r2`, `displacement`, `discordance_mode` | Quantitative context (percentile ranks + mode), computed before the LLM call |
| `note_truncated`, `model_name` | Logged per row for truncation analysis and provenance |

**Grounds taxonomy** (fixed list; a ground outside it, or with an empty
quote, is a parse failure, not a new category):
- *Mitigating:* `palliative_intent` · `planned_return` ·
  `structured_driver_contradicted`
- *Aggravating:* `lives_alone_no_support` · `no_followup_arranged` ·
  `functional_dependence` · `cognitive_impairment` · `nonadherence_risk` ·
  `unstable_at_discharge`

**`strong_discharge_support`** (2026-09-27) is a fourth mitigating ground,
but is NOT directly citable by the model like the others above — a
50-admission development run found the model citing it on 47/50 patients
(94%) on weak single-criterion evidence (including once on the bare
`Discharge Disposition: Extended Care` field, a pattern an explicit
negative example in the prompt already excluded), i.e. a prose "ALL THREE,
not just one" instruction didn't reliably stop the model treating one weak
signal as sufficient. Instead the model extracts three atomic quotes
independently (`followup_plan_quote`, `named_caregiver_quote`,
`clinically_stable_quote`), and code (`_extract_discharge_support_ground`)
credits `strong_discharge_support` only when all three are present and
individually verified against the note — the same fix pattern as
`decision_rule`: never trust the model with compound AND logic it can get
wrong.

**Discordance mode** is computed from percentile-rank displacement of
stage1_score vs. stage2_score within the flagged+noted cohort — not raw
score subtraction, which was tried and rejected as fragile to unequal
calibration between the two model families (see `docs/ARCHITECTURE.md`).

**Research contribution:** No prior work in the literature review's
49-study systematic search uses an LLM as an independent auditor of another
model's output (as opposed to predictor, feature extractor, or explainer of
its own prediction). `src/stage3/batch.py:run_batch_audit` produced Stage 3
decisions across every Stage 1-flagged, note-covered admission (rerun
merged 2026-11-21, 9,899/9,899, 19 LLM annotation failures = 0.19%, plus
219 `insufficient_evidence`) — see "Stage 1+2+3 — Combined pipeline" above
for the real RQ3 result this made possible.

### Does Stage 3's `planned_return` agree with the structured-data proxy?

`scripts/analyze_planned_return_crosscheck.py` compares Stage 3's
note-derived `planned_return` field against the structured,
`admission_type`-based "unplanned" proxy (`readmission_30d_unplanned`),
restricted to Stage-3-audited patients who were actually readmitted
within 30 days (n=4,402 in the rerun — the only population where "was the
readmission planned" has a structured answer at all).

**The finding is still not reassuring, but for a different reason than
before.** In the rerun the tighter `planned_return` definition brings
Stage 3's "planned" rate almost exactly onto the structured proxy's —
4.2% (LLM) vs. 4.2% (structured) — so the LLM is no longer over-calling
"planned" the way it did in the old run (see "Changes between the old run
and the rerun"). But raw agreement is 93.4%, which still sits *below* the
95.8% a trivial "always predict
unplanned" baseline achieves. The matched marginal rates mask substantial
two-way disagreement on *which* admissions are planned: of the 186
structured-planned readmissions Stage 3 catches only 40, and it adds 144
"planned" calls where the structured proxy says unplanned. Both signals
have known, disclosed limitations (the structured proxy only catches
planned returns visible in `admission_type`; Stage 3's answer could in
principle be catching real scheduled returns the structured proxy misses),
so this is reported as an open, unresolved discrepancy between the two
signals, not evidence that either one is simply wrong. See
`models/planned_return_crosscheck.json`.

### RQ2 — Auditor design, and whether it behaves as intended

RQ2 asks **how an LLM auditor can be designed to meet core requirements of
clinical deployment** — local processing of patient data, reproducible
decisions, verifiable evidence, and the option to abstain — and then checks,
from the full run and from validation controls, whether it does so.

**Decision profile (full run, `models/stage3_run_summary.json`).** Of the
9,899 audited admissions: **8,095 uphold, 1,566 override, 219
`insufficient_evidence`** (abstentions), 19 invalid answers, and 0
preparation failures. The model's own decision matched the code-recomputed
rule-based decision on **88.5%** of the 9,661 decided admissions, and
**93.1%** of decided admissions had every cited quote verified against the
note. 795 audited notes (8.0%) were shown head+tail-truncated. Of the 9,899
raw answers, 11 were unparseable and 2 had a field out of the
schema-enforced order (`named_caregiver_quote`, `planned_return`); 7
generation batches hit CUDA out-of-memory and were retried one admission at
a time.

The 19 invalid answers break down as: 2 cut off at the token limit before the
decision, 9 complete but not readable as JSON, and 8 readable but citing a
ground with an empty quote. None of the 19 belonged to the 28 admissions of
the 7 out-of-memory batches regenerated one at a time, and all 19 fall back to
Stage 2's age-band decision. The 2 raw answers with a field out of schema
order are not invalid — parsing ignores field order. The 9 unreadable answers
all broke on a discharge-support quote field (4 `followup_plan_quote`, 5
`clinically_stable_quote`): 8 contained a raw line break or tab inside a quote
string, which strict JSON parsing rejects ("Invalid control character"), and 1
had a missing comma.

> **Data-handling note (MIMIC-IV-Note DUA).**
> `stage3_validation_controls_summary.json` is committed **without** any
> `sample_hadm_ids` — no admission identifiers appear in any git-tracked file.
> The 30 sample identifiers that an earlier committed copy carried were removed,
> and the git history was rewritten on 22 Nov 2026 to purge them from all past
> commits. Run
> `python -m scripts.check_results_no_identifiers <file>` before committing any
> result file; the guard rejects a file while identifiers are present.

**Validation controls (n=150, `stage3_validation_controls_summary.json`).**
Whether the auditor genuinely relies on its inputs was tested with **a
reference arm and three control arms on a fixed random sample of 150
admissions**, all run through the
same batched procedure (batches of four, in sample order) as the full audit:

- **Reference arm** (unchanged inputs): agrees with the main run on **145 of
  150 decisions (96.7%)** — the small gap is the expected effect of the sample
  being batched differently from the full run (a known bf16 batching effect).
- **Repeated reference arm** (the same inputs a second time): **100% agreement**
  on both `decision_model` and `decision_rule` — identical inputs yield
  identical decisions, as temperature-0 greedy decoding should.
- **Note-withheld arm** (summary and attention sentences removed): the auditor
  returned `insufficient_evidence` on **150 of 150** admissions — it abstains
  rather than guess, versus the reference arm's 125 uphold / 21 override / 4
  insufficient (2.7% agreement, which is the intended result: a decision cannot
  survive without the note).
- **Stage-2-withheld arm** (Stage 2 score and disagreement block removed):
  **89.3% agreement** with the reference arm; removing Stage 2's evidence shifts
  the auditor toward uphold (125→139 uphold, 21→10 override, 4→1 insufficient),
  so Stage 2's score measurably influences the audit without dominating it.

The **acceptance arm test** (first 8 admissions, original batch grouping)
**passed 8/8**. The **batch-size check** (first 20 admissions re-audited one at
a time vs. the main run, `batch_size_comparison.json`) found **decision_model
100%, decision_rule 100%, grounds 65%** agreement — batching leaves the
decisions unchanged but moves which grounds are extracted on about a third of
admissions.

The 145/150 (96.7%) reference-arm-vs-main-run figure and the 8/8 acceptance
test come from the per-admission control CSVs and the validation log on the
cluster (not committed, for data protection) and are not in a committed JSON
(see `results/README.md`).

**Taken together:** the auditor demonstrably reads the note (it abstains 150/150
without it), demonstrably uses Stage 2's evidence (removing it flips ~11% of
decisions), and is reproducible (100% on repeated inputs; decisions stable
across batch size). Stage 3 behaves as designed — and the RQ3 finding above
stands on the full run regardless: the cascade does not improve on Stage 1
alone at matched alert volume.

## Changes between the old run and the rerun

The Stage 3 batch was re-run after a code review. The changes split into two
kinds. Bug fixes correct a defect — the old number was wrong, and the rerun's
is right. Changes made after the first run alter a judgement call that was
defensible either way — the old run was not wrong, but these definitions were
settled after the first run and fixed before the final rerun, so the rerun's
numbers are not directly comparable to the old run's on those two axes.

**Bug fixes** (the old output was incorrect):

- SHAP contributions are now extracted with `iteration_range` matched to the
  model's `best_iteration`, so the structured risk factors shown to the
  auditor come from the same trees early stopping actually kept.
- The feature row handed to the auditor is now asserted to match the Stage 1
  raw score it was computed from (`_assert_feature_row_matches_score`),
  catching any row/score misalignment before generation.
- Truncation detection and stop-token handling moved to a shared `_stopping`
  module and are applied consistently, so a truncated generation is no longer
  silently scored as a complete one.
- Missing `days_since_last_discharge` now renders as "no prior admission"
  rather than "not recorded", so the auditor no longer reads an absent prior
  admission as missing data.
- In the old run the cluster environment had no `shap` package, so SHAP
  extraction fell back to global gain importances (the same five features for
  every patient, with no direction). The rerun computes per-patient
  contributions with XGBoost's native `pred_contribs` (exact Tree SHAP),
  without the `shap` package.

**Changes made after the first run** (fixed before the final rerun; the old
run was defensible, but its numbers on these axes are not comparable):

- `planned_return` was redefined to require a specific, scheduled inpatient
  admission within 30 days (e.g. an elective chemotherapy cycle or a staged
  operation with a date or concrete plan). Outpatient dialysis, outpatient
  infusions, clinic appointments and lab checks no longer count as planned
  returns. The old run used a broader reading, so its `planned_return` rate
  is not comparable to the rerun's.
- A secondary alert-withdrawal policy was added to the RQ3 reporting: an
  alert is withdrawn only when the model's own decision **and** the
  rule-recomputed decision both say `override`, with its own alert-volume-
  matched Stage 1 control arm. The primary single-chain policy is unchanged;
  this is an additional, more conservative report alongside it, not a
  replacement.

**Old-run headline figures (2026-10-06, superseded — kept only here).** The
sections above now carry the 2026-11-21 rerun numbers; the old run's headline
figures are recorded here for the record and must not be quoted as current:

- Full-cohort pipeline: precision 0.435 [0.417, 0.457], recall 0.295 [0.276,
  0.315]; control arm (targeted at the pipeline's 12.9% alert rate; realised
  13.4% because the old matching used a threshold on tied calibrated scores)
  precision 0.450 [0.433,
  0.469], recall 0.316 [0.298, 0.338]. The old run showed a clear recall gap
  (control lower bound 0.298 above the pipeline point 0.295); the rerun's CIs
  overlap and that gap is gone.
- Subgroup F2 drop under Stage 3: concordant −0.130, discordant −0.168 (old)
  → −0.056 / −0.070 (rerun) — the rerun overrides less aggressively.
- `planned_return`: 19.2% LLM-planned vs 4.2% structured, raw agreement 81.7%
  (old) → 4.2% vs 4.2%, raw agreement 93.4% (rerun).
- Coverage / failures: "93 annotation failures (0.94%)" and "60.4% decided
  coverage (9,793 of 16,212 flagged)"
  (old) → 19 annotation failures (0.19%), 219 insufficient_evidence, 59.6%
  decided coverage (rerun).

**How the rerun was executed.** To fit the run inside the cluster's wall-clock
limits, the final audit was produced as one sequential `--resume` job plus
several parallel range jobs, each auditing a contiguous slice
(`--range-start`/`--range-end`) of the ordered target list, then merged into
the single canonical results file (`scripts/merge_stage3_parts.py`, main-file
precedence on any overlap). Every range boundary is a multiple of the
generation batch size, so each slice is chunked into exactly the same batched
`generate()` groups a single sequential run would have used — batch composition
is identical to one uninterrupted run. This controls the one batching effect we
know matters (bfloat16 batched generation is sensitive to which admissions
share a batch); it does **not** make the merged output bit-identical to a
single run, since generation on different GPU nodes is not guaranteed to be
bit-for-bit reproducible.

## Limitations

- Trained and evaluated on MIMIC-IV only (single US academic medical center)
- Temporal and demographic generalization not validated
- Not intended for real-time clinical use
- **Population scope.** RQ1, RQ2 and the auditor's effect in RQ3 concern
  the notes-covered subset of Stage 1's test partition (the RQ3 headline
  comparison covers the full test partition, but the auditor can only change
  decisions within this subset), which is demographically distinct
  from the excluded subset: older, sicker, and far more often an
  emergency admission (see "Selection bias" above). The readmission
  outcome rate itself is nearly balanced between the two groups, so this
  is a scope caveat on who the results generalize to, not an outcome-rate
  confound.
- **Age 70+ remains the weakest subgroup on discrimination, not just
  recall.** At its age-band thresholds Stage 2 flags 97.2% of flagged
  admissions, so its recall is 0.979–0.993 in every band; its AUROC is
  lowest for 70+ (0.581) (`stage2_evaluation.json`). Age 70+ is also the
  hardest subgroup for Stage 1 to discriminate correctly.
- **The discordance threshold (±20 percentage points) is provisional,
  not empirically validated against any ground truth before being used
  as the reporting default.** A sensitivity sweep (±10pp–±30pp) shows
  the CONCORDANT/discordant split is meaningfully sensitive to this
  choice (CONCORDANT ranges 26.1%–63.5% across the range swept) — see
  `docs/ARCHITECTURE.md` §4.
- **Stage 3's note-derived `planned_return` field agrees with the
  structured-data proxy on 93.4% of the readmitted admissions, versus 95.8%
  for a rule that calls every return unplanned**; the two agree on 40 of the
  186 returns the structured record marks as planned
  (`planned_return_crosscheck.json`). The disagreement is not resolved (see
  "planned_return" above) — both signals have known, disclosed limitations,
  and this is reported as an open discrepancy, not evidence either one is
  simply wrong.
- **The "unplanned readmission" label is a structured-data proxy**
  (based on the outcome admission's own `admission_type`), not CMS's
  full ICD-procedure/diagnosis-code-based algorithm, and does not exclude
  OBSERVATION-type stays from the readmission count — see
  `docs/ARCHITECTURE.md` §6 for the full disclosure and why this
  operationalization was still chosen.
- **A model-scale robustness check (does a larger auditor change the
  RQ3 result?) was considered and explicitly not pursued** — it would
  require a second full Stage 3 batch run, and the original run took
  136 GPU-hours, spread over about eight days. Not affordable within this
  thesis's timeline; recorded as a closed decision, not an oversight
  (`docs/ARCHITECTURE.md` §5).
- Stage 1's decision threshold (top-15% capacity) and its isotonic
  calibrator are both fit on the **same out-of-fold predictions** from the
  5-fold patient-grouped CV over the training partition; the final model's
  early stopping uses a **separate** 15% patient-grouped hold-out of the
  training partition. The threshold therefore never sees the held-out test
  set (no test leakage). The only residual risk is that the out-of-fold
  predictions come from the per-fold models, not the exact final
  full-training model that is deployed — so the chosen threshold and
  calibration are tuned on slightly different models than the one shipped.
- Truncation asymmetry between Stage 2 (4096-token window) and Stage 3
  (20,000-character cap; a longer note shown as its first 12,000 + last 8,000
  characters, middle omitted) is much smaller than in earlier designs but not
  eliminated for pathologically long notes.
- **Prompt development on test admissions.** The Stage 3 prompt was developed
  iteratively on samples of about 50 flagged admissions from the test
  partition. Their readmission outcomes were not examined systematically, but
  an influence on the prompt revisions cannot be ruled out.

## Ethical Considerations

- MIMIC-IV data is de-identified but originates from real patient encounters
- All data handling follows the PhysioNet Data Use Agreement
- Readmission prediction models may encode demographic biases present in the training data — per-age-band fairness analysis has been run (see Stage 1's subgroup AUROC/recall breakdown above and Stage 2's age-group oversampling); the documented "70+" recall gap is a real, disclosed limitation, not an unstarted analysis
