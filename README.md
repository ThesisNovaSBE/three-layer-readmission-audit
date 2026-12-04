# Second Opinion or Second Guess? A Large Language Model as Auditor of Thirty-Day Readmission Alerts

A Master's thesis project at Nova SBE (M.Sc. Business Analytics) asking
whether a language model can improve 30-day readmission screening by
reviewing the alerts of a structured model — acting as an auditor — rather
than producing a risk score of its own. Full design rationale:
**`docs/ARCHITECTURE.md`**.

## The Idea

About one in five hospital patients is readmitted within 30 days. That is
costly for hospitals and harmful for patients. Hospitals already predict
this with algorithms trained on structured data: diagnoses, labs, length
of stay. But the practical problem is rarely discrimination — it is that
most alerts at a useful threshold are false, and clinicians who get too
many of them stop paying attention (alert fatigue). The question this
project asks is whether a language model that reads the discharge note can
**improve screening by reviewing those alerts — as an auditor — rather than
producing a risk score of its own.**

This project stacks three tools the way a hospital would actually deploy
them, and benchmarks the audited pipeline against the structured screen
alone at the **same number of alerts.**

1. **Screen:** a classical ML model flags high-risk patients from
   structured data alone, at an alert volume a hospital could actually
   act on, not a research-only recall floor that flags most of everyone.
2. **Independent second opinion:** a separate language model reads only
   the discharge note, with no structured data at all, and produces its
   own risk estimate independently of the first model, never gated by
   its flag.
3. **Audit:** an instruction-tuned medical language model, run locally,
   reviews the flagged cases. It reads both scores and the note, then
   reaches its own uphold or override decision with a justification.

All real MIMIC-IV data, all real local models:
no ChatGPT or Claude anywhere in the loop. No patient data were sent to an
external service: the data were processed only on the authors' computers and
on the GWDG KISSKI cluster, consistent with the PhysioNet Data Use Agreement
governing MIMIC-IV access.

## Implementation at a Glance

**Stage 1: XGBoost (structured screen).** Trained on the 416,949-admission training partition of a cohort of 521,191 MIMIC-IV
structured admissions, flags the top-K% highest-risk admissions at a
capacity-constrained operating point (default K=15%). Recall-floor is
kept as a secondary comparison table.

**Stage 2: Clinical-Longformer, note-only (independent risk estimate).**
A fine-tuned `yikuan8/Clinical-Longformer` (4096-token window) reads only
the discharge summary, using no structured features, and
produces an independent risk estimate rather than a gate on Stage 1's
flag. It scores every test admission with a summary (62,759, for RQ1), and
the 9,899 flagged ones go on to Stage 3. We built a jointly-trained
structured-plus-note "FusionLongformer"
variant and dropped it on 2026-08-26 without ever completing a training
run. See `docs/ARCHITECTURE.md` §2 for why.

**Stage 3: MedGemma-27B (independent auditor).** A local, instruction-tuned
medical language model, served via plain HF `transformers.generate()` with `lm-format-enforcer`
for guided, schema-constrained JSON decoding, temperature pinned at 0.
Switched from Ollama/phi4-mini on 2026-09-10 once the batch run moved to
cluster GPU hardware, then from vLLM on 2026-09-15 once KISSKI's CUDA
12.8 driver ceiling proved structurally incompatible with vLLM's
flashinfer and CUTLASS kernels. Reads Stage 1's score with its SHAP
reasons, Stage 2's score, a quantitatively computed discordance signal,
the discharge note itself, and the five sentences Stage 2 attended to most
(a labelled auxiliary hint, not an explanation), then reaches its **own**
uphold or override judgment with a clinical justification. It does not
narrate a decision Stage 2 already made.

**Frontend:** a React, TypeScript, and Vite dashboard that visualises the
pipeline logic and patient-level results, useful for demos and thesis
presentations.

---

## Results

> Stage 1 and Stage 2 below are both real retrains. Stage 1 used a
> 400-trial Optuna search. Stage 2 used corrected age-group oversampling
> and a 4096-token window. Both target **unplanned** readmission, switched
> from all-cause on 2026-09-05 (every model trained before that date
> silently used all-cause, despite that always being the project's stated
> scope. See `docs/ARCHITECTURE.md` §6). See `MODEL_CARD.md` for the full
> breakdown, including per-age-group fairness metrics. Stage 3
> (MedGemma-27B via HF transformers) completed its full batch run (rerun
> merged 2026-11-21) across all 9,899 flagged-and-noted admissions.

### Stage 1: XGBoost (MIMIC-IV v3.1, n=521,191, held-out test n=104,242, target=unplanned)

| Metric | Value |
|--------|-------|
| AUROC | 0.7215 |
| AUPRC | 0.3965 (base rate 19.0%) |
| Recall @ thr=0.3235 (capacity=15%, primary policy) | 0.352 |
| Precision @ thr=0.3235 | 0.431 |
| F2 | 0.366 |

Recall-floor (secondary, for literature comparability): recall≥0.85 gives
precision=0.247. Weakest subgroup is age 70+ (AUROC 0.665, recall only 19.0% vs.
37.6–44.7% for other age bands). See `MODEL_CARD.md` for the full fairness
breakdown.

### Do the Structured and Note-Based Models Disagree on Individual Alerts? (RQ1)

RQ1 asks, beyond average discrimination, **to what extent the structured
and note-based models disagree on individual flagged admissions, and
whether that disagreement flags alerts more likely to be false.**

*Background — average discrimination.* We first score Stage 1 and Stage 2
independently on the identical population: 62,759 admissions that have a
discharge note, with neither model gating the other (the only population
both models can be fairly compared on).

| Model | AUROC |
|-------|-------|
| Stage 1 (structured) | 0.7093 |
| Stage 2 (notes only) | 0.7102 |
| Difference (Stage 2 − Stage 1) | +0.0009 [−0.0040, +0.0056] |

The confidence interval crosses zero: on average, the discharge note
carries no more, and no less, predictive signal than the 55
structured features alone.

*Disagreement on individuals.* The average hides what matters for an
auditor — whether the note points the *other way* for particular patients.
Among the 9,661 flagged admissions with a summary and an audit decision (238
without one are excluded), Stage 1's alerts are correct
less often on the admissions where the two models disagree (share of
correct alerts 0.412 on discordant vs. 0.445 on concordant admissions).
Alerts on which the two models disagree are false slightly more often
(58.8% vs. 55.5%); the two confidence intervals overlap slightly.

### How Is the Auditor Designed, and Does It Behave as Intended? (RQ2)

RQ2 asks **how an LLM auditor can be designed to meet core requirements of
clinical deployment** — local processing of patient data, reproducible
decisions, verifiable evidence, and the option to abstain — and then checks
whether it does so in practice.

Stage 3 audits every admission that Stage 1 flagged and that also has a
discharge note: 9,899 admissions in total, a narrower and already
higher-risk slice of the population above. On just this subset, Stage 2's
own AUROC falls to 0.622, not because the model changed, but because
restricting to an already-flagged population removes most of the easy,
low-risk cases. This does not contradict the 0.7102 reported above; it is
the same model scored on a different, harder population.

For each of the 9,899 admissions, Stage 3 reads Stage 1's score with its
SHAP-ranked reasons, Stage 2's score, a quantitatively computed
discordance signal between the two, the discharge note itself, and the five
sentences Stage 2 attended to most (a labelled auxiliary hint, not an
explanation). It then
reaches its **own** uphold / override / insufficient-evidence decision with
a written justification, rather than narrating a decision Stage 2 already
made. Across the full run it upheld 8,095 alerts, overrode 1,566, and
abstained (`insufficient_evidence`) on 219; 19 answers were invalid and 0
inputs failed to prepare. Its own decision matched the code-recomputed
rule-based decision on 88.5% of decided admissions, and 93.1% of decided
admissions had every cited quote verified against the note.

Whether the auditor genuinely relies on its inputs was tested with a
reference arm and three control arms (n = 150). It does: with the note withheld it
abstained (`insufficient_evidence`) on **150 of 150** admissions; with
Stage 2's score withheld it changed ~11% of decisions (**89.3% agreement**
with the reference arm); the reference arm reproduced the main run on **145
of 150** decisions (96.7%), and a repeated run of identical inputs agreed
**100%**. The acceptance arm test passed **8/8**, and a batch-size check
(first 20, one at a time) found the decisions unchanged (100%) with grounds
agreeing 65%. The 145/150 reference-arm-vs-main-run figure and the 8/8
acceptance test come from the per-admission control CSVs and the validation
log on the cluster (not committed, for data protection) and are not in a
committed JSON (see `results/README.md`). See `docs/ARCHITECTURE.md` §3 and `MODEL_CARD.md`.

### Does the Auditor Improve Screening at Matched Alert Volume? (RQ3)

RQ3 is the confirmatory test: **does the audited pipeline beat the
structured model alone when both raise the same number of alerts?** Stage 3
audited all 9,899 flagged-and-noted admissions. The comparison uses a
patient-level **paired** bootstrap of the pipeline-minus-control difference.

1. **The blanket result.** At matched alert volume (14,638 alerts), the
   full three-stage cascade is slightly *below* Stage 1 alone (the control
   arm): precision difference −0.0048 (95% CI [−0.0085, −0.0015], excludes
   zero) and recall difference −0.0035 (95% CI [−0.0076, +0.0003], includes
   zero). The cascade's precision is lower (the interval excludes zero) and the
   recall difference's interval includes zero — a small net reduction, not a gain.
2. **Conditional triggering (exploratory).** Running Stage 3 only on cases
   where Stage 1 and Stage 2 disagree recovers recall against the blanket run
   using 4,631 fewer LLM calls (47%). But it raises more alerts (15,217 vs.
   14,638) and its own precision (0.437) is a touch below the blanket run's
   (0.439), so it should only be judged against its **own** matched control:
   there its precision difference is −0.0026 (95% CI [−0.0055, +0.0001]) and its
   recall difference −0.0020 (95% CI [−0.0049, +0.0008]) — both intervals
   include zero.
3. **The direct test (exploratory).** Comparing Stage 3's real decision
   against Stage 1's flag standing on its own, separately within agreeing
   and disagreeing cases, shows Stage 3 underperforms by F2 in both groups,
   more so on disagreeing cases.

The honest finding: the auditor trades a little recall for little-to-no
precision gain almost everywhere it is applied, and does not improve on the
structured screen at matched volume. Full numbers, confidence intervals and
caveats are in `MODEL_CARD.md`'s "Stage 1+2+3 — Combined pipeline" section
and `models/pipeline_paired_differences.json`.

**Total compute:** 335.99 GPU-hours (57 jobs, incl. failed and superseded
runs), of which 104.84 for the final audit.

---

## Quick Start: Without MIMIC (Synthetic Data)

No MIMIC access? The pipeline runs on synthetic data out of the box.

> **Warning:** these commands write synthetic-data results into `models/`,
> overwriting committed thesis JSONs there (e.g. `models/stage1_calibration.json`).
> The Quick Start never writes to `results/`, so the curated copies there are
> untouched; run `git checkout -- models/` to restore the `models/` versions afterwards.

```bash
git clone https://github.com/ThesisNovaSBE/three-layer-readmission-audit.git && cd three-layer-readmission-audit
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Generate synthetic data and build the feature matrix
python setup_demo.py
python -m src.model.train   # Stage 1 in quick mode
```

The synthetic generator creates fake patient records that match the MIMIC-IV column schema so all downstream code runs identically.

---

## Full Pipeline: With MIMIC Access

```bash
# 1. Configure data paths
cp .env.example .env   # edit MIMIC_IV_DIR and MIMIC_IV_NOTE_DIR

# 2. Install dependencies
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 3. Stage 1: build features, tune, train, evaluate (see scripts/slurm_stage1_tune.sh)
python -m src.data.features --mode full
python -m src.model.tune --mode full --device cuda --tune-n-jobs 8
python -m src.model.train --mode full --device cuda
python -m src.model.evaluate

# 4. Stage 2: fine-tune, calibrate, score (see train_stage2.sh, scripts/slurm_stage2_finish.sh)
python setup_stage2.py --mode full        # splits, train, calibrate, predict (flagged), evaluate
python -m src.stage2.calibrate --force    # recalibration behind the final Stage 2 numbers
python -m src.stage2.predict              # score the Stage 1-flagged admissions
python -m src.stage2.predict --all        # population-wide scoring (every test admission with a summary)
python -m src.stage2.evaluate             # Stage 2 metrics
python -m src.model.compare_stages        # RQ1: Stage 1 vs Stage 2 on the same population

# 5. Stage 3: audit every Stage 1-flagged, note-covered admission.
#    Requires the MedGemma-27B weights pre-downloaded (download_stage3_model.sh)
#    and lm-format-enforcer installed; cluster/GPU only (see docs/ARCHITECTURE.md §2).
#    One sequential job:
python -m src.stage3.batch                # (sbatch scripts/slurm_stage3_batch.sh)
#    or several parallel range jobs, then merge:
#      sbatch scripts/slurm_stage3_range.sh 0 5200
#      python -m scripts.merge_stage3_parts --parts models/stage3_batch_results.range*.csv
python -m scripts.summarize_stage3_run    # aggregate-only run summary

# 6. Pipeline evaluation and analyses (RQ3 + supporting)
python -m src.model.evaluate_pipeline              # RQ3 + matched control arm
python -m scripts.compare_pipeline_control_paired  # paired bootstrap of the difference
python -m scripts.analyze_discordance_subgroups
python -m scripts.analyze_selection_bias
python -m scripts.analyze_planned_return_crosscheck
python -m scripts.rq1_raw_score_auroc
python -m scripts.acceptance_check_stage2

# 7. Stage 3 validation (reference arm + three control arms; batch-size check)
python -m scripts.run_validation_controls --n 150
python -m src.stage3.batch --limit 20 --batch-size 1 --out models/stage3_bs1_check.csv
python -m scripts.compare_batch_size

# 8. Regenerate the Chapter 4 numbers from the committed JSONs
python -m scripts.export_thesis_numbers
```

---

## GPU / HPC Training (GWDG KISSKI)

Stage 2 training requires a capable GPU. The final run trained on 141,767 discharge summaries (validation 49,855); the configured age-band targets (166,787 summaries, `config.yaml`) were not reached; see `MODEL_CARD.md`. The reference setup uses the GWDG KISSKI cluster (A100 80GB) via `train_stage2.sh`:

```bash
# On the cluster, submit the Slurm job
sbatch train_stage2.sh

# Monitor
squeue -u $USER
tail -f /projects/extern/kisski/kisski-nova-rpcl/dir.project/logs/stage2_<jobid>.log
```

**Email notifications.** The Slurm scripts set `--mail-type` but no longer hard-code
a recipient address. Pass your own at submit time if you want job emails:

```bash
sbatch --mail-user=<your-email> train_stage2.sh
sbatch --mail-user=<your-email> scripts/slurm_stage3_range.sh 0 5200 models/stage3_batch_results.csv
```

`train_stage2.sh` includes pre-flight checks (Stage 1 artifact, local
model cache, MIMIC-IV-Note path, CUDA) that fail fast with a clear
message before the expensive part of the job starts. Read its header
before adapting it to a different cluster.

---

## Frontend (Demo / Thesis Presentation)

```bash
cd frontend
npm install
npm run dev   # opens at http://localhost:5173
```

The dashboard has two views:
- **Pipeline:** a visual Stage 1 to 2 to 3 diagram with real metrics and a how-it-works explanation, for presentations.
- **Patients:** a sortable table that by default lists only Stage-2-confirmed admissions (flagged by Stage 1 and above Stage 2's calibrated per-age-band threshold), with Stage 1/2 scores and a search box (by admission ID, age group, or gender); there is no show-all toggle. Click any row for the Stage 3 clinical explanation.

---

## Utility Scripts

| Script | Purpose |
|--------|---------|
| `setup_demo.py` | Generate synthetic data and build the Stage 1 feature matrix (no MIMIC needed) |
| `setup_stage2.py` | Run Stage 2 end-to-end: splits, fine-tune, calibrate, predict, evaluate |
| `python -m src.stage3.pipeline <hadm_id>` | On-demand Stage 3 audit for one patient |
| `python -m src.stage3.batch` | Full batch audit, every Stage 1-flagged, note-covered admission |
| `train_stage2.sh` | Slurm job: Stage 2 fine-tuning on GWDG KISSKI (A100 80GB), with pre-flight checks |
| `download_model.sh` | One-time: fetch Clinical-Longformer on the KISSKI login node |
| `download_stage3_model.sh` | One-time: fetch MedGemma-27B-text-it to KISSKI project storage |
| `diagnose_cluster.sh` | Cluster diagnostic Slurm job (checks env, GPU, paths) |
| `scripts/slurm_stage1_tune.sh` | Slurm job: Stage 1 feature build, Optuna tune, train, evaluate |
| `scripts/slurm_stage2_finish.sh` | Slurm job: Stage 2 calibrate (`--force`), predict, evaluate, pipeline + RQ1 |
| `scripts/slurm_stage3_batch.sh` | Slurm job: one sequential Stage 3 batch run |
| `scripts/slurm_stage3_range.sh` | Slurm job: one batch-aligned Stage 3 range `[S, E)` for parallel runs |
| `scripts/slurm_stage3_validation.sh` | Slurm job: acceptance arm, batch-size check, and the validation controls |
| `scripts/merge_stage3_parts.py` | Merge the sequential run with parallel range-job CSVs into the canonical results |
| `scripts/summarize_stage3_run.py` | Aggregate-only summary of a completed Stage 3 batch run (no identifiers) |
| `scripts/compare_pipeline_control_paired.py` | Paired bootstrap of the pipeline-minus-control precision/recall difference (RQ3) |
| `scripts/analyze_discordance_subgroups.py` | Stage 3 subgroup analysis (concordant vs. discordant) |
| `scripts/analyze_selection_bias.py` | Notes-covered vs. excluded baseline-characteristics comparison |
| `scripts/analyze_planned_return_crosscheck.py` | Stage 3's `planned_return` vs. the structured-data proxy |
| `scripts/rq1_raw_score_auroc.py` | RQ1 sensitivity check: raw vs calibrated scores in the AUROC comparison |
| `scripts/acceptance_check_stage2.py` | CPU acceptance check for the corrected Stage 2 calibration |
| `scripts/run_validation_controls.py` | Stage 3 validation: reference arm and three control arms (repeated reference, note-withheld, Stage-2-withheld) |
| `scripts/compare_batch_size.py` | Compare a batch-size-1 run against the main run on the same admissions |
| `scripts/validate_stage3_sample.py` | Aggregate stats + per-patient dump to sanity-check a Stage 3 run |
| `scripts/check_results_no_identifiers.py` | Fail-loud guard that committed result JSONs carry no identifiers or note text |
| `scripts/export_thesis_numbers.py` | Regenerate `docs/THESIS_NUMBERS.md` from the committed result JSONs |

---

## Data Policy

> **MIMIC-IV data must NEVER be committed to this repository.**
>
> MIMIC-IV is governed by a PhysioNet Data Use Agreement.
> The `data/` directory and all `.csv`/`.joblib`/model weight files are gitignored.
> No patient data are included in this repository; both MIMIC-IV and MIMIC-IV-Note
> require credentialed PhysioNet access and a signed Data Use Agreement to obtain.
> See `CITATION.cff` for how to cite this work.

---

## Pipeline

```mermaid
flowchart LR
    STRUCT[/"Structured EHR data"/]:::input --> S1("Stage 1: Screen<br/>XGBoost"):::s1
    NOTE[/"Discharge notes"/]:::input --> S2("Stage 2: Second opinion<br/>Clinical-Longformer"):::s2
    S1 --> S3("Stage 3: Audit<br/>MedGemma-27B"):::s3
    S2 --> S3
    NOTE -.->|note text| S3
    S3 --> OUT[/"Final decision<br/>uphold / override"/]:::input

    classDef input fill:#f1f5f9,stroke:#475569,stroke-width:2px,color:#1e293b
    classDef s1 fill:#2563eb,stroke:#1e3a8a,stroke-width:3px,color:#ffffff,font-weight:700
    classDef s2 fill:#7c3aed,stroke:#4c1d95,stroke-width:3px,color:#ffffff,font-weight:700
    classDef s3 fill:#059669,stroke:#064e3b,stroke-width:3px,color:#ffffff,font-weight:700
```

## Project Structure

```
├── PROJECT_TLDR.md              # Short project summary
├── MODEL_CARD.md                # Full model documentation + metrics
├── CITATION.cff                 # Citation metadata (also surfaces GitHub's "Cite this repository" button)
├── CONTRIBUTING.md              # Guidelines for extending this thesis repo
├── LICENSE                      # MIT License
├── config.yaml                  # All configurable parameters
├── .pylintrc                    # Pylint config (fail-under=10.0)
├── pytest.ini                   # Pytest config (testpaths, markers)
├── requirements.txt             # Python dependencies
├── .env.example                 # Template for local MIMIC paths (copy to .env, gitignored)
├── setup_demo.py                # One-command demo (synthetic data)
├── setup_stage2.py              # Stage 2 fine-tuning runner
│                                 # (Stage 3 has no setup script: on-demand via src/stage3/pipeline.py,
│                                 # batch via src/stage3/batch.py and scripts/slurm_stage3_*.sh)
├── api.py                       # FastAPI backend for the readmission prediction dashboard
├── train_stage2.sh              # Slurm job script for GWDG KISSKI A100 80GB
├── download_model.sh            # One-time: fetch Clinical-Longformer on the KISSKI login node
├── download_stage3_model.sh     # One-time: fetch MedGemma-27B-text-it to KISSKI project storage
├── diagnose_cluster.sh          # Cluster diagnostic Slurm job (env/GPU/paths checks)
├── scripts/                     # SLURM job scripts + standalone analysis scripts
│                                 # (see "Utility Scripts" above for what's in here)
├── notebooks/                   # Interactive EDA companions to src/eda/ (no outputs committed)
├── frontend/                    # React + TS + Vite dashboard
│   └── src/
│       ├── components/          # PipelineDiagram, PatientTable, PatientModal
│       ├── api.ts               # Fetch wrappers for the backend (BASE = "/api")
│       └── types.ts             # TypeScript types for API responses (Patient, etc.)
├── src/
│   ├── config.py                # Config loader (returns AppConfig)
│   ├── config_schema.py         # Pydantic v2 AppConfig model tree
│   ├── schemas.py               # Column contracts
│   ├── data/
│   │   ├── cohort.py            # MIMIC-IV cohort extraction
│   │   ├── comorbidity.py       # Charlson comorbidity index
│   │   ├── features.py          # Feature engineering
│   │   └── synthetic.py         # Synthetic data generator
│   ├── eda/
│   │   ├── loaders.py           # Raw-table loaders for the EDA, with an on-disk cache under data/interim/
│   │   ├── notes.py             # EDA of MIMIC-IV-Note, focused on what Stage 2/3 actually read
│   │   ├── plots.py             # Figures for the EDA, drawn only from aggregate summary dicts
│   │   ├── privacy.py           # Disclosure-control helpers -- every number that leaves memory goes through here
│   │   └── structured.py        # EDA of the structured MIMIC-IV data, as the pipeline uses it
│   ├── model/
│   │   ├── bootstrap.py         # Bootstrap confidence intervals for any (y_true, y_score) -> metric
│   │   ├── calibration.py       # Stage 1 probability calibration (isotonic regression)
│   │   ├── compare_stages.py    # RQ1: structured (Stage 1) vs. notes-only (Stage 2), head-to-head
│   │   ├── cv.py                # Cross-validation helpers shared by tune.py and train.py
│   │   ├── evaluate.py          # Evaluate the trained Stage 1 model on the held-out test set
│   │   ├── evaluate_pipeline.py # End-to-end pipeline evaluation on the Stage 1 held-out test set (RQ3 + control arm)
│   │   ├── metrics.py           # Metrics for imbalanced readmission prediction (AUPRC primary, AUROC secondary)
│   │   ├── models.py            # Model factory and Optuna search spaces for the three Stage 1 algorithms
│   │   ├── splits.py            # Patient-level (grouped) splitting helpers -- no patient in two splits
│   │   ├── train.py             # Train the Stage 1 model selected in config.yaml and save the artifact
│   │   └── tune.py              # Optuna hyperparameter search for the Stage 1 model (optimises CV AUPRC)
│   ├── stage2/
│   │   ├── _utils.py            # Shared helpers (band_key, model path)
│   │   ├── dataset.py           # ClinicalNotesDataset + note loading
│   │   ├── splits.py            # Patient-level finetune/val/cal splits
│   │   ├── train.py             # Fine-tune Clinical-Longformer (focal loss)
│   │   ├── calibrate.py         # Platt scaling + per-group threshold selection
│   │   ├── evaluate.py          # Stage 2 evaluation metrics
│   │   └── predict.py           # Stage 2 inference: Stage 1-flagged admissions, or (RQ1) all test admissions with a summary
│   └── stage3/
│       ├── explain.py           # Prompt building, grounds taxonomy, MedGemma call
│       ├── _annotation.py       # Shared Stage 3 annotation-failure primitives
│       ├── _notecap.py          # Discharge-note length capping for the Stage 3 prompt
│       ├── _stopping.py         # Stop-token helpers for Stage 3 batched generation
│       ├── discordance.py       # Percentile-rank displacement calc
│       ├── pipeline.py          # explain_patient(), the on-demand entry point
│       ├── _ranges.py           # Parallel range-job selection for the Stage 3 batch audit
│       ├── batch.py             # Batch audit runner, every flagged, note-covered admission
│       ├── models.py            # ExplanationResult (Pydantic)
│       ├── attention.py         # Attention-span extraction, included in the prompt for every audited admission
│       └── shap_extract.py      # SHAP feature extraction from Stage 1
├── tests/                       # Unit tests (no MIMIC data required)
├── docs/
│   ├── ARCHITECTURE.md          # Pipeline design (§2) and dated development log
│   └── THESIS_NUMBERS.md        # Chapter 4 numbers, generated from committed result JSONs only
├── results/                     # Curated, committed copy of thesis-relevant result JSONs (aggregate-only)
├── data/                        # LOCAL ONLY, gitignored
└── models/                      # Canonical pipeline outputs + trained artifacts (JSONs tracked, binaries gitignored)
```

**Result files.** `models/*.json` are the **canonical** outputs the pipeline
writes; `results/` is a **curated, committed copy** of the thesis-relevant
subset (a stable, citable snapshot). Any file present in both folders is kept
byte-identical (`tests/test_results_models_parity.py`). All Chapter 4 numbers
are regenerated from these JSONs into `docs/THESIS_NUMBERS.md` by
`scripts/export_thesis_numbers.py`, each tagged with its source file and key.

## Citation

See `CITATION.cff` or GitHub's "Cite this repository" button for how to cite this work.

## License

The code in this repository is released under the MIT License (see `LICENSE`).
