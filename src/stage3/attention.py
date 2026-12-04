"""Extract top-attended text spans from the fine-tuned Clinical-Longformer.

For each patient, runs one forward pass with output_attentions=True and
identifies the sentences that received the highest average attention weight
from the [CLS] (classification) token.  These spans represent what Stage 2
"looked at" when producing its independent risk estimate, and are passed to
Stage 3 as evidence for its audit.

Caveat (Jain & Wallace 2019 / Wiegreffe & Pinter 2019): raw attention weights
are not guaranteed to be faithful explanations of model decisions.  They
correlate with gradient-based attribution in many practical cases but should
be treated as *indicative* rather than *causal* in the thesis.  The attention
spans are used here only to ground the Stage 3 auditor's prompt with salient
note context, not as standalone proofs of which sentences caused the prediction.

If the fine-tuned model has not been saved yet (e.g. Stage 2 not trained yet) or
PyTorch is unavailable, returns empty lists so the rest of Stage 3 can still
run without attention context.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

from src.stage2._utils import get_stage2_model_path

# Check availability without importing — importing torch at module level
# initialises PyTorch/MPS on macOS ARM and corrupts XGBoost joblib
# deserialisation when a large numpy array is later allocated (SIGSEGV).
_TORCH_AVAILABLE = (
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("transformers") is not None
)

# Loading the fine-tuned Longformer from disk is expensive and this function
# is called once per patient in a batch loop -- cache it per model_dir so a
# ~9,800-admission run loads the checkpoint once, not 9,800 times. Confirmed
# a real cost 2026-09-13: a 10-patient smoke test reloaded the model 10 times.
_MODEL_CACHE: dict[str, tuple] = {}


def _split_sentences(text: str) -> list[str]:
    """Split a clinical note into sentence-length fragments."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if len(p.strip()) > 20]


def _sentences_by_attention(
    text: str,
    token_weights: list[float],
    tokenizer,
    top_n: int,
    max_length: int,
) -> list[str]:
    """Return the top-n sentences ranked by summed token attention weights.

    Maps token-level attention scores back to sentences using the
    tokenizer's real character-to-token offset mapping, not by re-tokenizing
    each kept sentence in isolation and assuming it sits immediately after
    the previous one in token-space. That assumption breaks for real
    clinical notes: `_split_sentences` drops short fragments (e.g. "Sex:
    F"), and line breaks between sentences tokenize into their own
    whitespace tokens -- both leave gaps the old offset-accumulation never
    accounted for, so attention scores drifted onto the wrong sentence
    after only a handful of sentences (confirmed: a 10-token drift after 12
    sentences in a real discharge note).

    Args:
        text:          original note text.
        token_weights: per-token weight from [CLS] token (length == seq_len - 1,
                       i.e., the CLS token itself is excluded at index 0).
        tokenizer:     Longformer tokenizer instance.
        top_n:         number of top sentences to return.
        max_length:    tokenization max length -- must match the encoding
                       that produced token_weights, so offsets line up.

    Returns:
        Up to top_n sentence strings, sorted by attention score descending.
    """
    sentences = _split_sentences(text)
    if not sentences:
        return []

    enc = tokenizer(text, max_length=max_length, truncation=True, return_offsets_mapping=True)
    # Exclude index 0 (CLS), matching token_weights' own CLS exclusion.
    offsets = enc["offset_mapping"][1:]

    scored: list[tuple[str, float]] = []
    search_from = 0
    for sent in sentences:
        start = text.find(sent, search_from)
        if start == -1:
            continue
        end = start + len(sent)
        search_from = end

        weights = [
            token_weights[i] for i, (tok_start, tok_end) in enumerate(offsets)
            if i < len(token_weights) and tok_end > start and tok_start < end
        ]
        if not weights:
            continue
        scored.append((sent, sum(weights) / len(weights)))

    scored.sort(key=lambda x: x[1], reverse=True)
    return [s for s, _ in scored[:top_n]]


def extract_attention_spans(
    hadm_ids: list[int],
    texts: list[str],
    model_dir: Path,
    top_n: int = 5,
    max_length: int = 2048,
) -> dict[int, list[str]]:
    """Extract top-attended sentences from the fine-tuned Clinical-Longformer.

    Runs inference in batch_size=1 on CPU to stay memory-safe on a Mac.

    Args:
        hadm_ids:   admission IDs (must match texts 1-to-1).
        texts:      discharge note strings.
        model_dir:  project models/ directory (used to locate stage2 checkpoint).
        top_n:      number of top sentences to return per patient.
        max_length: tokenization max length — must match Stage 2 training config.

    Returns:
        Dict mapping hadm_id -> list[str] of top-n sentences.
        Returns empty lists per patient if the model is not found.
    """
    empty: dict[int, list[str]] = {h: [] for h in hadm_ids}

    if not _TORCH_AVAILABLE:
        print("[stage3/attention] PyTorch not available — skipping.")
        return empty

    # pylint: disable=import-outside-toplevel
    import torch
    from transformers import AutoTokenizer, LongformerForSequenceClassification

    try:
        stage2_path = get_stage2_model_path(model_dir)
    except FileNotFoundError as exc:
        print(f"[stage3/attention] {exc} — skipping attention extraction.")
        return empty

    cache_key = str(stage2_path)
    if cache_key not in _MODEL_CACHE:
        print(f"[stage3/attention] Loading model from {stage2_path} ...")
        tokenizer = AutoTokenizer.from_pretrained(str(stage2_path))
        model = LongformerForSequenceClassification.from_pretrained(str(stage2_path))
        model.eval()
        _MODEL_CACHE[cache_key] = (tokenizer, model)
    tokenizer, model = _MODEL_CACHE[cache_key]

    result: dict[int, list[str]] = {}
    print(f"[stage3/attention] Extracting spans for {len(hadm_ids):,} notes ...")

    for i, (hadm_id, text) in enumerate(zip(hadm_ids, texts)):
        if not text:
            result[hadm_id] = []
            continue

        enc = tokenizer(
            text,
            max_length=max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        # Ensure [CLS] at position 0 receives global attention
        global_attention_mask = torch.zeros_like(enc["input_ids"])
        global_attention_mask[0, 0] = 1
        enc["global_attention_mask"] = global_attention_mask

        with torch.no_grad():
            out = model(**enc, output_attentions=True)

        # global_attentions: tuple per layer; last layer is most informative.
        # Confirmed empirically 2026-09-13 (transformers 5.x, this model):
        # shape is (batch, heads, seq_len, num_global_attn_indices) -- the
        # LAST dim indexes global tokens, not the third. The original
        # assumption here had those two dims swapped, so squeeze(0) never
        # collapsed the real size-1 dim, leaving a (seq_len, 1) tensor whose
        # .tolist() produced nested single-element lists -- crashed sum()
        # in _sentences_by_attention with "unsupported operand type(s) for
        # +: 'int' and 'list'" for every patient in a full dry run.
        # global_attention_mask only marks position 0 (CLS) as global, so
        # index 0 of the last dim is that one global token's attention to
        # every position.
        if out.global_attentions:
            ga = out.global_attentions[-1]  # (1, heads, seq_len, 1)
            weights = ga[0, :, :, 0].mean(0).tolist()  # (seq_len,)
        elif out.attentions:
            # Fallback: local attention from position 0 (CLS)
            la = out.attentions[-1]  # (1, heads, seq_len, seq_len)
            weights = la.squeeze(0).mean(0)[0].tolist()  # (seq_len,)
        else:
            result[hadm_id] = []
            continue

        # Skip position 0 (CLS token itself)
        token_weights = weights[1:]
        result[hadm_id] = _sentences_by_attention(
            text, token_weights, tokenizer, top_n, max_length
        )

        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(hadm_ids)}")

    print("[stage3/attention] Done.")
    return result
