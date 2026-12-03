#!/usr/bin/env python3
"""Speed-optimized label scoring for `run_grounding.py`, enabled with HSD_FAST_SCORING=1.

It replaces only `run_grounding._score_video_options` — the function that turns a video chunk plus
a multiple-choice prompt into a normalized distribution over option labels. Everything else
(dataset loading, prompts, entropy trigger, substep refinement, segment merging, metrics) is
the original code path, so results stay comparable.

Why this is faster
------------------
The original scores option labels with one full forward pass **per candidate**: for a chunk
with 11 steps it runs the model 11 times over a prompt containing thousands of video tokens,
just to read out 11 numbers. Two exact optimizations remove that redundancy:

1. Single-token labels (i.e. at most 26 candidates, so labels are "A".."Z") are read off one
   next-token distribution. This is exactly equal to the per-candidate result: for a
   single-token candidate the full-sequence probability reduces to
   ``softmax(logits at the last prompt position)[token]``, which is what the next-token path
   returns. Appending candidate tokens never changed those logits, because attention is
   causal.

2. Multi-token labels ("AA", "AB", ... beyond 26 candidates — common in the substep
   refinement stage) reuse the prompt's KV cache across candidates instead of recomputing it.
   Candidates are 1-2 tokens against a prefix of thousands of visual tokens, so N full-prefix
   forwards become one plus N tiny ones. Causal attention makes this exactly equivalent.

Both are exact in real arithmetic. In bfloat16 they are not bit-identical to the original,
because floating-point addition is not associative and changing the reduction order changes
the last bits. Measured over 1856 chunks on HT-Step / Ego4D-GoalStep / CrossTask: identical
event boundaries and identical baseline (grounding) predictions everywhere, with 7 differing
final labels (~1 per 265 chunks), all traceable to bf16 rounding crossing either an argmax
near-tie or the entropy threshold. Speed: 13-15x on HT-Step and CrossTask, ~9.6x on Ego4D.

Usage
-----
Set the environment variable; every other flag is unchanged::

    HSD_FAST_SCORING=1 python -u run_grounding.py --dataset htstep ...

run_oracle.py and run_grounding.py call ``apply_fast_scoring`` on themselves when it is set.
"""

import importlib.util
import math
import os
import sys
import warnings
from typing import Any, Dict, Sequence

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHUNK_CLASSIFIER_SCRIPT = os.path.join(PROJECT_ROOT, "run_grounding.py")

# Model wrappers whose `_prepare_inputs` returns a plain causal-LM batch, so the prompt KV
# cache can be built once and reused. Other backbones keep the original multi-token path.
_KV_CACHE_COMPATIBLE = {"Qwen2_5VL", "Qwen3VL"}


def _load_chunk_classifier_module():
    """Import the original classifier, whose module name is not a valid identifier."""
    spec = importlib.util.spec_from_file_location(
        "htstep_chunk_step_classifier",
        CHUNK_CLASSIFIER_SCRIPT,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import helper script: {CHUNK_CLASSIFIER_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _all_single_token(model: Any, option_labels: Sequence[str]) -> bool:
    """True when every label is one token, so the whole distribution is one forward away."""
    tokenizer = getattr(model, "tokenizer", None)
    if tokenizer is None:
        processor = getattr(model, "processor", None)
        tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        return False
    for label in option_labels:
        ids = tokenizer.encode(str(label), add_special_tokens=False)
        if len(ids) != 1:
            return False
    return True


def _cached_sequence_probs(
    model: Any,
    frame_chunk: Sequence[Any],
    prompt: str,
    option_labels: Sequence[str],
    fps: float,
) -> Dict[str, float]:
    """Full-sequence candidate probabilities, reusing the prompt KV cache across candidates.

    Mathematically identical to the original per-candidate forward loop.
    """
    from transformers import DynamicCache

    base_inputs = model._prepare_inputs(frame_chunk, prompt, sample_fps=fps)
    base_input_ids = base_inputs.input_ids
    base_attention_mask = base_inputs.get("attention_mask")
    if base_attention_mask is None:
        base_attention_mask = torch.ones_like(base_input_ids)

    static_inputs = {
        key: value
        for key, value in base_inputs.items()
        if key not in {"input_ids", "attention_mask"}
    }

    tokenizer = model.processor.tokenizer
    prefix_len = base_input_ids.shape[1]
    candidate_probs: Dict[str, float] = {}

    with torch.no_grad():
        prefix_cache = DynamicCache()
        prefix_outputs = model.model(
            input_ids=base_input_ids,
            attention_mask=base_attention_mask,
            past_key_values=prefix_cache,
            use_cache=True,
            **static_inputs,
        )
        prefix_cache = prefix_outputs.past_key_values
        # Logits at the last prompt position predict every candidate's first token.
        first_token_log_probs = torch.log_softmax(prefix_outputs.logits[0, -1, :], dim=-1)

        for cand in option_labels:
            cand_str = str(cand)
            cand_ids = tokenizer.encode(cand_str, add_special_tokens=False)

            if not cand_ids:
                candidate_probs[cand_str] = 0.0
                warnings.warn(
                    f"\nCandidate string '{cand_str}' tokenizes to an empty sequence. "
                    "Probability set to 0.0.\n"
                )
                continue

            log_prob = float(first_token_log_probs[int(cand_ids[0])].item())

            if len(cand_ids) > 1:
                # Feed all but the last candidate token; their logits predict cand_ids[1:].
                cont_ids = base_input_ids.new_tensor([cand_ids[:-1]])
                cont_attn = base_attention_mask.new_ones((1, len(cand_ids) - 1))
                attention_mask = torch.cat([base_attention_mask, cont_attn], dim=1)

                cont_outputs = model.model(
                    input_ids=cont_ids,
                    attention_mask=attention_mask,
                    past_key_values=prefix_cache,
                    use_cache=True,
                )
                cont_log_probs = torch.log_softmax(cont_outputs.logits[0], dim=-1)
                for j in range(1, len(cand_ids)):
                    log_prob += float(cont_log_probs[j - 1, int(cand_ids[j])].item())

                # Drop this candidate's tokens so the next one starts from the prompt again.
                prefix_cache.crop(prefix_len)

            candidate_probs[cand_str] = float(math.exp(log_prob))

    return candidate_probs


def apply_fast_scoring(module: Any) -> None:
    """Replace `_score_video_options` on an already-imported classifier module."""

    def _fast_score_video_options(model, frame_chunk, fps, prompt, option_labels):
        labels = list(option_labels)

        if _all_single_token(model, labels):
            # One forward pass for the whole distribution.
            raw_scores = model.get_next_token_probs(
                frame_chunk,
                prompt,
                candidate_strings=labels,
                sample_fps=fps,
            )
        elif type(model).__name__ in _KV_CACHE_COMPATIBLE:
            raw_scores = _cached_sequence_probs(model, frame_chunk, prompt, labels, fps)
        else:
            # Backbone without a reusable prompt cache: keep the original exact path.
            raw_scores = model.get_candidate_sequence_probs(
                frame_chunk,
                prompt,
                candidate_strings=labels,
                sample_fps=fps,
            )

        return module._normalize_scores(raw_scores, labels)

    module._score_video_options = _fast_score_video_options


def main() -> None:
    H = _load_chunk_classifier_module()
    apply_fast_scoring(H)
    print(
        "[fast] _score_video_options patched: single-forward label scoring + "
        "KV-cache reuse for multi-token labels.",
        flush=True,
    )
    H.main()


if __name__ == "__main__":
    main()
