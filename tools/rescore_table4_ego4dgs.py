"""Post-hoc rescore saved Ego4D-GS chunk-classifier outputs.

This reuses saved baseline and substep probabilities from a completed
chunk-classifier run to evaluate alternate refined prediction score sources and
step-to-substep reweighting settings without rerunning the VLM.
"""

import argparse
import copy
import importlib.util
import json
import math
import os
from glob import glob
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


SCORE_SOURCES = (
    "current",
    "highest_substep_score",
    "softmax_weighted_substep_max",
    "softmax_weighted_substep_sum",
)


def _load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: str, payload: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _load_goalstep_metrics_module(repo_root: str) -> Any:
    path = os.path.join(repo_root, "eval_ego4d.py")
    spec = importlib.util.spec_from_file_location("ego4d_goalstep_metrics", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load metrics module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _normalize_step_text_key(text: Any) -> str:
    return " ".join(str(text or "").strip().lower().split())


def _select_prediction(entries: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not entries:
        return {"step_id": None, "step_key": None, "step_name": "", "score": 0.0}
    best = entries[0]
    return {
        "step_id": best["step_id"],
        "step_key": best.get("step_key"),
        "step_name": best["step_name"],
        "score": float(best["score"]),
    }


def _resolved_prediction_score(
    prediction: Dict[str, Any],
    substep_distribution: Sequence[Dict[str, Any]],
    score_source: str,
) -> float:
    current_score = float(prediction.get("score", 0.0))
    if score_source == "current":
        return current_score

    prediction_step_key = prediction.get("step_key")
    prediction_step_name = _normalize_step_text_key(prediction.get("step_name", ""))
    matching_substep_entries: List[Dict[str, Any]] = []

    for entry in substep_distribution:
        parent_step_key = entry.get("parent_step_key")
        parent_step_name = _normalize_step_text_key(entry.get("parent_step_name", ""))
        if prediction_step_key is not None:
            if parent_step_key != prediction_step_key:
                continue
        elif parent_step_name != prediction_step_name:
            continue
        matching_substep_entries.append(entry)

    if not matching_substep_entries:
        return current_score

    if score_source == "highest_substep_score":
        return float(max(float(entry.get("raw_score", 0.0)) for entry in matching_substep_entries))

    if score_source in {"softmax_weighted_substep_max", "softmax_weighted_substep_sum"}:
        all_scores = [float(entry.get("score", 0.0)) for entry in substep_distribution]
        if not all_scores:
            return current_score
        max_score = max(all_scores)
        exp_scores = [math.exp(score - max_score) for score in all_scores]
        normalizer = float(sum(exp_scores))
        if normalizer <= 0.0:
            return current_score
        selected_softmax_scores = [
            math.exp(float(entry.get("score", 0.0)) - max_score) / normalizer
            for entry in matching_substep_entries
        ]
        if score_source == "softmax_weighted_substep_max":
            return float(max(selected_softmax_scores))
        return float(sum(selected_softmax_scores))

    raise ValueError(f"Unsupported score source: {score_source}")


def _finalize_refined_prediction_score(
    prediction: Dict[str, Any],
    substep_distribution: Sequence[Dict[str, Any]],
    score_source: str,
) -> Dict[str, Any]:
    finalized = dict(prediction)
    finalized["score"] = _resolved_prediction_score(
        prediction=prediction,
        substep_distribution=substep_distribution,
        score_source=score_source,
    )
    return finalized


def _variant_substep_distribution(
    substep_distribution: Sequence[Dict[str, Any]],
    step_to_substep_reweighting: bool,
) -> List[Dict[str, Any]]:
    variant_entries: List[Dict[str, Any]] = []
    for entry in substep_distribution:
        variant = dict(entry)
        raw_score = float(variant.get("raw_score", 0.0))
        parent_step_score = float(variant.get("parent_step_score", 1.0))
        if step_to_substep_reweighting:
            variant["parent_step_score"] = parent_step_score
            variant["score"] = float(raw_score * parent_step_score)
        else:
            variant["parent_step_score"] = 1.0
            variant["score"] = raw_score
        variant_entries.append(variant)
    variant_entries.sort(key=lambda item: float(item.get("score", 0.0)), reverse=True)
    return variant_entries


def _aggregate_scores(scores: Sequence[float], aggregation: str) -> float:
    if aggregation == "marginalized":
        return float(sum(scores))
    if aggregation == "mean":
        return float(sum(scores) / len(scores))
    if aggregation == "logmeanexp":
        max_score = max(scores)
        return float(
            max_score
            + math.log(sum(math.exp(score - max_score) for score in scores))
            - math.log(len(scores))
        )
    if aggregation == "max":
        return float(max(scores))
    raise ValueError(f"Unsupported substep aggregation: {aggregation}")


def _rebuild_parent_distribution(
    baseline_step_distribution: Sequence[Dict[str, Any]],
    substep_distribution: Sequence[Dict[str, Any]],
    aggregation: str,
) -> List[Dict[str, Any]]:
    parent_scores: Dict[Optional[Any], List[float]] = {}
    for entry in substep_distribution:
        parent_scores.setdefault(entry.get("parent_step_key"), []).append(float(entry.get("score", 0.0)))

    entry_by_step_key = {entry.get("step_key"): entry for entry in baseline_step_distribution}
    refined_entries: List[Dict[str, Any]] = []
    for parent_step_key, scores in parent_scores.items():
        parent_entry = entry_by_step_key.get(parent_step_key)
        if parent_entry is None:
            continue
        refined_entries.append(
            {
                "option_id": parent_entry["option_id"],
                "step_id": parent_entry["step_id"],
                "step_key": parent_entry.get("step_key"),
                "step_name": parent_entry["step_name"],
                "score": _aggregate_scores(scores, aggregation),
            }
        )
    refined_entries.sort(key=lambda item: float(item.get("score", 0.0)), reverse=True)
    return refined_entries


def _effective_chunk_prediction(chunk_record: Dict[str, Any]) -> Dict[str, Any]:
    if "refined_prediction" in chunk_record:
        return dict(chunk_record["refined_prediction"])
    return dict(chunk_record["baseline_prediction"])


def _build_prediction_segments(
    chunk_predictions: Sequence[Dict[str, Any]],
    video_fps: float,
    merge_on_text: bool = True,
    score_aggregation: str = "mean",
) -> List[Dict[str, Any]]:
    segments: List[Dict[str, Any]] = []
    current: Optional[Dict[str, Any]] = None

    for chunk_record in chunk_predictions:
        prediction = _effective_chunk_prediction(chunk_record)
        step_id = prediction.get("step_id")
        step_key = prediction.get("step_key")
        step_description = str(prediction.get("step_name", "")).strip()
        if merge_on_text:
            if not step_description:
                if current is not None:
                    segments.append(current)
                    current = None
                continue
            merge_key = _normalize_step_text_key(step_description)
        else:
            if step_id is None:
                if current is not None:
                    segments.append(current)
                    current = None
                continue
            merge_key = int(step_id)

        normalized_step_id = None if step_id is None else int(step_id)
        start_frame = int(chunk_record["start_frame"])
        end_frame = int(chunk_record["end_frame"])
        score = float(prediction.get("score", 0.0))

        if current is None or current["_merge_key"] != merge_key:
            if current is not None:
                segments.append(current)
            current = {
                "t_start": float(start_frame / video_fps),
                "t_end": float(end_frame / video_fps),
                "step_description": step_description,
                "_merge_key": merge_key,
                "_scores": [score],
                "_step_key_score_sums": {step_key: score} if step_key is not None else {},
            }
            if normalized_step_id is not None:
                current["step_id"] = normalized_step_id
        else:
            current["t_end"] = float(end_frame / video_fps)
            current["_scores"].append(score)
            if step_key is not None:
                current["_step_key_score_sums"][step_key] = float(
                    current["_step_key_score_sums"].get(step_key, 0.0)
                ) + score

    if current is not None:
        segments.append(current)

    for segment in segments:
        step_key_score_sums = segment.pop("_step_key_score_sums", {})
        segment.pop("_merge_key", None)
        numeric_step_ids = {
            key: value for key, value in step_key_score_sums.items() if isinstance(key, int)
        }
        if numeric_step_ids:
            segment["step_id"] = min(
                numeric_step_ids.items(),
                key=lambda item: (-float(item[1]), int(item[0])),
            )[0]
        scores = segment.pop("_scores")
        if score_aggregation == "mean":
            segment["score"] = float(sum(scores) / len(scores)) if scores else 0.0
        elif score_aggregation == "max":
            segment["score"] = float(max(scores)) if scores else 0.0
        else:
            raise ValueError(f"Unsupported merged segment score aggregation: {score_aggregation}")

    return segments


def _iter_video_result_paths(exp_dir: str) -> Iterable[str]:
    for path in sorted(glob(os.path.join(exp_dir, "shard_*", "*.json"))):
        base = os.path.basename(path)
        if base.endswith("_segments.json"):
            continue
        if base in {
            "baseline_chunk_statistics.json",
            "baseline_entropy_values.json",
            "results.json",
            "results_segments.json",
            "run_config.json",
            "speed_metrics.json",
        }:
            continue
        yield path


def _variant_chunk_predictions(
    original_chunks: Sequence[Dict[str, Any]],
    score_source: str,
    step_to_substep_reweighting: bool,
    substep_aggregation: str,
) -> Tuple[List[Dict[str, Any]], int]:
    chunks: List[Dict[str, Any]] = []
    changed_top1 = 0

    for chunk in original_chunks:
        variant_chunk = {
            "start_frame": chunk["start_frame"],
            "end_frame": chunk["end_frame"],
            "baseline_prediction": copy.deepcopy(chunk["baseline_prediction"]),
        }
        if "substep_distribution" in chunk:
            substep_distribution = _variant_substep_distribution(
                chunk["substep_distribution"],
                step_to_substep_reweighting=step_to_substep_reweighting,
            )
            parent_distribution = _rebuild_parent_distribution(
                chunk["baseline_step_distribution"],
                substep_distribution,
                aggregation=substep_aggregation,
            )
            refined_prediction = _select_prediction(parent_distribution)
            refined_prediction = _finalize_refined_prediction_score(
                refined_prediction,
                substep_distribution,
                score_source=score_source,
            )
            variant_chunk["refined_prediction"] = refined_prediction

            original_prediction = chunk.get("refined_prediction", chunk["baseline_prediction"])
            if refined_prediction.get("step_key") != original_prediction.get("step_key"):
                changed_top1 += 1

        chunks.append(variant_chunk)

    return chunks, changed_top1


def _evaluate_goalstep_segments(
    metrics_module: Any,
    segment_results: Dict[str, List[Dict[str, Any]]],
    repo_root: str,
    output_path: str,
) -> Dict[str, Any]:
    step_path = os.path.join(repo_root, "assets", "ego4dgs", "ego4d_goalstep_step_headlines.json")
    canonical_map_path = os.path.join(
        repo_root,
        "assets",
        "ego4dgs",
        "ego4d_goalstep_video_to_original_to_canonical.json",
    )
    annotations_path = os.path.join(repo_root, "data", "Ego4dgs", "annotations", "goalstep_val.json")

    step_data = _load_json(step_path)
    video_to_canonical = _load_json(canonical_map_path)
    annotations = _load_json(annotations_path)["videos"]

    predicted_segments = metrics_module.adapt_chunk_classifier_outputs(
        payloads=segment_results,
        annotations=annotations,
        step_data=step_data,
        fps=None,
    )

    recall_iou = []
    for annot in annotations:
        video_uid = annot["video_uid"]
        if video_uid not in predicted_segments:
            continue

        language_queries = []
        for segment in annot["segments"]:
            original = segment["step_description"]
            canonical = metrics_module.canonicalize_step_from_mapping(
                video_uid,
                original,
                video_to_canonical,
            )
            language_queries.append(
                {
                    "clip_start_sec": segment["start_time"],
                    "clip_end_sec": segment["end_time"],
                    "query": canonical,
                    "query_original": original,
                }
            )

        steps = step_data[video_uid]["step_headline"]
        step2segments: Dict[str, List[List[float]]] = {}
        for query in language_queries:
            step = query["query"]
            segment = [query["clip_start_sec"], query["clip_end_sec"]]
            step2segments.setdefault(step, []).append(segment)

        segments = predicted_segments[video_uid]
        if len(segments) != len(steps):
            raise ValueError(f"Step count mismatch for {video_uid}: {len(segments)} vs {len(steps)}")

        for idx, step in enumerate(steps):
            y_true_segments = step2segments[step]
            step_segments = segments[idx]
            if not step_segments:
                recall_iou.append(0)
                continue
            best_segment = max(step_segments, key=lambda segment: float(segment["score"]))
            overlap = metrics_module.compute_IoU(
                [best_segment["start"], best_segment["end"]],
                y_true_segments,
            )
            recall_iou.append(int((overlap >= 0.3).any()))

    recall_at_1_iou_03 = float(np.mean(recall_iou)) if recall_iou else 0.0
    metrics = {
        "evaluated_videos": int(len(predicted_segments)),
        "evaluated_step_instances": int(len(recall_iou)),
        "iou_threshold": 0.3,
        "R@1": recall_at_1_iou_03,
        "IoU3": recall_at_1_iou_03,
        "recall_at_1_iou": recall_at_1_iou_03,
    }
    _write_json(output_path, metrics)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp_dir", required=True)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--repo_root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    args = parser.parse_args()

    exp_dir = os.path.abspath(args.exp_dir)
    repo_root = os.path.abspath(args.repo_root)
    output_root = os.path.abspath(args.output_dir or os.path.join(exp_dir, "posthoc_score_variants"))
    os.makedirs(output_root, exist_ok=True)

    run_config = _load_json(os.path.join(exp_dir, "shard_0", "run_config.json"))
    substep_aggregation = run_config.get("substep_step_aggregation", "max")
    merged_score_aggregation = run_config.get("merged_segment_score_aggregation", "mean")
    video_fps = float(run_config.get("dataset_settings", {}).get("extracted_fps", 30.0))

    metrics_module = _load_goalstep_metrics_module(repo_root)

    video_payloads = []
    for path in _iter_video_result_paths(exp_dir):
        payload = _load_json(path)
        video_payloads.append((str(payload["video_id"]), payload))

    print(f"Loaded {len(video_payloads)} videos from {exp_dir}")

    summary: Dict[str, Any] = {}
    for step_to_substep_reweighting in (True, False):
        for score_source in SCORE_SOURCES:
            variant_name = (
                f"reweight_{str(step_to_substep_reweighting).lower()}__"
                f"score_{score_source}"
            )
            variant_dir = os.path.join(output_root, variant_name)
            os.makedirs(variant_dir, exist_ok=True)

            segment_results: Dict[str, List[Dict[str, Any]]] = {}
            changed_top1_total = 0
            chunk_total = 0
            refined_chunk_total = 0
            for video_id, payload in video_payloads:
                variant_chunks, changed_top1 = _variant_chunk_predictions(
                    payload["chunk_predictions"],
                    score_source=score_source,
                    step_to_substep_reweighting=step_to_substep_reweighting,
                    substep_aggregation=substep_aggregation,
                )
                changed_top1_total += changed_top1
                chunk_total += len(variant_chunks)
                refined_chunk_total += sum(
                    1 for chunk in payload["chunk_predictions"] if "substep_distribution" in chunk
                )
                segment_results[video_id] = _build_prediction_segments(
                    variant_chunks,
                    video_fps=video_fps,
                    merge_on_text=True,
                    score_aggregation=merged_score_aggregation,
                )

            _write_json(os.path.join(variant_dir, "results_segments.json"), segment_results)
            metrics_path = os.path.join(variant_dir, "ego4d_goalstep_recall_metrics.json")
            eval_summary = _evaluate_goalstep_segments(
                metrics_module=metrics_module,
                segment_results=segment_results,
                repo_root=repo_root,
                output_path=metrics_path,
            )
            variant_summary = {
                "score_source": score_source,
                "step_to_substep_reweighting": step_to_substep_reweighting,
                "substep_step_aggregation": substep_aggregation,
                "merged_segment_score_aggregation": merged_score_aggregation,
                "video_fps": video_fps,
                "videos": int(len(video_payloads)),
                "chunks": int(chunk_total),
                "refined_chunks": int(refined_chunk_total),
                "changed_refined_top1_vs_original": int(changed_top1_total),
                **eval_summary,
            }
            _write_json(os.path.join(variant_dir, "summary.json"), variant_summary)
            summary[variant_name] = variant_summary
            print(
                f"{variant_name}: R@1 IoU=0.3={100.0 * variant_summary['R@1']:.3f}% "
                f"changed_top1={changed_top1_total}"
            )

    _write_json(os.path.join(output_root, "summary.json"), summary)
    print(f"Saved posthoc summary to {os.path.join(output_root, 'summary.json')}")


if __name__ == "__main__":
    main()
