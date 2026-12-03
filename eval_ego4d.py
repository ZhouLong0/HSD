#!/usr/bin/env python3

from collections import OrderedDict
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

def get_Y_true(T, K, video_annot, steps):
    Y_true = np.zeros([T, K], dtype=np.uint8)
    for anno in video_annot:
        step = anno["query"]
        start_t, end_t = anno["clip_start_sec"], anno["clip_end_sec"]
        Y_true[math.floor(start_t):math.ceil(end_t) + 1, steps.index(step)] = 1
    return Y_true


def get_Y_true_segments(video_annot):
    """Returns a dictionary: step index -> list of (start, end) segments."""
    clips = video_annot["clips"]
    raw_texts = [str(query["query"]) for query in clips[0]["annotations"][0]["language_queries"]]
    steps = list(dict.fromkeys(raw_texts))
    assert steps == video_annot["step_headline"]
    step_to_k = {step: k for k, step in enumerate(steps)}

    Y_true_segments = {k: [] for k in range(len(steps))}

    for clip in video_annot["clips"]:
        for annotation in clip["annotations"]:
            for lang_query in annotation["language_queries"]:
                step = lang_query["query"]
                k = step_to_k[step]
                start_t, end_t = lang_query["clip_start_sec"], lang_query["clip_end_sec"]
                Y_true_segments[k].append([start_t, end_t])
    return Y_true_segments


def get_Y_pred(T, K, pred_time):
    binary_matrix = np.zeros([T, K], dtype=np.uint8)
    binary_matrix[pred_time, np.arange(K)] = 1
    return binary_matrix


def get_recall(Y_true, Y_pred):
    recall = []
    for task in Y_true:
        ys_true = Y_true[task]
        ys_pred = Y_pred[task]

        for vid in set(ys_pred.keys()).intersection(set(ys_true.keys())):
            y_true = ys_true[vid]
            y_pred = ys_pred[vid]
            K = y_true.shape[1]
            for k in range(K):
                if y_true[:, k].sum() > 0:
                    pred_t = np.argmax(y_pred[:, k])
                    if y_true[pred_t, k] == 1:
                        recall.append(1)
                    else:
                        recall.append(0)
    return np.mean(recall)


def compute_IoU(pred, gt):
    """Compute the IoU given predicted and ground truth windows."""
    assert isinstance(pred, list) and isinstance(gt, list)
    pred_is_list = isinstance(pred[0], list)
    gt_is_list = isinstance(gt[0], list)
    if not pred_is_list:
        pred = [pred]
    if not gt_is_list:
        gt = [gt]
    pred, gt = np.array(pred), np.array(gt)
    inter_left = np.maximum(pred[:, 0, None], gt[None, :, 0])
    inter_right = np.minimum(pred[:, 1, None], gt[None, :, 1])
    inter = np.maximum(0.0, inter_right - inter_left)
    union_left = np.minimum(pred[:, 0, None], gt[None, :, 0])
    union_right = np.maximum(pred[:, 1, None], gt[None, :, 1])
    union = np.maximum(0.0, union_right - union_left)
    overlap = 1.0 * inter / union
    if not gt_is_list:
        overlap = overlap[:, 0]
    if not pred_is_list:
        overlap = overlap[0]
    return overlap


def create_target_similarity(start, end, T):
    start = torch.tensor(start)[:, None]
    end = torch.tensor(end)[:, None]
    time_axis = torch.arange(T)[None, :]
    time_mask = ((time_axis >= start) * (time_axis <= end)).bool()
    return time_mask


def load_json(path):
    with open(path, "r", encoding="utf-8") as fp:
        return json.load(fp)


def canonicalize_step_from_mapping(video_uid, original, video_to_canonical):
    video_mapping = video_to_canonical.get(video_uid, {})
    canonical = video_mapping.get(original)
    if canonical is None:
        canonical = video_mapping.get(str(original).strip())
    if canonical is None:
        canonical = " ".join(str(original).strip().lower().split())
    return canonical


def infer_fps(predictions_input, fps_override=None):
    if fps_override is not None:
        if fps_override <= 0:
            raise ValueError("--fps must be > 0")
        return float(fps_override)

    path = Path(predictions_input)
    candidates = []

    def maybe_collect(run_config_path):
        if not run_config_path.exists():
            return
        try:
            payload = load_json(run_config_path)
        except Exception:
            return
        if not isinstance(payload, dict):
            return
        dataset_settings = payload.get("dataset_settings", {})
        value = dataset_settings.get("extracted_fps", payload.get("extracted_fps"))
        if value is not None:
            candidates.append(float(value))

    if path.is_file():
        maybe_collect(path.parent / "run_config.json")
    else:
        maybe_collect(path / "run_config.json")
        for run_config_path in sorted(path.rglob("run_config.json")):
            maybe_collect(run_config_path)

    if not candidates:
        return 30.0

    base = candidates[0]
    for value in candidates[1:]:
        if abs(value - base) > 1e-6:
            print(f"[WARN] Inconsistent extracted_fps values found ({sorted(set(candidates))}). Using {base}.")
            break
    return base


def load_chunk_classifier_payloads(predictions_input):
    path = Path(predictions_input)

    if path.is_file():
        return _load_payload_file(path)

    merged_segments_path = path / "results_segments.json"
    if merged_segments_path.exists():
        return _load_payload_file(merged_segments_path)

    shard_segment_paths = sorted(path.glob("shard_*/results_segments.json"))
    if shard_segment_paths:
        return _merge_payload_files(shard_segment_paths)

    recursive_shard_segment_paths = sorted(
        p for p in path.rglob("results_segments.json") if p.parent.name.startswith("shard_")
    )
    if recursive_shard_segment_paths:
        return _merge_payload_files(recursive_shard_segment_paths)

    recursive_merged_segment_paths = sorted(
        p
        for p in path.rglob("results_segments.json")
        if not p.parent.name.startswith("shard_")
    )
    if recursive_merged_segment_paths:
        return _merge_payload_files(recursive_merged_segment_paths)

    merged_path = path / "results.json"
    if merged_path.exists():
        return _load_payload_file(merged_path)

    shard_paths = sorted(path.glob("shard_*/results.json"))
    if shard_paths:
        return _merge_payload_files(shard_paths)

    recursive_shard_paths = sorted(p for p in path.rglob("results.json") if p.parent.name.startswith("shard_"))
    if recursive_shard_paths:
        return _merge_payload_files(recursive_shard_paths)

    recursive_merged_paths = sorted(
        p
        for p in path.rglob("results.json")
        if not p.parent.name.startswith("shard_")
    )
    if recursive_merged_paths:
        return _merge_payload_files(recursive_merged_paths)

    per_video_paths = sorted(path.glob("*.json"))
    if per_video_paths:
        merged = {}
        for per_video_path in per_video_paths:
            name = per_video_path.name
            if name in {"results.json", "results_segments.json", "run_config.json", "speed_metrics.json"}:
                continue
            if name.endswith("_segments.json"):
                continue
            payload = load_json(per_video_path)
            if not isinstance(payload, dict):
                continue
            video_id = str(payload.get("video_id", per_video_path.stem))
            merged[video_id] = payload
        if merged:
            return merged

    raise FileNotFoundError(
        "No chunk-classifier outputs found. Expected results_segments.json, shard_*/results_segments.json, "
        "results.json, or a higher-level folder containing them."
    )


def _load_payload_file(path):
    payload = load_json(path)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a dict payload in {path}")
    return {str(k): v for k, v in payload.items()}


def _merge_payload_files(paths):
    merged = {}
    duplicate_video_ids = set()
    for payload_path in paths:
        for video_id, payload in _load_payload_file(payload_path).items():
            key = str(video_id)
            if key in merged:
                duplicate_video_ids.add(key)
                continue
            merged[key] = payload

    if duplicate_video_ids:
        print(
            f"[WARN] Found duplicate predictions for {len(duplicate_video_ids)} videos while merging "
            f"{len(paths)} files. Keeping the first occurrence for each duplicate."
        )

    return merged


def _get_effective_distribution(video_payload, chunk_record):
    if "refined_step_distribution" in chunk_record:
        return chunk_record["refined_step_distribution"]
    if "baseline_step_distribution" in chunk_record:
        return chunk_record["baseline_step_distribution"]

    effective_prediction = _get_effective_prediction(chunk_record)
    if not effective_prediction:
        return []

    step_candidates = video_payload.get("step_candidates", [])
    distribution = []
    matched_top = False
    predicted_step_name = str(effective_prediction.get("step_name", ""))
    predicted_step_key = str(
        effective_prediction.get("step_key", _normalize_step_text(predicted_step_name))
    )
    for candidate in step_candidates:
        step_id = candidate.get("step_id")
        step_name = candidate.get("step_name", "")
        step_key = candidate.get("step_key", _normalize_step_text(step_name))
        score = 0.0
        if (
            (
                step_id is not None
                and step_id == effective_prediction.get("step_id")
                and str(step_name) == predicted_step_name
            )
            or (
                step_key is not None
                and str(step_key) == predicted_step_key
                and str(step_name) == predicted_step_name
            )
        ):
            score = float(effective_prediction.get("score", 0.0))
            matched_top = True
        distribution.append(
            {
                "step_id": step_id,
                "step_key": step_key,
                "step_name": step_name,
                "score": score,
            }
        )

    if not matched_top and predicted_step_name:
        distribution.append(
            {
                "step_id": effective_prediction.get("step_id"),
                "step_key": effective_prediction.get("step_key", predicted_step_key),
                "step_name": predicted_step_name,
                "score": float(effective_prediction.get("score", 0.0)),
            }
        )

    return distribution


def _get_effective_prediction(chunk_record):
    if "refined_prediction" in chunk_record:
        return dict(chunk_record["refined_prediction"])
    if "baseline_prediction" in chunk_record:
        return dict(chunk_record["baseline_prediction"])
    return {}


def _build_step_lookup(steps):
    return {_normalize_step_text(step): idx for idx, step in enumerate(steps)}


def _distribution_to_step_probs(distribution, steps):
    K = len(steps)
    if K == 0:
        return np.zeros((0,), dtype=np.float32)

    step_lookup = _build_step_lookup(steps)
    probs = np.zeros((K,), dtype=np.float32)

    for entry in distribution:
        if not isinstance(entry, dict):
            continue
        raw_step_id = entry.get("step_id")
        score = float(entry.get("score", 0.0))

        step_idx = None
        if raw_step_id is not None:
            try:
                maybe_idx = int(raw_step_id)
                if 0 <= maybe_idx < K:
                    step_idx = maybe_idx
            except (TypeError, ValueError):
                step_idx = None

        if step_idx is None:
            step_name = _normalize_step_text(entry.get("step_name", ""))
            step_idx = step_lookup.get(step_name)

        if step_idx is None:
            continue

        probs[step_idx] = max(probs[step_idx], score)

    total = float(probs.sum())
    if total <= 0:
        return np.full((K,), 1.0 / K, dtype=np.float32)
    return probs / total


def _chunk_bounds_in_seconds(chunk_record, fps, T):
    start_frame = int(chunk_record["start_frame"])
    end_frame = int(chunk_record["end_frame"])
    start_sec = max(0, int(math.floor(start_frame / fps)))
    end_sec = max(start_sec + 1, int(math.ceil(end_frame / fps)))
    end_sec = min(end_sec, T)
    return start_sec, end_sec


def _segment_bounds_in_seconds(segment_record, T):
    start_sec = max(0, int(math.floor(float(segment_record["t_start"]))))
    end_sec = max(start_sec + 1, int(math.ceil(float(segment_record["t_end"]))))
    end_sec = min(end_sec, T)
    return start_sec, end_sec


def _normalize_step_text(text):
    return " ".join(str(text).strip().lower().split())


def _group_segments_by_step(video_payload, steps):
    grouped_segments = [[] for _ in range(len(steps))]
    step_lookup = {_normalize_step_text(step): idx for idx, step in enumerate(steps)}

    for segment_record in video_payload:
        if not isinstance(segment_record, dict):
            continue

        step_idx = None
        raw_step_id = segment_record.get("step_id")
        try:
            maybe_idx = int(raw_step_id)
            if 0 <= maybe_idx < len(steps):
                step_idx = maybe_idx
        except (TypeError, ValueError):
            step_idx = None

        if step_idx is None:
            step_idx = step_lookup.get(_normalize_step_text(segment_record.get("step_description", "")))
        if step_idx is None:
            continue

        grouped_segments[step_idx].append(
            {
                "start": float(segment_record["t_start"]),
                "end": float(segment_record["t_end"]),
                "score": float(segment_record.get("score", 1.0)),
            }
        )

    return grouped_segments


def _pred_time_from_grouped_segments(grouped_segments, T):
    pred_time = []
    max_time = max(int(T) - 1, 0)

    for step_segments in grouped_segments:
        if not step_segments:
            pred_time.append(0)
            continue

        best_segment = max(
            step_segments,
            key=lambda segment: (
                float(segment.get("score", 0.0)),
                -float(segment.get("start", 0.0)),
                -float(segment.get("end", 0.0)),
            ),
        )
        midpoint = int(math.floor((float(best_segment["start"]) + float(best_segment["end"])) / 2.0))
        pred_time.append(min(max(midpoint, 0), max_time))

    return pred_time


def _build_scores_from_chunk_predictions(video_payload, steps, fps, T):
    K = len(steps)
    if K == 0:
        return torch.zeros((0, T), dtype=torch.float32)

    score_sums = np.zeros((T, K), dtype=np.float32)
    counts = np.zeros((T,), dtype=np.float32)

    for chunk_record in video_payload.get("chunk_predictions", []):
        if not isinstance(chunk_record, dict):
            continue
        distribution = _get_effective_distribution(video_payload, chunk_record)
        step_probs = _distribution_to_step_probs(distribution, steps)
        if step_probs.size == 0:
            continue

        start_sec, end_sec = _chunk_bounds_in_seconds(chunk_record, fps, T)
        if end_sec <= start_sec:
            continue
        score_sums[start_sec:end_sec] += step_probs[None, :]
        counts[start_sec:end_sec] += 1.0

    default_probs = np.full((K,), 1.0 / K, dtype=np.float32)
    filled = counts > 0
    if filled.any():
        score_sums[filled] /= counts[filled, None]
    if (~filled).any():
        score_sums[~filled] = default_probs

    logits = np.log(np.clip(score_sums, 1e-8, 1.0))
    return torch.tensor(logits.T, dtype=torch.float32)


def _build_scores_from_segments(video_payload, steps, T):
    K = len(steps)
    if K == 0:
        return torch.zeros((0, T), dtype=torch.float32)

    score_sums = np.zeros((T, K), dtype=np.float32)
    counts = np.zeros((T,), dtype=np.float32)
    step_lookup = _build_step_lookup(steps)

    for segment_record in video_payload:
        if not isinstance(segment_record, dict):
            continue
        raw_step_id = segment_record.get("step_id")
        step_idx = None
        try:
            maybe_idx = int(raw_step_id)
            if 0 <= maybe_idx < K:
                step_idx = maybe_idx
        except (TypeError, ValueError):
            step_idx = None

        if step_idx is None:
            step_idx = step_lookup.get(_normalize_step_text(segment_record.get("step_description", "")))
        if step_idx is None:
            continue

        score = float(segment_record.get("score", 1.0))
        start_sec, end_sec = _segment_bounds_in_seconds(segment_record, T)
        if end_sec <= start_sec:
            continue

        score_sums[start_sec:end_sec, step_idx] = np.maximum(score_sums[start_sec:end_sec, step_idx], score)
        counts[start_sec:end_sec] += 1.0

    default_probs = np.full((K,), 1.0 / K, dtype=np.float32)
    row_sums = score_sums.sum(axis=1)
    filled = row_sums > 0
    if filled.any():
        score_sums[filled] /= row_sums[filled, None]
    if (~filled).any():
        score_sums[~filled] = default_probs

    logits = np.log(np.clip(score_sums, 1e-8, 1.0))
    return torch.tensor(logits.T, dtype=torch.float32)


def adapt_chunk_classifier_outputs(payloads, annotations, step_data, fps):
    predicted_segments = {}
    missing_payloads = []

    for annot in annotations:
        video_uid = annot["video_uid"]
        if video_uid not in step_data:
            continue

        steps = step_data[video_uid]["step_headline"]
        video_payload = payloads.get(video_uid)
        if video_payload is None:
            missing_payloads.append(video_uid)
            continue

        if isinstance(video_payload, dict) and "chunk_predictions" in video_payload:
            predicted_segments[video_uid] = [[] for _ in range(len(steps))]
        elif isinstance(video_payload, list):
            predicted_segments[video_uid] = _group_segments_by_step(video_payload, steps)
        else:
            raise ValueError(
                f"Unsupported payload schema for video {video_uid}. "
                "Expected a results.json video payload or a results_segments.json video payload."
            )

    if missing_payloads:
        print(f"[WARN] Missing predictions for {len(missing_payloads)} videos.")

    return predicted_segments


def parse_args():
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir

    parser = argparse.ArgumentParser(
        description=(
            "Run the NASVA Ego4D GoalStep recall metrics on chunk-step-classifier outputs "
            "without modifying the original metric computation."
        )
    )
    parser.add_argument(
        "--predictions_input",
        type=Path,
        required=True,
        help="Chunk-classifier results root, shard directory, results.json, or results_segments.json.",
    )
    parser.add_argument(
        "--ego4d_goalstep_step_path",
        type=Path,
        default=repo_root / "assets" / "ego4dgs" / "ego4d_goalstep_step_headlines.json",
        help="Path to ego4d_goalstep_step_headlines.json.",
    )
    parser.add_argument(
        "--annot_dir",
        type=Path,
        default=repo_root / "data" / "Ego4dgs" / "annotations",
        help="Directory containing goalstep_val.json.",
    )
    parser.add_argument(
        "--canonical_map_path",
        type=Path,
        default=repo_root / "assets" / "ego4dgs" / "ego4d_goalstep_video_to_original_to_canonical.json",
        help="Path to ego4d_goalstep_video_to_original_to_canonical.json.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help="Override the extracted FPS used to convert chunk frames to seconds.",
    )
    parser.add_argument(
        "--save_metrics_json",
        type=Path,
        default=None,
        help=(
            "Optional output path for metrics JSON. Defaults to "
            "<predictions_input>/ego4d_goalstep_recall_metrics.json or the parent folder if a file is given."
        ),
    )
    return parser.parse_args()


def resolve_metrics_output_path(predictions_input, save_metrics_json=None):
    if save_metrics_json is not None:
        return save_metrics_json

    predictions_path = Path(predictions_input)
    output_dir = predictions_path.parent if predictions_path.is_file() else predictions_path
    return output_dir / "ego4d_goalstep_recall_metrics.json"


def main():
    args = parse_args()

    ego4d_goalstep_step_path = str(args.ego4d_goalstep_step_path)
    annot_dir = str(args.annot_dir)
    canonical_map_path = str(args.canonical_map_path)

    with open(ego4d_goalstep_step_path) as fp:
        ego4d_goalstep_step_data = json.load(fp)
    with open(canonical_map_path) as fp:
        video_to_canonical = json.load(fp)

    json_fl = f"{annot_dir}/goalstep_val.json"
    annotations = json.load(open(json_fl))["videos"]

    payloads = load_chunk_classifier_payloads(args.predictions_input)
    predicted_segments = adapt_chunk_classifier_outputs(
        payloads=payloads,
        annotations=annotations,
        step_data=ego4d_goalstep_step_data,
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
            canonical = canonicalize_step_from_mapping(video_uid, original, video_to_canonical)
            assert len(canonical) > 0, "len(canonical) == 0"

            query = {
                "clip_start_sec": segment["start_time"],
                "clip_end_sec": segment["end_time"],
                "query": canonical,
                "query_original": original,
            }
            language_queries.append(query)

        steps = ego4d_goalstep_step_data[video_uid]["step_headline"]

        step2segments = {}
        for query in language_queries:
            step = query["query"]
            segment = [query["clip_start_sec"], query["clip_end_sec"]]
            step2segments.setdefault(step, []).append(segment)

        segments = predicted_segments[video_uid]
        assert len(segments) == len(steps)

        for idx, step in enumerate(steps):
            y_true_segments = step2segments[step]
            step_segments = segments[idx]
            if not step_segments:
                recall_iou.append(0)
                continue

            best_segment = max(step_segments, key=lambda segment: float(segment["score"]))
            start, end = best_segment["start"], best_segment["end"]

            overlap = compute_IoU(
                [start, end],
                y_true_segments,
            )
            recall_iou.append(int((overlap >= 0.3).any()))

    recall_at_1_iou_03 = float(np.mean(recall_iou))
    metrics = {
        "predictions_input": str(args.predictions_input),
        "evaluated_videos": int(len(predicted_segments)),
        "evaluated_step_instances": int(len(recall_iou)),
        "iou_threshold": 0.3,
        "R@1": recall_at_1_iou_03,
        "IoU3": recall_at_1_iou_03,
        "recall_at_1_iou": recall_at_1_iou_03,
    }

    print(f"Recall@1, IoU=0.3: {recall_at_1_iou_03:.4f}")

    metrics_output_path = resolve_metrics_output_path(
        predictions_input=args.predictions_input,
        save_metrics_json=args.save_metrics_json,
    )
    metrics_output_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_output_path.open("w", encoding="utf-8") as fp:
        json.dump(metrics, fp, indent=2)
    print(f"Saved metrics JSON to: {metrics_output_path}")


if __name__ == "__main__":
    main()
