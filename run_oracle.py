"""Ground the step classifier on ground-truth segments instead of the precomputed events.

Oracle rows of Table 1: the full pipeline is `OSEC (event construction) -> event grounding
-> optional hierarchical step refinement`. This script keeps the grounding and
refinement stages byte-for-byte identical to `run_grounding.py`
(it imports and calls that script's `main()`), and replaces *only* the source of the
chunk boundaries: instead of reading the precomputed events from
`assets/events/`, chunks are cut at the ground-truth step boundaries of the dataset.
The result is an oracle-segmentation upper bound for the grounding stage.

Only the ground-truth *boundaries* are used. The ground-truth step text is never
passed to the model: the per-chunk source description is forced to the empty string,
and `--use_cc_text_for_classification` is rejected outright.

Three ways of turning ground-truth annotations into chunks are supported via
`--gt_segment_mode`:

  segments           One chunk per ground-truth step segment. Uncovered background
                     regions are never scored, so the model cannot produce
                     background false positives. Strongest oracle. (default)
  segments_with_gaps The ground-truth segments plus the uncovered gaps between them,
                     so the whole video is still covered and background regions can
                     still be predicted as steps.
  partition          Atomic partition of the video induced by every ground-truth
                     boundary. Fully covering and overlap-free, which matters on
                     HT-Step / CrossTask where a few ground-truth steps overlap.

All other flags are forwarded verbatim to `run_grounding.py`, so
outputs land in the usual `results/<dataset>/chunk_step_classifier/<model>/<exp_id>/`
layout and the existing `05_*` metric scripts consume them unchanged.

Example:
    python -u run_oracle.py \
        --dataset htstep --model_name Qwen/Qwen2.5-VL-7B-Instruct \
        --method both --refinement_trigger entropy --entropy_threshold 0.05 \
        --exp_id htstep_gt_segments_qwen25/0/shard_0
"""

import argparse
import importlib.util
import json
import math
import os
import sys
from typing import Any, Dict, List, Sequence, Tuple

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

CHUNK_CLASSIFIER_SCRIPT = os.path.join(PROJECT_ROOT, "run_grounding.py")

GT_SEGMENT_MODES = ("segments", "segments_with_gaps", "partition")

# Ground-truth steps can span minutes, so an explicit frame budget per chunk is
# mandatory here. The wrapped script defaults it to None (keep every frame).
DEFAULT_GT_MAX_FRAMES_PER_CHUNK = 16

# Value written into run configs and per-video outputs for this experiment.
GT_CHUNKING_MODE_NAME = "gt_segments"


def _load_chunk_classifier_module():
    """Import the shared chunk-step classifier, whose module name is not a valid identifier."""
    spec = importlib.util.spec_from_file_location(
        "htstep_chunk_step_classifier",
        CHUNK_CLASSIFIER_SCRIPT,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import helper script: {CHUNK_CLASSIFIER_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


H = _load_chunk_classifier_module()


def _maybe_apply_fast_scoring(module) -> bool:
    """Opt into the speed-optimized label scoring via HSD_FAST_SCORING=1.

    Swaps only `_score_video_options` for the exact-but-faster implementation in
    `hsd/fast_scoring.py`; every other stage is unchanged.
    """
    if os.environ.get("HSD_FAST_SCORING", "0") != "1":
        return False

    fast_script = os.path.join(PROJECT_ROOT, "hsd", "fast_scoring.py")
    spec = importlib.util.spec_from_file_location(
        "htstep_chunk_step_classifier_fast", fast_script
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import fast scorer: {fast_script}")
    fast_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fast_module)
    fast_module.apply_fast_scoring(module)
    return True


# ---------------------------------------------------------------------------
# Ground-truth segments -> chunk ranges
# ---------------------------------------------------------------------------

def _merge_ranges(ranges: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Merge inclusive frame ranges that overlap or touch."""
    merged: List[Tuple[int, int]] = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _complement_ranges(
    ranges: Sequence[Tuple[int, int]],
    num_frames: int,
) -> List[Tuple[int, int]]:
    """Return the inclusive frame ranges of [0, num_frames - 1] not covered by `ranges`."""
    gaps: List[Tuple[int, int]] = []
    cursor = 0
    for start, end in _merge_ranges(ranges):
        if start > cursor:
            gaps.append((cursor, start - 1))
        cursor = max(cursor, end + 1)
    if cursor <= num_frames - 1:
        gaps.append((cursor, num_frames - 1))
    return gaps


def _shape_gt_segments(
    gt_ranges: Sequence[Tuple[int, int]],
    num_frames: int,
    mode: str,
    min_segment_frames: int,
) -> List[Tuple[int, int]]:
    """Turn inclusive ground-truth frame ranges into the chunk ranges to ground on."""
    num_frames = int(num_frames)
    if num_frames <= 0:
        return []
    last_frame = num_frames - 1

    normalized = set()
    for start, end in gt_ranges:
        start, end = int(start), int(end)
        if end < start:
            continue
        start = max(0, min(start, last_frame))
        end = max(0, min(end, last_frame))
        if end < start:
            continue
        normalized.add((start, end))
    sorted_ranges = sorted(normalized)

    if mode == "partition":
        # Every ground-truth boundary becomes a cut point, so overlapping steps
        # still yield a clean, fully covering partition of the video.
        boundaries = {0, num_frames}
        for start, end in sorted_ranges:
            boundaries.add(start)
            boundaries.add(end + 1)
        ordered = sorted(b for b in boundaries if 0 <= b <= num_frames)
        shaped = [(a, b - 1) for a, b in zip(ordered, ordered[1:]) if b - 1 >= a]
    elif mode == "segments_with_gaps":
        shaped = sorted(sorted_ranges + _complement_ranges(sorted_ranges, num_frames))
    elif mode == "segments":
        shaped = list(sorted_ranges)
    else:
        raise ValueError(
            f"Unsupported gt_segment_mode '{mode}'. Expected one of {GT_SEGMENT_MODES}."
        )

    return [(start, end) for start, end in shaped if (end - start + 1) >= min_segment_frames]


class _GroundTruthChunkingMixin:
    """Reuse each dataset's caption-and-cut chunk path, fed with ground-truth boundaries.

    The parent datasets dispatch on `chunking_mode == "cc_segments"` and then call
    `_load_cc_segments` to obtain `(start_frame, end_frame, description)` triples.
    Overriding that one method swaps the segmentation source while leaving frame
    sampling, subsampling and chunk-range bookkeeping untouched.
    """

    def _configure_gt_chunking(self, gt_segment_mode: str, gt_min_segment_frames: int) -> None:
        if gt_segment_mode not in GT_SEGMENT_MODES:
            raise ValueError(
                f"Unsupported gt_segment_mode '{gt_segment_mode}'. "
                f"Expected one of {GT_SEGMENT_MODES}."
            )
        self.gt_segment_mode = str(gt_segment_mode)
        self.gt_min_segment_frames = max(1, int(gt_min_segment_frames))
        # Set after the parent __init__ so its cc_segments_root validation is skipped:
        # no caption-and-cut file is ever read in this experiment.
        self.chunking_mode = "cc_segments"

    def _groundtruth_frame_ranges(self, video_uid: str) -> List[Tuple[int, int]]:
        raise NotImplementedError

    def _video_length_frames(self, video_uid: str) -> int:
        raise NotImplementedError

    def _load_cc_segments(self, video_uid: str) -> List[Tuple[int, int, str]]:
        chunk_ranges = _shape_gt_segments(
            self._groundtruth_frame_ranges(video_uid),
            num_frames=self._video_length_frames(video_uid),
            mode=self.gt_segment_mode,
            min_segment_frames=self.gt_min_segment_frames,
        )
        if not chunk_ranges:
            raise ValueError(f"No ground-truth segments available for {video_uid}.")
        # Empty description: only the boundaries are oracle, never the step text.
        return [(int(start), int(end), "") for start, end in chunk_ranges]

    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        item["chunking_mode"] = GT_CHUNKING_MODE_NAME
        return item


def _htstep_gt_dataset_class():
    from hsd.data.htstep import HTStep

    class HTStepGroundTruthSegments(_GroundTruthChunkingMixin, HTStep):
        def __init__(self, *args, gt_segment_mode="segments", gt_min_segment_frames=1, **kwargs):
            kwargs["chunking_mode"] = "fixed"
            kwargs["cc_segments_root"] = None
            super().__init__(*args, **kwargs)
            self._configure_gt_chunking(gt_segment_mode, gt_min_segment_frames)
            self._annots_by_uid = {
                str(annot["video_uid"]): annot for annot in self.video_annots
            }

        def _groundtruth_frame_ranges(self, video_uid):
            item = self._annots_by_uid[str(video_uid)]
            fps = float(item["video_fps"])
            ranges = []
            for clip in item.get("clips", []):
                for annotation in clip.get("annotations", []):
                    for query in annotation.get("language_queries", []):
                        # Same seconds -> inclusive frame conversion as HTStep.__getitem__.
                        start = max(0, int(math.floor(float(query["clip_start_sec"]) * fps)))
                        end = max(start, int(math.ceil(float(query["clip_end_sec"]) * fps)) - 1)
                        ranges.append((start, end))
            return ranges

        def _video_length_frames(self, video_uid):
            return int(self._annots_by_uid[str(video_uid)]["video_num_frames"])

    return HTStepGroundTruthSegments


def _crosstask_gt_dataset_class():
    from hsd.data.crosstask import CrossTask

    class CrossTaskGroundTruthSegments(_GroundTruthChunkingMixin, CrossTask):
        def __init__(self, *args, gt_segment_mode="segments", gt_min_segment_frames=1, **kwargs):
            kwargs["chunking_mode"] = "fixed"
            kwargs["cc_segments_root"] = None
            super().__init__(*args, **kwargs)
            self._configure_gt_chunking(gt_segment_mode, gt_min_segment_frames)
            self._annots_by_uid = {
                str(annot["video_uid"]): annot for annot in self.video_annots
            }

        def _groundtruth_frame_ranges(self, video_uid):
            item = self._annots_by_uid[str(video_uid)]
            fps = float(item["video_fps"])
            ranges = []
            for clip in item.get("clips", []):
                for annotation in clip.get("annotations", []):
                    for query in annotation.get("language_queries", []):
                        # Same seconds -> inclusive frame conversion as CrossTask.__getitem__.
                        start = max(0, int(math.floor(float(query["clip_start_sec"]) * fps)))
                        end = max(start, int(math.ceil(float(query["clip_end_sec"]) * fps)) - 1)
                        ranges.append((start, end))
            return ranges

        def _video_length_frames(self, video_uid):
            return int(self._annots_by_uid[str(video_uid)]["video_num_frames"])

    return CrossTaskGroundTruthSegments


def _ego4dgs_gt_dataset_class():
    from hsd.data.ego4dgs import Ego4DGoalStepDataset

    class Ego4DGoalStepGroundTruthSegments(_GroundTruthChunkingMixin, Ego4DGoalStepDataset):
        def __init__(self, *args, gt_segment_mode="segments", gt_min_segment_frames=1, **kwargs):
            kwargs["chunking_mode"] = "fixed"
            kwargs["cc_segments_root"] = None
            super().__init__(*args, **kwargs)
            self._configure_gt_chunking(gt_segment_mode, gt_min_segment_frames)
            self._gt_num_frames_by_uid: Dict[str, int] = {}

        def _build_cc_chunks(self, video_uid, frames, num_frames):
            # Ego4D frame counts come from the frames (extracted folder or mp4), not the
            # annotation, so record them before _load_cc_segments needs them.
            self._gt_num_frames_by_uid[str(video_uid)] = int(num_frames)
            return super()._build_cc_chunks(video_uid, frames, num_frames)

        def _groundtruth_frame_ranges(self, video_uid):
            num_frames = self._video_length_frames(video_uid)
            annotation = self._annotations_by_uid[str(video_uid)]
            # Reuse the dataset's own deduplicated top-level step segments so the
            # chunk boundaries match the targets the grounding stage is scored on.
            _, _, groundtruth_steps_segments, _ = self._build_unique_step_candidates(
                str(video_uid),
                annotation,
                num_frames,
            )
            return [(int(seg[0]), int(seg[1])) for seg in groundtruth_steps_segments]

        def _video_length_frames(self, video_uid):
            num_frames = self._gt_num_frames_by_uid.get(str(video_uid))
            if num_frames is None:
                raise RuntimeError(
                    f"Frame count for {video_uid} is not known yet; "
                    "_build_cc_chunks must run before _load_cc_segments."
                )
            return int(num_frames)

    return Ego4DGoalStepGroundTruthSegments


# ---------------------------------------------------------------------------
# Wiring into the shared classifier
# ---------------------------------------------------------------------------

def _build_gt_dataset(
    args: argparse.Namespace,
    dataset_configs: Dict[str, Dict[str, Any]],
    gt_args: argparse.Namespace,
) -> Tuple[Any, Dict[str, Any]]:
    """Mirror of the shared `_build_dataset`, using the ground-truth-segment datasets."""
    dataset_settings = dataset_configs.get(args.dataset)
    if dataset_settings is None:
        raise ValueError(f"Dataset config file does not contain a '{args.dataset}' entry.")

    gt_kwargs = {
        "gt_segment_mode": gt_args.gt_segment_mode,
        "gt_min_segment_frames": gt_args.gt_min_segment_frames,
    }
    resolve = H._resolve_project_path

    if args.dataset == "htstep":
        dataset = _htstep_gt_dataset_class()(
            dataset_dir=resolve(dataset_settings["dataset_dir"]),
            annotations_json=resolve(dataset_settings["annotations_json"]),
            taxonomy_csv=resolve(dataset_settings["taxonomy_csv"]),
            split=dataset_settings["split"],
            result_dir=resolve(dataset_settings["result_dir"]),
            video_annots_file=resolve(dataset_settings["video_annots_file"]),
            start_idx=args.start_idx,
            end_idx=args.end_idx,
            segment_duration=dataset_settings.get("segment_duration", 2),
            sampling_fps=dataset_settings.get("sampling_fps", 2),
            store_video_segments=dataset_settings.get("store_video_segments", False),
            cc_max_frames_per_chunk=args.cc_max_frames_per_chunk,
            **gt_kwargs,
        )
    elif args.dataset == "ego4dgs":
        dataset = _ego4dgs_gt_dataset_class()(
            base_dir=resolve(dataset_settings["base_dir"]),
            annotation_root=resolve(dataset_settings["annotation_root"]),
            split=dataset_settings["split"],
            chunk_duration=args.chunk_duration,
            num_frames_per_chunk=args.num_frames_per_chunk,
            extracted_fps=dataset_settings.get("extracted_fps", 30.0),
            drop_incomplete_last_chunk=dataset_settings.get("drop_incomplete_last_chunk", True),
            sort_by_duration=args.sort_by_duration,
            max_videos=args.max_videos,
            start_idx=args.start_idx,
            end_idx=args.end_idx,
            cc_max_frames_per_chunk=args.cc_max_frames_per_chunk,
            # Frame source: "jpeg" (default, the paper's runs) or "video" (decode the mp4, no extracted frames).
            frame_source=dataset_settings.get("frame_source", "jpeg"),
            videos_dir=resolve(dataset_settings["videos_dir"]) if dataset_settings.get("videos_dir") else None,
            decode_device=dataset_settings.get("decode_device", "cpu"),
            **gt_kwargs,
        )
    elif args.dataset == "crosstask":
        dataset = _crosstask_gt_dataset_class()(
            dataset_dir=resolve(dataset_settings["dataset_dir"]),
            result_dir=resolve(dataset_settings["result_dir"]),
            root_dir=resolve(dataset_settings.get("root_dir", "data")),
            preprocess_fn=None,
            use_related=bool(dataset_settings.get("use_related", False)),
            start_idx=args.start_idx,
            end_idx=args.end_idx,
            segment_duration=dataset_settings.get("segment_duration", 2),
            sampling_fps=dataset_settings.get("sampling_fps", 2),
            video_annots_file=resolve(dataset_settings["video_annots_file"]),
            store_video_segments=dataset_settings.get("store_video_segments", False),
            split=dataset_settings.get("split", "primary"),
            video_dir_name=dataset_settings.get("video_dir_name", "videos"),
            video_csv_name=dataset_settings.get("video_csv_name", "videos.csv"),
            cc_max_frames_per_chunk=args.cc_max_frames_per_chunk,
            **gt_kwargs,
        )
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")

    runtime_dataset_settings = dict(dataset_settings)
    runtime_dataset_settings["resolved_paths"] = {
        key: resolve(value)
        for key, value in dataset_settings.items()
        if isinstance(value, str) and ("/" in value or value.startswith("."))
    }
    return dataset, runtime_dataset_settings


def _experiment_output_root(args: argparse.Namespace) -> str:
    """Recompute the output directory the wrapped script will write into."""
    return os.path.join(
        "results",
        args.dataset,
        "chunk_step_classifier",
        H._model_name_to_dirname(args.model_name),
        str(args.exp_id),
    )


def _write_gt_run_config(args: argparse.Namespace, gt_args: argparse.Namespace) -> str:
    """Persist the ground-truth-segment settings next to the shared run config."""
    output_root = _experiment_output_root(args)
    os.makedirs(output_root, exist_ok=True)
    config_path = os.path.join(output_root, "gt_segments_run_config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "chunking_mode": GT_CHUNKING_MODE_NAME,
                "gt_segment_mode": gt_args.gt_segment_mode,
                "gt_min_segment_frames": int(gt_args.gt_min_segment_frames),
                "cc_max_frames_per_chunk": args.cc_max_frames_per_chunk,
                "wrapped_script": os.path.basename(CHUNK_CLASSIFIER_SCRIPT),
                "notes": (
                    "Chunk boundaries come from ground-truth step annotations; "
                    "ground-truth step text is never shown to the model."
                ),
            },
            f,
            indent=4,
        )
    return config_path


def _strip_option(argv: List[str], option: str) -> Tuple[List[str], bool]:
    """Remove `--option value` and `--option=value` from an argv list."""
    cleaned: List[str] = []
    found = False
    skip_next = False
    for token in argv:
        if skip_next:
            skip_next = False
            continue
        if token == option:
            found = True
            skip_next = True
            continue
        if token.startswith(f"{option}="):
            found = True
            continue
        cleaned.append(token)
    return cleaned, found


def _has_option(argv: Sequence[str], option: str) -> bool:
    return any(token == option or token.startswith(f"{option}=") for token in argv)


def main() -> None:
    """Parse the ground-truth-segment options, then run the shared classifier."""
    gt_parser = argparse.ArgumentParser(
        add_help=False,
        description=(
            "Ground the chunk-step classifier on ground-truth segments instead of "
            "caption-and-cut segments. All other options are forwarded to "
            f"{os.path.basename(CHUNK_CLASSIFIER_SCRIPT)}."
        ),
    )
    gt_parser.add_argument(
        "--gt_segment_mode",
        type=str,
        default="segments",
        choices=list(GT_SEGMENT_MODES),
        help=(
            "How ground-truth annotations become chunks: 'segments' scores only the "
            "annotated steps; 'segments_with_gaps' also scores the uncovered background "
            "gaps; 'partition' cuts the whole video at every ground-truth boundary."
        ),
    )
    gt_parser.add_argument(
        "--gt_min_segment_frames",
        type=int,
        default=1,
        help="Drop ground-truth-derived chunks shorter than this many frames.",
    )
    gt_args, passthrough = gt_parser.parse_known_args()

    if gt_args.gt_min_segment_frames <= 0:
        raise SystemExit("--gt_min_segment_frames must be positive.")

    if _has_option(passthrough, "-h") or _has_option(passthrough, "--help"):
        gt_parser.print_help()
        print("\nRemaining options are forwarded to the shared classifier:\n")

    if _has_option(passthrough, "--use_cc_text_for_classification"):
        raise SystemExit(
            "--use_cc_text_for_classification is not available in this experiment: "
            "there is no caption text for ground-truth segments, and injecting the "
            "ground-truth step text would leak the label into the prompt."
        )

    # The segmentation source is fixed to the ground-truth annotations here, so any
    # caption-and-cut chunking options the caller passed would be silently ignored.
    passthrough, had_chunking_mode = _strip_option(passthrough, "--chunking_mode")
    passthrough, had_cc_root = _strip_option(passthrough, "--cc_segments_root")
    if had_chunking_mode or had_cc_root:
        print(
            "Note: --chunking_mode / --cc_segments_root are ignored; chunks are cut at "
            "ground-truth boundaries."
        )

    if not _has_option(passthrough, "--cc_max_frames_per_chunk"):
        passthrough += ["--cc_max_frames_per_chunk", str(DEFAULT_GT_MAX_FRAMES_PER_CHUNK)]

    sys.argv = [sys.argv[0]] + passthrough

    original_build_dataset = H._build_dataset

    def _patched_build_dataset(args, dataset_configs):
        dataset, runtime_dataset_settings = _build_gt_dataset(args, dataset_configs, gt_args)
        config_path = _write_gt_run_config(args, gt_args)
        print(f"Ground-truth segment configuration saved: {config_path}")
        print(
            f"Chunking on ground-truth segments (mode={gt_args.gt_segment_mode}, "
            f"min_frames={gt_args.gt_min_segment_frames})"
        )
        # Recorded by the shared script's own run_config.json, which is written next.
        args.chunking_mode = GT_CHUNKING_MODE_NAME
        return dataset, runtime_dataset_settings

    H._build_dataset = _patched_build_dataset
    if _maybe_apply_fast_scoring(H):
        print("[fast] speed-optimized label scoring enabled (HSD_FAST_SCORING=1)")
    try:
        H.main()
    finally:
        H._build_dataset = original_build_dataset


if __name__ == "__main__":
    main()
