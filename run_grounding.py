import argparse
import gc
import json
import math
import os
import random
import sys
import time
import warnings
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
from hsd.models import (
    SUPPORTED_VLM_MODEL_NAMES,
    VisionLanguageModel,
    validate_vision_language_model_name,
)

try:
    from typing import Literal
except ImportError:
    class _LiteralCompat:
        def __getitem__(self, _item):
            return str

    Literal = _LiteralCompat()


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATASET_CONFIG_PATH = os.path.join(
    PROJECT_ROOT,
    "configs",
    "datasets.json",
)
DEFAULT_SUBSTEPS_PATH = os.path.join(
    PROJECT_ROOT,
    "assets",
    "substeps",
    "htstep.json",
)
DEFAULT_EGO4DGS_SUBSTEPS_PATH = os.path.join(
    PROJECT_ROOT,
    "assets",
    "substeps",
    "ego4dgs.json",
)
DEFAULT_CROSSTASK_SUBSTEPS_PATH = os.path.join(
    PROJECT_ROOT,
    "assets",
    "substeps",
    "crosstask.json",
)
DEFAULT_CC_SEGMENTS_ROOT = os.path.join(
    PROJECT_ROOT,
    "assets",
    "events",
    "htstep",
    "set_b",
)
BAGLM_VSG_PROMPT_TEMPLATE = """You are watching a video segment of someone attempting to {goal}.
{context_block}What is the main action being performed in this exact moment?

Options:
{choices}

Answer with only the letter label of the correct option (e.g., A, B, ..., Z, AA, AB, etc.), with no extra text.
"""


BAGLM_VSG_SUBSTEP_PROMPT_TEMPLATE = """You are watching a video segment of someone attempting to {goal}.
{context_block}What is the main action being performed in this exact moment?
Each option contain a context and an action. Choose the option considering both the context and the action.

Options:
{choices}

Answer with only the letter label of the correct option (e.g., A, B, ..., Z, AA, AB, etc.), with no extra text.
"""

BAGLM_VSG_SUBSTEP_PROMPT_TEMPLATE_2 = """You are watching a video segment of someone attempting to {goal}.
{context_block}What is the main action being performed at this exact moment?

Each answer option is formatted as:
context: action

Select the option whose action best matches the visible action in the video.
Use the context only as a secondary helper to disambiguate between otherwise similar actions.

Options:
{choices}

Answer with only the letter label of the correct option (e.g., A, B, ..., Z, AA, AB, etc.), with no extra text.
"""

BAGLM_VSG_SUBSTEP_PROMPT_TEMPLATE_2 = """You are watching a video segment of someone attempting to {goal}.
{context_block}What is the main action being performed at this exact moment?

Each option may be formatted as:
context: action

Select the option whose action best matches the visible action in the video.
Use the context only as a secondary helper to disambiguate between otherwise similar actions.

Options:
{choices}

Answer with only the letter label of the correct option (e.g., A, B, ..., Z, AA, AB, etc.), with no extra text.
"""


CC_CONTEXT_TEMPLATE = """Additional caption-and-cut description for this exact segment:
{source_segment_text}

Use this text as supporting context together with the video frames.
"""


StepKey = Union[int, str]
SubstepsByStepId = Dict[int, List[str]]
SubstepsByStepKey = Dict[StepKey, List[str]]
SubstepsByVideoId = Dict[str, SubstepsByStepKey]
StepScoreAggregation = Literal["max", "marginalized", "mean", "logmeanexp"]
RefinementTrigger = Literal["entropy", "oracle", "always", "random", "top1_threshold"]
RefinedPredictionScoreSource = Literal[
    "current",
    "highest_substep_score",
    "softmax_weighted_substep_max",
    "softmax_weighted_substep_sum",
]


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and Torch RNGs for reproducible runs."""
    import numpy as np
    import torch

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _resolve_project_path(path: str) -> str:
    """Resolve a repo-relative path against the project root."""
    if os.path.isabs(path):
        return path
    return os.path.join(PROJECT_ROOT, path)


def _maybe_apply_fast_scoring() -> None:
    """Opt into the single-forward-pass label scoring of hsd/fast_scoring.py (HSD_FAST_SCORING=1).

    When this file is loaded by run_oracle.py it is not registered in sys.modules; run_oracle.py
    applies the fast scoring itself in that case.
    """
    if os.environ.get("HSD_FAST_SCORING", "0") != "1":
        return
    module = sys.modules.get(__name__)
    if module is None:
        return
    from hsd.fast_scoring import apply_fast_scoring

    apply_fast_scoring(module)
    print("[fast] speed-optimized label scoring enabled (HSD_FAST_SCORING=1)")


def _model_name_to_dirname(model_name: str) -> str:
    """Normalize a model identifier into a single filesystem-safe directory name."""
    return model_name.replace("/", "__").replace("\\", "__")


def _load_dataset_configs(config_path: str) -> Dict[str, Dict[str, Any]]:
    """Load the dataset config JSON and validate its top-level shape."""
    resolved_path = _resolve_project_path(config_path)
    with open(resolved_path, "r", encoding="utf-8") as f:
        configs = json.load(f)

    if not isinstance(configs, dict):
        raise ValueError("Dataset config file must contain a top-level object.")
    return configs


def _build_dataset(
    args: argparse.Namespace,
    dataset_configs: Dict[str, Dict[str, Any]],
) -> Tuple[Any, Dict[str, Any]]:
    """Instantiate the requested dataset and return it with resolved runtime settings."""
    dataset_settings = dataset_configs.get(args.dataset)
    if dataset_settings is None:
        raise ValueError(f"Dataset config file does not contain a '{args.dataset}' entry.")

    if args.dataset == "htstep":
        from hsd.data.htstep import HTStep

        dataset = HTStep(
            dataset_dir=_resolve_project_path(dataset_settings["dataset_dir"]),
            annotations_json=_resolve_project_path(dataset_settings["annotations_json"]),
            taxonomy_csv=_resolve_project_path(dataset_settings["taxonomy_csv"]),
            split=dataset_settings["split"],
            result_dir=_resolve_project_path(dataset_settings["result_dir"]),
            video_annots_file=_resolve_project_path(dataset_settings["video_annots_file"]),
            start_idx=args.start_idx,
            end_idx=args.end_idx,
            segment_duration=dataset_settings.get("segment_duration", 2),
            sampling_fps=dataset_settings.get("sampling_fps", 2),
            store_video_segments=dataset_settings.get("store_video_segments", False),
            chunking_mode=args.chunking_mode,
            cc_segments_root=_resolve_project_path(args.cc_segments_root) if args.chunking_mode == "cc_segments" else None,
            cc_max_frames_per_chunk=args.cc_max_frames_per_chunk,
        )
    elif args.dataset == "ego4dgs":
        from hsd.data.ego4dgs import Ego4DGoalStepDataset

        dataset = Ego4DGoalStepDataset(
            base_dir=_resolve_project_path(dataset_settings["base_dir"]),
            annotation_root=_resolve_project_path(dataset_settings["annotation_root"]),
            split=dataset_settings["split"],
            chunk_duration=args.chunk_duration,
            num_frames_per_chunk=args.num_frames_per_chunk,
            extracted_fps=dataset_settings.get("extracted_fps", 30.0),
            drop_incomplete_last_chunk=dataset_settings.get("drop_incomplete_last_chunk", True),
            sort_by_duration=args.sort_by_duration,
            max_videos=args.max_videos,
            start_idx=args.start_idx,
            end_idx=args.end_idx,
            chunking_mode=args.chunking_mode,
            cc_segments_root=_resolve_project_path(args.cc_segments_root) if args.chunking_mode == "cc_segments" else None,
            cc_max_frames_per_chunk=args.cc_max_frames_per_chunk,
            # Frame source: "jpeg" (default, the paper's runs) or "video" (decode the mp4, no extracted frames).
            frame_source=dataset_settings.get("frame_source", "jpeg"),
            videos_dir=_resolve_project_path(dataset_settings["videos_dir"]) if dataset_settings.get("videos_dir") else None,
            decode_device=dataset_settings.get("decode_device", "cpu"),
        )
    elif args.dataset == "crosstask":
        from hsd.data.crosstask import CrossTask

        dataset = CrossTask(
            dataset_dir=_resolve_project_path(dataset_settings["dataset_dir"]),
            result_dir=_resolve_project_path(dataset_settings["result_dir"]),
            root_dir=_resolve_project_path(dataset_settings.get("root_dir", "data")),
            preprocess_fn=None,
            use_related=bool(dataset_settings.get("use_related", False)),
            start_idx=args.start_idx,
            end_idx=args.end_idx,
            segment_duration=dataset_settings.get("segment_duration", 2),
            sampling_fps=dataset_settings.get("sampling_fps", 2),
            video_annots_file=_resolve_project_path(dataset_settings["video_annots_file"]),
            store_video_segments=dataset_settings.get("store_video_segments", False),
            split=dataset_settings.get("split", "primary"),
            video_dir_name=dataset_settings.get("video_dir_name", "videos"),
            video_csv_name=dataset_settings.get("video_csv_name", "videos.csv"),
            chunking_mode=args.chunking_mode,
            cc_segments_root=_resolve_project_path(args.cc_segments_root) if args.chunking_mode == "cc_segments" else None,
            cc_max_frames_per_chunk=args.cc_max_frames_per_chunk,
        )
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")

    runtime_dataset_settings = dict(dataset_settings)
    runtime_dataset_settings["resolved_paths"] = {
        key: _resolve_project_path(value)
        for key, value in dataset_settings.items()
        if isinstance(value, str) and ("/" in value or value.startswith("."))
    }
    return dataset, runtime_dataset_settings


def _extract_processed_frame_count(video: Dict[str, Any]) -> int:
    """Estimate how many frames were processed for one video for speed reporting."""
    chunk_ranges = video.get("chunk_ranges")
    if isinstance(chunk_ranges, list) and chunk_ranges:
        try:
            return int(max(end for _, end in chunk_ranges))
        except (TypeError, ValueError):
            pass

    chunks = video.get("chunks")
    if isinstance(chunks, list) and chunks:
        return int(sum(len(chunk) for chunk in chunks if isinstance(chunk, list)))

    return 0


def _build_model(model_name: str):
    """Create the requested vision-language model wrapper."""
    from hsd.models import build_vision_language_model

    return build_vision_language_model(model_name)


def _load_substeps_map(substeps_path: str) -> SubstepsByStepId:
    """Load a global HTStep mapping from step_id to its generated substeps."""
    with open(substeps_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Substeps file must contain a list of step entries.")

    substeps_map: SubstepsByStepId = {}
    for item in data:
        if not isinstance(item, dict):
            continue
        try:
            step_id = int(item["step_id"])
        except (KeyError, TypeError, ValueError):
            continue

        raw_substeps = item.get("substeps", [])
        if not isinstance(raw_substeps, list):
            continue

        normalized = [str(substep).strip() for substep in raw_substeps if str(substep).strip()]
        if not normalized:
            fallback_step_name = str(item.get("step_name", "")).strip()
            if fallback_step_name:
                warnings.warn(
                    f"Empty substeps list for HTStep step_id={step_id}; "
                    f"falling back to step_name='{fallback_step_name}'."
                )
                normalized = [fallback_step_name]
        substeps_map[step_id] = normalized

    return substeps_map


def _load_ego4dgs_substeps_map(substeps_path: str) -> SubstepsByVideoId:
    """Load Ego4DGS substeps grouped first by video_id and then by normalized step text."""
    with open(substeps_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    video_substeps_map: SubstepsByVideoId = {}

    def _normalize_step_key(text: Any) -> str:
        return " ".join(str(text).strip().lower().split())

    def _normalize_substeps(
        raw_substeps: Any,
        fallback_step_name: str = "",
        warning_context: str = "",
    ) -> List[str]:
        normalized = [str(substep).strip() for substep in raw_substeps if str(substep).strip()]
        if not normalized and fallback_step_name:
            context_suffix = f" ({warning_context})" if warning_context else ""
            warnings.warn(
                f"Empty substeps list for Ego4DGS step_name='{fallback_step_name}'{context_suffix}; "
                "falling back to the step name itself."
            )
            normalized = [fallback_step_name]
        return normalized

    if isinstance(data, list):
        for item in data:
            if not isinstance(item, dict):
                continue

            video_id = str(
                item.get("video_id")
                or item.get("video_uid")
                or item.get("uid")
                or ""
            ).strip()
            if not video_id:
                continue

            step_name = str(item.get("step_name", "")).strip()
            if not step_name:
                continue

            raw_substeps = item.get("substeps", [])
            if not isinstance(raw_substeps, list):
                continue

            normalized_step_key = _normalize_step_key(step_name)
            if not normalized_step_key:
                continue

            normalized = _normalize_substeps(
                raw_substeps,
                step_name,
                warning_context=f"video_id={video_id}",
            )
            video_substeps_map.setdefault(video_id, {})[normalized_step_key] = normalized
        return video_substeps_map

    if isinstance(data, dict):
        for raw_video_id, raw_value in data.items():
            video_id = str(raw_video_id).strip()
            if not video_id or not isinstance(raw_value, (dict, list)):
                continue

            per_video: SubstepsByStepKey = {}
            if isinstance(raw_value, list):
                for item in raw_value:
                    if not isinstance(item, dict):
                        continue

                    raw_substeps = item.get("substeps", [])
                    if not isinstance(raw_substeps, list):
                        continue
                    fallback_step_name = str(item.get("step_name", "")).strip()
                    normalized_step_key = _normalize_step_key(fallback_step_name)
                    if not normalized_step_key:
                        continue
                    per_video[normalized_step_key] = _normalize_substeps(
                        raw_substeps,
                        fallback_step_name,
                        warning_context=f"video_id={video_id}",
                    )
            else:
                for raw_step_key, step_payload in raw_value.items():
                    normalized_step_key = _normalize_step_key(raw_step_key)
                    fallback_step_name = ""
                    raw_substeps: Any = []
                    if isinstance(step_payload, dict):
                        raw_substeps = step_payload.get("substeps", [])
                        fallback_step_name = str(step_payload.get("step_name", "")).strip()
                    elif isinstance(step_payload, list):
                        raw_substeps = step_payload
                    else:
                        continue

                    if not isinstance(raw_substeps, list):
                        continue
                    if not normalized_step_key:
                        normalized_step_key = _normalize_step_key(fallback_step_name)
                    if not normalized_step_key:
                        continue
                    per_video[normalized_step_key] = _normalize_substeps(
                        raw_substeps,
                        fallback_step_name,
                        warning_context=f"video_id={video_id}",
                    )

            if per_video:
                video_substeps_map[video_id] = per_video

    return video_substeps_map


def _load_crosstask_substeps_map(substeps_path: str) -> SubstepsByVideoId:
    """Load CrossTask substeps grouped by task_id and normalized step text."""
    with open(substeps_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    task_substeps_map: SubstepsByVideoId = {}

    def _normalize_substeps(
        raw_substeps: Any,
        fallback_step_name: str = "",
        warning_context: str = "",
    ) -> List[str]:
        normalized = [str(substep).strip() for substep in raw_substeps if str(substep).strip()]
        if not normalized and fallback_step_name:
            context_suffix = f" ({warning_context})" if warning_context else ""
            warnings.warn(
                f"Empty substeps list for CrossTask step_name='{fallback_step_name}'{context_suffix}; "
                "falling back to the step name itself."
            )
            normalized = [fallback_step_name]
        return normalized

    if not isinstance(data, list):
        raise ValueError("CrossTask substeps file must contain a list of task-step entries.")

    for item in data:
        if not isinstance(item, dict):
            continue

        task_id = str(item.get("task_id", "")).strip()
        step_name = str(item.get("step_name", "")).strip()
        raw_substeps = item.get("substeps", [])
        if not task_id or not step_name or not isinstance(raw_substeps, list):
            continue

        step_key = _normalize_step_text_key(item.get("step_key", step_name))
        if not step_key:
            step_key = _normalize_step_text_key(step_name)
        if not step_key:
            continue

        normalized = _normalize_substeps(
            raw_substeps,
            step_name,
            warning_context=f"task_id={task_id}",
        )
        task_substeps_map.setdefault(task_id, {})[step_key] = normalized

    return task_substeps_map


def _normalize_step_text_key(text: Any) -> str:
    return " ".join(str(text).strip().lower().split())


def _build_step_candidates(
    video: Dict[str, Any],
    none_text: str,
    dataset_name: str,
) -> List[Dict[str, Any]]:
    """Build the ordered step candidate list, including the fallback none option."""
    texts = video.get("texts", [])
    candidates: List[Dict[str, Any]] = []
    if dataset_name == "ego4dgs":
        seen_step_keys = set()
        for text_item in texts:
            if isinstance(text_item, dict):
                step_text = str(text_item.get("step", "")).strip()
                goal = str(text_item.get("goal", "")).strip()
            else:
                step_text = str(text_item).strip()
                goal = ""

            normalized_step_key = _normalize_step_text_key(step_text)
            if not normalized_step_key or normalized_step_key in seen_step_keys:
                continue
            seen_step_keys.add(normalized_step_key)
            candidates.append(
                {
                    "step_id": None,
                    "step_key": normalized_step_key,
                    "step_name": step_text,
                    "goal": goal,
                }
            )
    elif dataset_name == "crosstask":
        step_ids = video.get("step_ids", [])
        if len(texts) != len(step_ids):
            raise ValueError(
                f"Mismatched candidate counts for {video.get('video_id', 'unknown')}: "
                f"{len(texts)} texts vs {len(step_ids)} ids"
            )

        seen_step_keys = set()
        for text_item, step_id in zip(texts, step_ids):
            if isinstance(text_item, dict):
                step_text = str(text_item.get("step", "")).strip()
                goal = str(text_item.get("goal", "")).strip()
            else:
                step_text = str(text_item).strip()
                goal = ""

            normalized_step_key = _normalize_step_text_key(step_text)
            if not normalized_step_key or normalized_step_key in seen_step_keys:
                continue
            seen_step_keys.add(normalized_step_key)
            candidates.append(
                {
                    "step_id": int(step_id),
                    "step_key": normalized_step_key,
                    "step_name": step_text,
                    "goal": goal,
                }
            )
    else:
        step_ids = video.get("step_ids", [])
        if len(texts) != len(step_ids):
            raise ValueError(
                f"Mismatched candidate counts for {video.get('video_id', 'unknown')}: "
                f"{len(texts)} texts vs {len(step_ids)} ids"
            )

        seen_step_ids = set()
        for text_item, step_id in zip(texts, step_ids):
            normalized_step_id = int(step_id)
            if normalized_step_id in seen_step_ids:
                continue
            seen_step_ids.add(normalized_step_id)

            if isinstance(text_item, dict):
                step_text = str(text_item.get("step", "")).strip()
                goal = str(text_item.get("goal", "")).strip()
            else:
                step_text = str(text_item).strip()
                goal = ""

            candidates.append(
                {
                    "step_id": normalized_step_id,
                    "step_key": normalized_step_id,
                    "step_name": step_text,
                    "goal": goal,
                }
            )

    candidates.append(
        {
            "step_id": None,
            "step_key": None,
            "step_name": none_text,
            "goal": candidates[0]["goal"] if candidates else "",
        }
    )
    return candidates


def _load_dataset_substeps(
    args: argparse.Namespace,
) -> Tuple[SubstepsByStepId, SubstepsByVideoId]:
    """Load the substeps file into the dataset-specific structure used at runtime."""
    htstep_substeps_by_step_id: SubstepsByStepId = {}
    ego4dgs_substeps_by_video_id: SubstepsByVideoId = {}

    if args.method not in {"entropy_substeps", "both"}:
        return htstep_substeps_by_step_id, ego4dgs_substeps_by_video_id

    if args.dataset == "ego4dgs" and args.substeps_path == DEFAULT_SUBSTEPS_PATH:
        args.substeps_path = DEFAULT_EGO4DGS_SUBSTEPS_PATH
    elif args.dataset == "crosstask" and args.substeps_path == DEFAULT_SUBSTEPS_PATH:
        args.substeps_path = DEFAULT_CROSSTASK_SUBSTEPS_PATH

    substeps_path = _resolve_project_path(args.substeps_path)
    if not os.path.exists(substeps_path):
        raise FileNotFoundError(f"Substeps file not found: {substeps_path}")

    if args.dataset == "htstep":
        htstep_substeps_by_step_id = _load_substeps_map(substeps_path)
    elif args.dataset == "ego4dgs":
        ego4dgs_substeps_by_video_id = _load_ego4dgs_substeps_map(substeps_path)
    elif args.dataset == "crosstask":
        ego4dgs_substeps_by_video_id = _load_crosstask_substeps_map(substeps_path)
    else:
        return htstep_substeps_by_step_id, ego4dgs_substeps_by_video_id

    args.substeps_path = substeps_path
    return htstep_substeps_by_step_id, ego4dgs_substeps_by_video_id


def _extract_goal_from_video(video: Dict[str, Any]) -> str:
    """Extract the procedural goal string from a dataset item."""
    direct_goal = str(video.get("goal", "")).strip()
    if direct_goal:
        return direct_goal

    texts = video.get("texts", [])
    if isinstance(texts, list) and texts:
        first_text = texts[0]
        if isinstance(first_text, dict):
            return str(first_text.get("goal", "")).strip()
    return ""


def _make_option_labels(num_options: int) -> List[str]:
    """Generate spreadsheet-style option labels: A, B, ..., Z, AA, AB, ..."""
    labels: List[str] = []
    for idx in range(num_options):
        n = idx
        chars: List[str] = []
        while True:
            n, rem = divmod(n, 26)
            chars.append(chr(ord("A") + rem))
            if n == 0:
                break
            n -= 1
        labels.append("".join(reversed(chars)))
    return labels


def _format_baglm_choices(
    choice_texts: Sequence[str],
    option_labels: Sequence[str],
) -> str:
    """Format labeled answer choices for the multiple-choice prompt."""
    return "\n".join(
        f"{label}. {choice_text}"
        for label, choice_text in zip(option_labels, choice_texts)
    )


def _normalize_scores(raw_scores: Dict[str, float], option_labels: Sequence[str]) -> Dict[str, float]:
    """Clamp raw option scores to non-negative values and normalize them to a distribution."""
    total = float(sum(max(0.0, raw_scores.get(label, 0.0)) for label in option_labels))
    if total <= 0.0:
        uniform = 1.0 / max(len(option_labels), 1)
        return {label: uniform for label in option_labels}
    return {label: max(0.0, raw_scores.get(label, 0.0)) / total for label in option_labels}


def _normalized_entropy(probabilities: Sequence[float]) -> float:
    """Compute entropy normalized to [0, 1] for a categorical distribution."""
    probs = [float(p) for p in probabilities if float(p) > 0.0]
    num_classes = len(probabilities)
    if num_classes <= 1 or not probs:
        return 0.0
    entropy = -sum(p * math.log(p) for p in probs)
    return float(entropy / math.log(num_classes))


def _save_entropy_distribution_plot(
    entropy_values: Sequence[float],
    output_root: str,
    entropy_threshold: Optional[float] = None,
    num_bins: int = 30,
) -> None:
    """Save raw baseline entropy values and, when possible, a histogram plot."""
    if not entropy_values:
        print("No baseline entropy values were collected, so no entropy plot was saved.")
        return

    entropy_values_path = os.path.join(output_root, "baseline_entropy_values.json")
    with open(entropy_values_path, "w", encoding="utf-8") as f:
        json.dump([float(value) for value in entropy_values], f, indent=4)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print(
            "matplotlib is not available, so only the raw entropy values were saved to "
            f"{entropy_values_path}"
        )
        return

    figure, axis = plt.subplots(figsize=(8, 5))
    axis.hist(
        [float(value) for value in entropy_values],
        bins=max(1, int(num_bins)),
        color="#4C78A8",
        edgecolor="black",
        alpha=0.85,
    )
    if entropy_threshold is not None:
        axis.axvline(
            float(entropy_threshold),
            color="#E45756",
            linestyle="--",
            linewidth=2.0,
            label=f"threshold = {float(entropy_threshold):.3f}",
        )
        axis.legend()

    axis.set_title("Baseline Entropy Distribution")
    axis.set_xlabel("Normalized entropy")
    axis.set_ylabel("Number of chunks")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()

    plot_path = os.path.join(output_root, "baseline_entropy_distribution.png")
    figure.savefig(plot_path, dpi=200)
    plt.close(figure)
    print(f"Saved entropy values: {entropy_values_path}")
    print(f"Saved entropy plot: {plot_path}")


def _build_context_block(source_segment_text: Optional[str] = None) -> str:
    """Render the optional caption-and-cut text block used in prompts."""
    if not source_segment_text:
        return ""
    normalized_text = str(source_segment_text).strip()
    if not normalized_text:
        return ""
    return CC_CONTEXT_TEMPLATE.format(source_segment_text=normalized_text)


def _clean_parent_step_name(step_name: Any) -> str:
    """Normalize parent-step display text for prompt concatenation."""
    cleaned = str(step_name).strip()
    if cleaned.endswith("."):
        cleaned = cleaned[:-1].rstrip()
    return cleaned


def _build_step_prompt(
    goal: str,
    candidates: Sequence[Dict[str, Any]],
    option_labels: Sequence[str],
    source_segment_text: Optional[str] = None,
) -> str:
    """Build the baseline step-classification prompt for one video chunk."""
    choice_texts = [str(candidate["step_name"]) for candidate in candidates]
    choices = _format_baglm_choices(choice_texts, option_labels)
    return BAGLM_VSG_PROMPT_TEMPLATE.format(
        goal=goal,
        context_block=_build_context_block(source_segment_text),
        choices=choices,
    )


def _build_substep_prompt(
    goal: str,
    shortlisted_steps: Sequence[Dict[str, Any]],
    substep_candidates: Sequence[Dict[str, Any]],
    option_labels: Sequence[str],
    omit_parent_prefix_for_parent_substep: bool = False,
    source_segment_text: Optional[str] = None,
) -> str:
    """Build the substep-level reranking prompt for one chunk."""
    del shortlisted_steps

    choice_texts: List[str] = []
    for candidate in substep_candidates:
        if candidate["parent_step_id"] is None:
            choice_texts.append(str(candidate["substep_text"]))
        elif (
            omit_parent_prefix_for_parent_substep
            and candidate.get("substep_source") == "parent_step"
        ):
            choice_texts.append(str(candidate["substep_text"]))
        else:
            choice_texts.append(
                f"{_clean_parent_step_name(candidate['parent_step_name'])}: {candidate['substep_text']}"
            )
    choices = _format_baglm_choices(choice_texts, option_labels)
    return BAGLM_VSG_SUBSTEP_PROMPT_TEMPLATE.format(
        goal=goal,
        context_block=_build_context_block(source_segment_text),
        choices=choices,
    )


def _score_video_options(
    model: VisionLanguageModel,
    frame_chunk: Sequence[Any],
    fps: float,
    prompt: str,
    option_labels: Sequence[str],
) -> Dict[str, float]:
    """Score option labels with the model and return a normalized probability distribution."""
    raw_scores = model.get_candidate_sequence_probs(
        frame_chunk,
        prompt,
        candidate_strings=list(option_labels),
        sample_fps=fps,
    )
    return _normalize_scores(raw_scores, option_labels)


def _sorted_distribution_entries(
    candidates: Sequence[Dict[str, Any]],
    option_labels: Sequence[str],
    label_scores: Dict[str, float],
) -> List[Dict[str, Any]]:
    """Attach scores to candidates and sort them from best to worst."""
    entries: List[Dict[str, Any]] = []
    for label, candidate in zip(option_labels, candidates):
        entries.append(
            {
                "option_id": label,
                "step_id": candidate.get("step_id"),
                "step_key": candidate.get("step_key"),
                "step_name": candidate.get("step_name"),
                "score": float(label_scores.get(label, 0.0)),
            }
        )
    entries.sort(key=lambda item: item["score"], reverse=True)
    return entries


def _print_distribution(prefix: str, entries: Sequence[Dict[str, Any]]) -> None:
    """Pretty-print a scored distribution for verbose debugging."""
    print(prefix)
    for entry in entries:
        step_identifier = entry.get("step_key", entry.get("step_id"))
        print(
            f"  {entry['option_id']}: step={step_identifier} "
            f"score={entry['score']:.6f} | {entry['step_name']}"
        )


def _select_prediction(entries: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Return the top-ranked prediction entry in a stable serializable format."""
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
    score_source: RefinedPredictionScoreSource,
) -> float:
    """Return the persisted prediction score for a refined prediction."""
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
        matching_raw_scores = [
            float(entry.get("raw_score", 0.0)) for entry in matching_substep_entries
        ]
        return float(max(matching_raw_scores))

    if score_source in {
        "softmax_weighted_substep_max",
        "softmax_weighted_substep_sum",
    }:
        all_weighted_scores = [float(entry.get("score", 0.0)) for entry in substep_distribution]
        if not all_weighted_scores:
            return current_score
        max_weighted_score = max(all_weighted_scores)
        exp_scores = [
            math.exp(weighted_score - max_weighted_score)
            for weighted_score in all_weighted_scores
        ]
        normalizer = float(sum(exp_scores))
        if normalizer <= 0.0:
            return current_score
        selected_weighted_scores = [
            float(entry.get("score", 0.0)) for entry in matching_substep_entries
        ]
        selected_softmax_scores = [
            math.exp(weighted_score - max_weighted_score) / normalizer
            for weighted_score in selected_weighted_scores
        ]
        if score_source == "softmax_weighted_substep_max":
            return float(max(selected_softmax_scores))
        return float(sum(selected_softmax_scores))

    raise ValueError(f"Unsupported refined prediction score source: {score_source}")


def _finalize_refined_prediction_score(
    prediction: Dict[str, Any],
    substep_distribution: Sequence[Dict[str, Any]],
    score_source: RefinedPredictionScoreSource,
) -> Dict[str, Any]:
    """Return a copy of the prediction with its persisted score adjusted."""
    finalized = dict(prediction)
    finalized["score"] = _resolved_prediction_score(
        prediction=prediction,
        substep_distribution=substep_distribution,
        score_source=score_source,
    )
    return finalized


def _build_none_fallback_entries(
    all_step_entries: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Return a degenerate distribution that predicts only the none class."""
    fallback_entries: List[Dict[str, Any]] = []
    for entry in all_step_entries:
        step_id = entry["step_id"]
        step_key = entry.get("step_key")
        fallback_entries.append(
            {
                "option_id": entry["option_id"],
                "step_id": step_id,
                "step_key": step_key,
                "step_name": entry["step_name"],
                "score": 1.0 if step_key is None else 0.0,
            }
        )
    fallback_entries.sort(key=lambda item: item["score"], reverse=True)
    return fallback_entries


def _build_substep_candidate_texts(
    step: Dict[str, Any],
    substeps_by_step_key: SubstepsByStepKey,
    include_step_in_substeps: bool,
) -> List[Dict[str, str]]:
    """Return generated substeps, optionally augmented with the parent step text."""
    candidate_texts: List[Dict[str, str]] = []
    seen_text_keys = set()

    for substep_text in substeps_by_step_key.get(step["step_key"], []):
        normalized_text = str(substep_text).strip()
        if not normalized_text:
            continue
        text_key = _normalize_step_text_key(normalized_text)
        if text_key in seen_text_keys:
            continue
        seen_text_keys.add(text_key)
        candidate_texts.append(
            {
                "substep_text": normalized_text,
                "substep_source": "generated_substep",
            }
        )

    if include_step_in_substeps:
        parent_step_text = str(step.get("step_name", "")).strip()
        parent_step_key = _normalize_step_text_key(parent_step_text)
        if parent_step_key and parent_step_key not in seen_text_keys:
            candidate_texts.append(
                {
                    "substep_text": parent_step_text,
                    "substep_source": "parent_step",
                }
            )

    return candidate_texts


def _get_prediction_fps(video: Dict[str, Any]) -> float:
    """Recover the fps that should be used when converting frames to seconds."""
    for key in ("video_fps", "frame_fps", "source_fps"):
        value = video.get(key)
        if value is None:
            continue
        try:
            fps = float(value)
        except (TypeError, ValueError):
            continue
        if fps > 0:
            return fps

    fps = float(video.get("fps", 0.0))
    if fps <= 0:
        raise ValueError(f"Could not determine fps for video {video.get('video_id', 'unknown')}.")
    return fps


def _classify_with_substeps(
    model: VisionLanguageModel,
    frame_chunk: Sequence[Any],
    fps: float,
    goal: str,
    all_step_entries: Sequence[Dict[str, Any]],
    shortlisted_steps: Sequence[Dict[str, Any]],
    substeps_by_step_key: SubstepsByStepKey,
    none_text: str,
    include_none_option: bool,
    verbose: bool,
    step_score_aggregation: StepScoreAggregation,
    step_to_substep_reweighting: bool,
    include_step_in_substeps: bool,
    omit_parent_prefix_for_parent_substep: bool,
    fallback_scores_by_step_key: Optional[Dict[Optional[StepKey], float]] = None,    # original scores
    source_segment_text: Optional[str] = None,
) -> Tuple[bool, List[Dict[str, Any]], Optional[List[Dict[str, Any]]]]:
    """Score substep options, then rank parent steps directly from those substeps."""
    if not shortlisted_steps:
        if verbose:
            print("  Skipping substep stage: no shortlisted steps were available for reranking.")
        return False, _build_none_fallback_entries(all_step_entries), None

    substep_candidates: List[Dict[str, Any]] = []
    for step in shortlisted_steps:
        for substep_candidate in _build_substep_candidate_texts(
            step,
            substeps_by_step_key,
            include_step_in_substeps,
        ):
            substep_candidates.append(
                {
                    "parent_step_id": step["step_id"],
                    "parent_step_key": step["step_key"],
                    "parent_step_name": step["step_name"],
                    "substep_text": substep_candidate["substep_text"],
                    "substep_source": substep_candidate["substep_source"],
                }
            )

    if not substep_candidates:
        if verbose:
            print("  Skipping substep stage: shortlisted steps had no substep candidates.")
        return False, _build_none_fallback_entries(all_step_entries), None

    if include_none_option:
        substep_candidates.append(
            {
                "parent_step_id": None,
                "parent_step_key": None,
                "parent_step_name": none_text,
                "substep_text": none_text,
                "substep_source": "none_option",
            }
        )

    option_labels = _make_option_labels(len(substep_candidates))
    prompt = _build_substep_prompt(
        goal,
        shortlisted_steps,
        substep_candidates,
        option_labels,
        omit_parent_prefix_for_parent_substep=omit_parent_prefix_for_parent_substep,
        source_segment_text=source_segment_text,
    )
    label_scores = _score_video_options(model, frame_chunk, fps, prompt, option_labels)

    substep_distribution: List[Dict[str, Any]] = []
    parent_scores: Dict[Optional[StepKey], List[float]] = {}
    for label, candidate in zip(option_labels, substep_candidates):
        parent_step_key = candidate["parent_step_key"]
        raw_score = float(label_scores.get(label, 0.0))
        parent_step_score = 1.0
        if step_to_substep_reweighting and fallback_scores_by_step_key is not None:
            parent_step_score = float(fallback_scores_by_step_key.get(parent_step_key, 0.0))
        score = raw_score * parent_step_score
        # Keep both the per-substep scores for logging and the grouped scores for aggregation.
        parent_scores.setdefault(parent_step_key, []).append(score)
        substep_distribution.append(
            {
                "option_id": label,
                "parent_step_id": candidate["parent_step_id"],
                "parent_step_key": parent_step_key,
                "parent_step_name": candidate["parent_step_name"],
                "substep_text": candidate["substep_text"],
                "substep_source": candidate["substep_source"],
                "raw_score": raw_score,
                "parent_step_score": parent_step_score,
                "score": score,
            }
        )
    substep_distribution.sort(key=lambda item: item["score"], reverse=True)

    if verbose:
        print("  Substep scores:")
        for entry in substep_distribution:
            if entry["parent_step_id"] is None:
                displayed_choice_text = str(entry["substep_text"])
            elif (
                omit_parent_prefix_for_parent_substep
                and entry.get("substep_source") == "parent_step"
            ):
                displayed_choice_text = str(entry["substep_text"])
            else:
                displayed_choice_text = (
                    f"{_clean_parent_step_name(entry['parent_step_name'])}: {entry['substep_text']}"
                )
            print(
                f"    {entry['option_id']}: parent={entry['parent_step_key']} "
                f"score={entry['score']:.6f} "
                f"(raw={entry['raw_score']:.6f}, parent={entry['parent_step_score']:.6f}) | "
                f"{displayed_choice_text} [{entry['substep_source']}]"
            )

    aggregated_parent_scores: Dict[Optional[StepKey], float] = {}
    for parent_step_key, scores in parent_scores.items():
        # "max" keeps the strongest matching substep, while the other modes
        # trade off spike robustness against support from multiple substeps.
        if step_score_aggregation == "marginalized":
            aggregated_parent_scores[parent_step_key] = float(sum(scores))
        elif step_score_aggregation == "mean":
            aggregated_parent_scores[parent_step_key] = float(sum(scores) / len(scores))
        elif step_score_aggregation == "logmeanexp":
            max_score = max(scores)
            exp_scores = [math.exp(score - max_score) for score in scores]
            aggregated_parent_scores[parent_step_key] = float(
                max_score + math.log(sum(exp_scores)) - math.log(len(scores))
            )
        elif step_score_aggregation == "max":
            aggregated_parent_scores[parent_step_key] = float(max(scores))
        else:
            raise ValueError(f"Unsupported substep step-score aggregation: {step_score_aggregation}")

    entry_by_step_key = {entry.get("step_key"): entry for entry in all_step_entries}
    refined_entries: List[Dict[str, Any]] = []
    for parent_step_key, refined_score in aggregated_parent_scores.items():
        parent_entry = entry_by_step_key.get(parent_step_key)
        if parent_entry is None:
            continue
        refined_entries.append(
            {
                "option_id": parent_entry["option_id"],
                "step_id": parent_entry["step_id"],
                "step_key": parent_entry.get("step_key"),
                "step_name": parent_entry["step_name"],
                "score": float(refined_score),
            }
        )

    refined_entries.sort(key=lambda item: item["score"], reverse=True)
    return True, refined_entries, substep_distribution


def _rerank_with_substeps(
    model: VisionLanguageModel,
    frame_chunk: Sequence[Any],
    fps: float,
    goal: str,
    baseline_entries: Sequence[Dict[str, Any]],
    baseline_scores_by_step_key: Dict[Optional[StepKey], float],
    substeps_by_step_key: SubstepsByStepKey,
    top_k_steps: int,
    none_text: str,
    verbose: bool,
    step_score_aggregation: StepScoreAggregation,
    step_to_substep_reweighting: bool,
    include_step_in_substeps: bool,
    omit_parent_prefix_for_parent_substep: bool,
    source_segment_text: Optional[str] = None,
) -> Tuple[bool, List[Dict[str, Any]], Optional[List[Dict[str, Any]]]]:
    """Run substep reranking on top-k baseline steps with available substep candidates."""
    top_k_baseline_entries = list(baseline_entries[:top_k_steps])
    include_none_option = any(entry.get("step_key") is None for entry in top_k_baseline_entries)

    shortlisted_steps: List[Dict[str, Any]] = []
    for entry in baseline_entries:
        step_key = entry.get("step_key")
        if step_key is None:
            continue
        if not include_step_in_substeps and not substeps_by_step_key.get(step_key):
            continue
        shortlisted_steps.append(
            {
                "step_id": entry["step_id"],
                "step_key": step_key,
                "step_name": str(entry["step_name"]),
            }
        )
        if len(shortlisted_steps) >= top_k_steps:
            break

    if verbose and not shortlisted_steps:
        print("  Skipping substep rerank: no top baseline steps had substep candidates.")

    return _classify_with_substeps(
        model=model,
        frame_chunk=frame_chunk,
        fps=fps,
        goal=goal,
        all_step_entries=baseline_entries,
        shortlisted_steps=shortlisted_steps,
        substeps_by_step_key=substeps_by_step_key,
        none_text=none_text,
        include_none_option=include_none_option,
        verbose=verbose,
        step_score_aggregation=step_score_aggregation,
        step_to_substep_reweighting=step_to_substep_reweighting,
        include_step_in_substeps=include_step_in_substeps,
        omit_parent_prefix_for_parent_substep=omit_parent_prefix_for_parent_substep,
        fallback_scores_by_step_key=baseline_scores_by_step_key,
        source_segment_text=source_segment_text,
    )


def _refine_with_random_alternative(
    baseline_entries: Sequence[Dict[str, Any]],
    baseline_prediction: Dict[str, Any],
    random_refinement_rng: random.Random,
    verbose: bool,
) -> Tuple[bool, Dict[str, Any], Dict[str, Any]]:
    """Pick a random non-top1 baseline step as a refinement ablation."""
    baseline_step_key = baseline_prediction.get("step_key")
    alternative_entries = [
        dict(entry)
        for entry in baseline_entries
        if entry.get("step_key") != baseline_step_key
    ]

    metadata: Dict[str, Any] = {
        "refinement_backend": "random_refinement",
        "random_refinement_candidate_count": int(len(alternative_entries)),
    }
    if not alternative_entries:
        metadata["random_refinement_reason"] = "no_alternative_steps_available"
        if verbose:
            print("  Skipping random refinement: no alternative steps were available.")
        return False, {}, metadata

    selected_index = int(random_refinement_rng.randrange(len(alternative_entries)))
    refined_prediction = dict(alternative_entries[selected_index])
    selected_baseline_rank = next(
        (
            idx + 1
            for idx, entry in enumerate(baseline_entries)
            if entry.get("step_key") == refined_prediction.get("step_key")
        ),
        None,
    )
    metadata.update(
        {
            "random_refinement_reason": "sampled_alternative_step",
            "random_refinement_selected_index": selected_index,
            "random_refinement_selected_baseline_rank": selected_baseline_rank,
            "random_refinement_selected_step_key": refined_prediction.get("step_key"),
            "random_refinement_selected_step_name": str(
                refined_prediction.get("step_name", "")
            ),
        }
    )

    if verbose:
        print(
            "  Random refinement selected "
            f"{refined_prediction.get('step_name', '')!r} "
            f"(baseline_rank={selected_baseline_rank}, "
            f"candidate_index={selected_index}/{len(alternative_entries) - 1})"
        )

    return True, refined_prediction, metadata


def _groundtruth_steps(video: Dict[str, Any]) -> List[Tuple[int, int, str, int]]:
    """Extract ground-truth step segments in a uniform tuple format."""
    groundtruth: List[Tuple[int, int, str, int]] = []
    for segment in video.get("groundtruth_steps_segments", []):
        if len(segment) < 4:
            continue
        start, end, text, step_id = segment[:4]
        groundtruth.append((int(start), int(end), str(text), int(step_id)))
    return groundtruth


def _intervals_overlap(a0: int, a1: int, b0: int, b1: int) -> bool:
    """Return True when two inclusive frame ranges overlap."""
    return max(int(a0), int(b0)) <= min(int(a1), int(b1))


def _groundtruth_step_key_for_dataset(
    dataset_name: str,
    step_text: str,
    step_id: int,
) -> Optional[StepKey]:
    """Convert a GT segment into the same key space used by predictions."""
    if dataset_name in {"ego4dgs", "crosstask"}:
        normalized_text = _normalize_step_text_key(step_text)
        if normalized_text:
            return normalized_text
    return int(step_id)


def _active_groundtruth_steps_for_chunk(
    video: Dict[str, Any],
    dataset_name: str,
    start_frame: int,
    end_frame: int,
) -> List[Dict[str, Any]]:
    """Return the unique GT steps active in one chunk."""
    active_steps: List[Dict[str, Any]] = []
    seen_step_keys = set()

    for seg_start, seg_end, step_text, step_id in _groundtruth_steps(video):
        if not _intervals_overlap(start_frame, end_frame, seg_start, seg_end):
            continue

        step_key = _groundtruth_step_key_for_dataset(dataset_name, step_text, step_id)
        if step_key in seen_step_keys:
            continue
        seen_step_keys.add(step_key)
        active_steps.append(
            {
                "step_key": step_key,
                "step_id": int(step_id),
                "step_name": str(step_text),
            }
        )

    return active_steps


def _prediction_matches_active_groundtruth(
    prediction: Dict[str, Any],
    active_groundtruth_steps: Sequence[Dict[str, Any]],
) -> bool:
    """Check whether the baseline top-1 is correct under the oracle definition."""
    prediction_step_key = prediction.get("step_key")
    if prediction_step_key is None:
        return len(active_groundtruth_steps) == 0

    active_step_keys = {step["step_key"] for step in active_groundtruth_steps}
    return prediction_step_key in active_step_keys


def _baseline_score_summary(
    baseline_entries: Sequence[Dict[str, Any]],
) -> Dict[str, float]:
    """Return compact baseline-score features for offline trigger analysis."""
    top1_score = float(baseline_entries[0]["score"]) if baseline_entries else 0.0
    top2_score = float(baseline_entries[1]["score"]) if len(baseline_entries) > 1 else 0.0
    return {
        "baseline_top1_score": top1_score,
        "baseline_top2_score": top2_score,
        "baseline_top1_top2_margin": float(top1_score - top2_score),
    }


def _decide_substep_refinement(
    refinement_trigger: RefinementTrigger,
    baseline_prediction: Dict[str, Any],
    entropy_value: float,
    entropy_threshold: float,
    random_trigger_probability: float,
    baseline_top1_score: float,
    top1_threshold: float,
    skip_substep_refinement_when_top1_background: bool,
    active_groundtruth_steps: Optional[Sequence[Dict[str, Any]]] = None,
    random_trigger_rng: Optional[random.Random] = None,
) -> Tuple[bool, Dict[str, Any]]:
    """Decide whether substep reranking should run for this chunk."""
    trigger_metadata: Dict[str, Any] = {
        "refinement_trigger": str(refinement_trigger),
        "refinement_trigger_reason": "",
    }

    skip_for_top1_background = (
        bool(skip_substep_refinement_when_top1_background)
        and baseline_prediction.get("step_key") is None
    )
    if skip_for_top1_background:
        trigger_metadata["refinement_trigger_reason"] = "top1_background_skip_enabled"
        return False, trigger_metadata

    if refinement_trigger == "always":
        trigger_metadata["refinement_trigger_reason"] = "always_trigger_enabled"
        return True, trigger_metadata

    if refinement_trigger == "oracle":
        active_steps = list(active_groundtruth_steps or [])
        baseline_matches_gt = _prediction_matches_active_groundtruth(
            baseline_prediction,
            active_steps,
        )
        trigger_metadata["oracle_active_groundtruth_steps"] = active_steps
        trigger_metadata["baseline_matches_gt"] = bool(baseline_matches_gt)
        if baseline_matches_gt:
            trigger_metadata["refinement_trigger_reason"] = "baseline_matches_groundtruth"
            return False, trigger_metadata
        trigger_metadata["refinement_trigger_reason"] = "baseline_mismatches_groundtruth"
        return True, trigger_metadata

    if refinement_trigger == "random":
        rng = random_trigger_rng if random_trigger_rng is not None else random
        random_draw = float(rng.random())
        trigger_metadata["random_trigger_probability"] = float(random_trigger_probability)
        trigger_metadata["random_trigger_draw"] = random_draw
        if random_draw < float(random_trigger_probability):
            trigger_metadata["refinement_trigger_reason"] = "random_draw_below_probability"
            return True, trigger_metadata
        trigger_metadata["refinement_trigger_reason"] = "random_draw_above_or_equal_probability"
        return False, trigger_metadata

    if refinement_trigger == "top1_threshold":
        if float(baseline_top1_score) <= float(top1_threshold):
            trigger_metadata["refinement_trigger_reason"] = "top1_score_below_or_equal_threshold"
            return True, trigger_metadata
        trigger_metadata["refinement_trigger_reason"] = "top1_score_above_threshold"
        return False, trigger_metadata

    if float(entropy_value) >= float(entropy_threshold):
        trigger_metadata["refinement_trigger_reason"] = "entropy_above_threshold"
        return True, trigger_metadata

    trigger_metadata["refinement_trigger_reason"] = "entropy_below_threshold"
    return False, trigger_metadata


def _get_effective_chunk_prediction(chunk_record: Dict[str, Any]) -> Dict[str, Any]:
    """Prefer refined predictions when present, otherwise fall back to baseline ones."""
    if "refined_prediction" in chunk_record:
        return dict(chunk_record["refined_prediction"])
    return dict(chunk_record["baseline_prediction"])


def _build_prediction_segments(
    chunk_predictions: Sequence[Dict[str, Any]],
    video_fps: float,
    merge_on_text: bool = False,
    score_aggregation: str = "mean",
) -> List[Dict[str, Any]]:
    """Merge chunk-level predictions into longer temporal step segments."""
    segments: List[Dict[str, Any]] = []
    current: Optional[Dict[str, Any]] = None

    for chunk_record in chunk_predictions:
        prediction = _get_effective_chunk_prediction(chunk_record)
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

        if step_id is None:
            normalized_step_id = None
        else:
            normalized_step_id = int(step_id)

        start_frame = int(chunk_record["start_frame"])
        end_frame = int(chunk_record["end_frame"])
        score = float(prediction.get("score", 0.0))

        # Keep extending the active segment while adjacent chunks agree on the merge key.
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
            step_key_score_sums = current["_step_key_score_sums"]
            if step_key is not None:
                step_key_score_sums[step_key] = (
                    float(step_key_score_sums.get(step_key, 0.0)) + score
                )

    if current is not None:
        segments.append(current)

    for segment in segments:
        step_key_score_sums = segment.pop("_step_key_score_sums", {})
        segment.pop("_merge_key", None)
        # When step ids are available, choose the id that accumulated the most support.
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
            raise ValueError(
                f"Unsupported merged segment score aggregation: {score_aggregation}"
            )

    return segments


def main() -> None:
    """Run chunk-level classification and optional substep reranking over a dataset split."""
    parser = argparse.ArgumentParser(
        description="Classify video chunks over candidate procedural steps, with optional trigger-based substep reranking."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="htstep",
        choices=["htstep", "ego4dgs"],
        help="Dataset to evaluate with the shared chunk-step classifier.",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="Qwen/Qwen2.5-VL-7B-Instruct",
        help=(
            "Vision-language model name. Supported remote names: "
            f"{', '.join(SUPPORTED_VLM_MODEL_NAMES)}. Local checkpoint directories are also accepted."
        ),
    )
    parser.add_argument(
        "--dataset_config",
        type=str,
        default=DEFAULT_DATASET_CONFIG_PATH,
        help="Path to the dataset configuration JSON.",
    )
    parser.add_argument(
        "--chunk_duration",
        type=float,
        default=2.0,
        help="Chunk duration in seconds for ego4dgs when --chunking_mode fixed.",
    )
    parser.add_argument(
        "--num_frames_per_chunk",
        type=int,
        default=4,
        help="Number of sampled frames per chunk for ego4dgs.",
    )
    parser.add_argument(
        "--sort_by_duration",
        type=str,
        default=None,
        choices=["short_to_long", "long_to_short"],
        help="Ordering for ego4dgs videos before slicing.",
    )
    parser.add_argument(
        "--chunking_mode",
        type=str,
        default="fixed",
        choices=["fixed", "cc_segments"],
        help="Use the default fixed 2-second chunks or regroup the sampled frames using caption-and-cut segments.",
    )
    parser.add_argument(
        "--cc_segments_root",
        type=str,
        default=DEFAULT_CC_SEGMENTS_ROOT,
        help="Folder containing caption-and-cut per-video json files used when --chunking_mode cc_segments.",
    )
    parser.add_argument(
        "--cc_max_frames_per_chunk",
        type=int,
        default=None,
        help="Optional max number of sampled frames kept from each CC segment. Longer segments are uniformly subsampled.",
    )
    parser.add_argument(
        "--use_cc_text_for_classification",
        action="store_true",
        help="If set, include the caption-and-cut segment description in the classification prompt when available.",
    )
    parser.add_argument(
        "--substeps_path",
        type=str,
        default=DEFAULT_SUBSTEPS_PATH,
        help="Path to the generated substeps JSON used by refinement.",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="both",
        choices=["baseline", "entropy_substeps", "both"],
        help="Whether to save only baseline classification, only entropy-substep reranking, or both.",
    )
    parser.add_argument("--exp_id", type=str, default=datetime.now().strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--start_idx", type=int, default=0, help="Inclusive start index for dataset slicing")
    parser.add_argument("--end_idx", type=int, default=1000000, help="Exclusive end index for dataset slicing")
    parser.add_argument("--max_videos", type=int, default=None, help="Optional cap on the number of videos to process")
    parser.add_argument(
        "--entropy_threshold",
        type=float,
        default=0.7,
        help="Normalized entropy threshold above which substep reranking is applied when --refinement_trigger entropy.",
    )
    parser.add_argument(
        "--random_trigger_probability",
        type=float,
        default=0.5,
        help="Bernoulli probability used to trigger substep reranking when --refinement_trigger random.",
    )
    parser.add_argument(
        "--random_trigger_nseeds",
        type=int,
        default=1,
        help="Number of random-trigger seed replicas requested for this experiment; recorded in the run config.",
    )
    parser.add_argument(
        "--top1_threshold",
        type=float,
        default=0.5,
        help="Baseline top-1 score threshold at or below which substep reranking is applied when --refinement_trigger top1_threshold.",
    )
    parser.add_argument(
        "--refinement_trigger",
        type=str,
        default="entropy",
        choices=["entropy", "oracle", "always", "random", "top1_threshold"],
        help="Trigger used to decide whether baseline predictions should enter substep refinement under --method both.",
    )
    parser.add_argument(
        "--top_k_steps",
        type=int,
        default=3,
        help="Number of top baseline step candidates to send to the substep reranker.",
    )
    parser.add_argument(
        "--substep_step_aggregation",
        type=str,
        default="max",
        choices=["max", "marginalized", "mean", "logmeanexp"],
        help=(
            "How to convert scored substeps back into a step score: max, sum "
            "('marginalized'), mean, or logsumexp(score) - log(n_substeps) "
            "('logmeanexp')."
        ),
    )
    parser.add_argument(
        "--refined_prediction_score_source",
        type=str,
        default="current",
        choices=[
            "current",
            "highest_substep_score",
            "softmax_weighted_substep_max",
            "softmax_weighted_substep_sum",
        ],
        help=(
            "How to persist the score of a refined prediction: keep the current reranked "
            "parent-step score; replace it with the highest raw substep score for the "
            "selected parent step; or softmax the weighted substep scores and keep either "
            "the max or sum of the selected parent step's softmax mass."
        ),
    )
    parser.add_argument(
        "--random_refinement",
        action="store_true",
        help=(
            "If set, whenever trigger-based refinement fires under --method both, "
            "skip the substep stage and instead replace the baseline top-1 with a "
            "uniformly sampled alternative step."
        ),
    )
    parser.add_argument(
        "--merged_segment_score_aggregation",
        type=str,
        default="mean",
        choices=["mean", "max"],
        help="How to pool chunk scores when adjacent chunks are merged into a temporal segment.",
    )
    parser.add_argument(
        "--step_to_substep_reweighting",
        action="store_true",
        help=(
            "If set, multiply each scored substep by its parent step score before aggregating "
            "substeps back into step scores."
        ),
    )
    parser.add_argument(
        "--include_step_in_substeps",
        action="store_true",
        help=(
            "If set, add each parent step text itself as an extra substep-level option "
            "during substep refinement."
        ),
    )
    parser.add_argument(
        "--omit_parent_prefix_for_parent_substep",
        action="store_true",
        help=(
            "If set, when --include_step_in_substeps adds the parent step itself as a "
            "substep option, render that choice as just the step text instead of "
            "'parent: parent'."
        ),
    )
    parser.add_argument(
        "--skip_substep_refinement_when_top1_background",
        "--skip_substep_refinement_when_top1_none",
        dest="skip_substep_refinement_when_top1_background",
        action="store_true",
        help=(
            "If set, skip trigger-driven substep refinement when the baseline "
            "top-1 prediction is the background / none-of-the-above class."
        ),
    )
    parser.add_argument(
        "--none_text",
        type=str,
        default="None of the Above",
        help="Text used for the fallback class.",
    )
    parser.add_argument(
        "--plot_entropy_distribution",
        action="store_true",
        default=True,
        help="If set, save a histogram of baseline entropy values in the experiment folder.",
    )
    parser.add_argument(
        "--entropy_plot_bins",
        type=int,
        default=30,
        help="Number of histogram bins to use for the saved baseline entropy plot.",
    )
    parser.add_argument("--verbose", action="store_true")

    # Parse CLI arguments, validate the most important numeric constraints,
    # and seed all relevant RNGs before any dataset/model work starts.
    args = parser.parse_args()
    _maybe_apply_fast_scoring()
    torch = __import__("torch")
    validate_vision_language_model_name(args.model_name)

    if args.top_k_steps <= 0:
        raise ValueError("--top_k_steps must be positive.")
    if args.chunk_duration <= 0:
        raise ValueError("--chunk_duration must be positive.")
    if args.num_frames_per_chunk <= 0:
        raise ValueError("--num_frames_per_chunk must be positive.")
    if not (0.0 <= args.entropy_threshold <= 1.0):
        raise ValueError("--entropy_threshold must be in [0, 1].")
    if args.cc_max_frames_per_chunk is not None and args.cc_max_frames_per_chunk <= 0:
        raise ValueError("--cc_max_frames_per_chunk must be positive when provided.")
    if args.entropy_plot_bins <= 0:
        raise ValueError("--entropy_plot_bins must be positive.")
    if not (0.0 <= args.random_trigger_probability <= 1.0):
        raise ValueError("--random_trigger_probability must be in [0, 1].")
    if args.random_trigger_nseeds <= 0:
        raise ValueError("--random_trigger_nseeds must be positive.")
    set_seed(args.seed)

    model = _build_model(args.model_name)

    # Build the dataset instance from the shared JSON config so the same
    # classifier can run on HTStep and Ego4DGS with one entry point.
    dataset_configs = _load_dataset_configs(args.dataset_config)
    dataset, runtime_dataset_settings = _build_dataset(args, dataset_configs)

    # Load generated substeps only when a substep-based method is requested.
    # HTStep uses one global map, while Ego4DGS keeps substeps per video.
    htstep_substeps_by_step_id, ego4dgs_substeps_by_video_id = _load_dataset_substeps(args)

    print(f"Initializing model interface for {args.model_name}...")
    model = _build_model(args.model_name)

    # Resolve the output directory once up front and save the full runtime
    # configuration so each experiment can be reproduced later.
    model_output_dir = _model_name_to_dirname(args.model_name)
    exp_output_root = os.path.join(
        "results",
        args.dataset,
        "chunk_step_classifier",
        model_output_dir,
        str(args.exp_id),
    )
    os.makedirs(exp_output_root, exist_ok=True)

    config_dump = {
        "exp_id": args.exp_id,
        "model_name": args.model_name,
        "seed": args.seed,
        "dataset": args.dataset,
        "dataset_config_path": _resolve_project_path(args.dataset_config),
        "dataset_settings": runtime_dataset_settings,
        "chunking_mode": args.chunking_mode,
        "cc_segments_root": _resolve_project_path(args.cc_segments_root) if args.chunking_mode == "cc_segments" else None,
        "cc_max_frames_per_chunk": args.cc_max_frames_per_chunk,
        "use_cc_text_for_classification": bool(args.use_cc_text_for_classification),
        "substeps_path": getattr(args, "substeps_path", None),
        "chunk_duration": args.chunk_duration,
        "num_frames_per_chunk": args.num_frames_per_chunk,
        "sort_by_duration": args.sort_by_duration if args.dataset == "ego4dgs" else None,
        "method": args.method,
        "refinement_trigger": args.refinement_trigger,
        "entropy_threshold": args.entropy_threshold,
        "random_trigger_probability": args.random_trigger_probability,
        "random_trigger_nseeds": args.random_trigger_nseeds,
        "top1_threshold": args.top1_threshold,
        "top_k_steps": args.top_k_steps,
        "substep_step_aggregation": args.substep_step_aggregation,
        "refined_prediction_score_source": args.refined_prediction_score_source,
        "random_refinement": bool(args.random_refinement),
        "merged_segment_score_aggregation": args.merged_segment_score_aggregation,
        "step_to_substep_reweighting": bool(args.step_to_substep_reweighting),
        "include_step_in_substeps": bool(args.include_step_in_substeps),
        "omit_parent_prefix_for_parent_substep": bool(args.omit_parent_prefix_for_parent_substep),
        "step_prompt_template": BAGLM_VSG_PROMPT_TEMPLATE,
        "substep_prompt_template": BAGLM_VSG_SUBSTEP_PROMPT_TEMPLATE,
        "cc_context_template": CC_CONTEXT_TEMPLATE,
        "skip_substep_refinement_when_top1_background": bool(
            args.skip_substep_refinement_when_top1_background
        ),
        "skip_substep_refinement_when_top1_none": bool(
            args.skip_substep_refinement_when_top1_background
        ),
        "none_text": args.none_text,
        "plot_entropy_distribution": bool(args.plot_entropy_distribution),
        "entropy_plot_bins": args.entropy_plot_bins,
        "start_idx": args.start_idx,
        "end_idx": args.end_idx,
        "max_videos": args.max_videos,
    }

    print(f"Configuration for this run:\n{json.dumps(config_dump, indent=4)}")

    with open(os.path.join(exp_output_root, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(config_dump, f, indent=4)

    total_videos = len(dataset)
    if args.max_videos is not None:
        total_videos = min(total_videos, int(args.max_videos))
    print(f"Running on {total_videos} videos")

    all_results: Dict[str, Any] = {}
    all_segment_results: Dict[str, Any] = {}
    per_video_processing_times: List[float] = []
    per_video_fps: List[float] = []
    total_processed_frames = 0
    baseline_entropy_values: List[float] = []
    trigger_rng = random.Random(args.seed)
    refinement_rng = random.Random(args.seed + 1)
    total_baseline_correct_chunks = 0
    total_baseline_wrong_chunks = 0
    per_video_baseline_chunk_summary: Dict[str, Dict[str, int]] = {}

    for idx in range(total_videos):
        # Load one video item and prepare the step candidate list that will be
        # reused across all of its chunks.
        video = dataset[idx]
        video_id = video["video_id"]
        processed_frames = _extract_processed_frame_count(video)
        video_start_time = time.perf_counter()
        print(f"\nProcessing {video_id}... ({idx + 1}/{total_videos})")

        goal = _extract_goal_from_video(video)
        step_candidates = _build_step_candidates(video, args.none_text, args.dataset)
        if args.dataset == "htstep":
            video_substeps_by_step_key: SubstepsByStepKey = dict(htstep_substeps_by_step_id)
        elif args.dataset == "crosstask":
            video_substeps_by_step_key = ego4dgs_substeps_by_video_id.get(
                str(video.get("task_id", "")),
                {},
            )
        else:
            video_substeps_by_step_key = ego4dgs_substeps_by_video_id.get(video_id, {})
        option_labels = _make_option_labels(len(step_candidates))
        candidate_entries = [
            {
                "option_id": label,
                "step_id": candidate.get("step_id"),
                "step_key": candidate.get("step_key"),
                "step_name": candidate.get("step_name"),
                "score": 0.0,
            }
            for label, candidate in zip(option_labels, step_candidates)
        ]

        chunk_results: List[Dict[str, Any]] = []
        chunk_source_texts = list(video.get("chunk_source_texts", []))
        video_baseline_correct_chunks = 0
        video_baseline_wrong_chunks = 0
        for chunk_index, (frame_chunk, chunk_range) in enumerate(zip(video["chunks"], video["chunk_ranges"])):
            # Collect chunk-local metadata, including optional caption-and-cut
            # text that can be injected into the prompt when enabled.
            start_frame = int(chunk_range[0])
            end_frame = int(chunk_range[1])
            source_segment_text: Optional[str] = None
            chunk_record: Dict[str, Any] = {
                "chunk_index": chunk_index,
                "start_frame": start_frame,
                "end_frame": end_frame,
            }
            if chunk_index < len(chunk_source_texts) and chunk_source_texts[chunk_index]:
                source_segment_text = str(chunk_source_texts[chunk_index])
                chunk_record["source_segment_text"] = source_segment_text
            prompt_source_text = (
                source_segment_text if args.use_cc_text_for_classification else None
            )
            chunk_record["used_source_segment_text_for_classification"] = bool(prompt_source_text)

            if args.method in {"baseline", "both"}:
                # Baseline mode scores all step candidates directly and optionally
                # triggers a second-stage substep reranking when the distribution
                # is too uncertain.
                prompt = _build_step_prompt(
                    goal,
                    step_candidates,
                    option_labels,
                    source_segment_text=prompt_source_text,
                )
                label_scores = _score_video_options(model, frame_chunk, video["fps"], prompt, option_labels)
                baseline_entries = _sorted_distribution_entries(step_candidates, option_labels, label_scores)
                baseline_prediction = _select_prediction(baseline_entries)
                baseline_scores_by_step_key = {
                    entry.get("step_key"): float(entry["score"]) for entry in baseline_entries
                }
                entropy_value = _normalized_entropy([entry["score"] for entry in baseline_entries])
                active_groundtruth_steps = _active_groundtruth_steps_for_chunk(
                    video=video,
                    dataset_name=args.dataset,
                    start_frame=start_frame,
                    end_frame=end_frame,
                )
                baseline_matches_gt = _prediction_matches_active_groundtruth(
                    baseline_prediction,
                    active_groundtruth_steps,
                )
                baseline_score_summary = _baseline_score_summary(baseline_entries)

                print(f"Chunk {chunk_index}/{len(video['chunks'])} | frames={start_frame}-{end_frame} | "
                      f"baseline_entropy={entropy_value:.4f}")
                if args.verbose:
                    if "source_segment_text" in chunk_record:
                        print(f"  Source segment: {chunk_record['source_segment_text']}")
                    _print_distribution("  Baseline step scores:", baseline_entries)

                chunk_record["baseline_entropy"] = float(entropy_value)
                chunk_record["baseline_prediction"] = baseline_prediction
                chunk_record["baseline_step_distribution"] = baseline_entries
                chunk_record["active_groundtruth_steps"] = active_groundtruth_steps
                chunk_record["baseline_matches_gt"] = bool(baseline_matches_gt)
                chunk_record["baseline_is_correct"] = bool(baseline_matches_gt)
                chunk_record.update(baseline_score_summary)
                chunk_record["rerank_applied"] = False
                chunk_record["refinement_backend"] = "none"
                baseline_entropy_values.append(float(entropy_value))
                if baseline_matches_gt:
                    total_baseline_correct_chunks += 1
                    video_baseline_correct_chunks += 1
                else:
                    total_baseline_wrong_chunks += 1
                    video_baseline_wrong_chunks += 1

                if args.method == "both":
                    should_rerank, trigger_metadata = _decide_substep_refinement(
                        refinement_trigger=args.refinement_trigger,
                        baseline_prediction=baseline_prediction,
                        entropy_value=entropy_value,
                        entropy_threshold=args.entropy_threshold,
                        random_trigger_probability=args.random_trigger_probability,
                        baseline_top1_score=baseline_score_summary["baseline_top1_score"],
                        top1_threshold=args.top1_threshold,
                        skip_substep_refinement_when_top1_background=args.skip_substep_refinement_when_top1_background,
                        active_groundtruth_steps=active_groundtruth_steps,
                        random_trigger_rng=trigger_rng,
                    )
                    chunk_record.update(trigger_metadata)
                    if args.refinement_trigger == "oracle":
                        chunk_record["oracle_active_groundtruth_steps"] = active_groundtruth_steps

                    if args.verbose and args.refinement_trigger == "oracle":
                        print(
                            f"  Oracle trigger | baseline_matches_gt="
                            f"{chunk_record['baseline_matches_gt']} | "
                            f"reason={chunk_record['refinement_trigger_reason']}"
                        )

                    # Only rerank when the selected trigger says the baseline
                    # prediction is worth a second-stage refinement call.
                    if should_rerank:
                        if args.random_refinement:
                            rerank_applied, refined_prediction, random_refinement_metadata = (
                                _refine_with_random_alternative(
                                    baseline_entries=baseline_entries,
                                    baseline_prediction=baseline_prediction,
                                    random_refinement_rng=refinement_rng,
                                    verbose=args.verbose,
                                )
                            )
                            chunk_record.update(random_refinement_metadata)
                            chunk_record["rerank_applied"] = bool(rerank_applied)
                            if rerank_applied:
                                chunk_record["refined_prediction"] = refined_prediction
                        else:
                            rerank_applied, reranked_entries, substep_distribution = _rerank_with_substeps(
                                model=model,
                                frame_chunk=frame_chunk,
                                fps=video["fps"],
                                goal=goal,
                                baseline_entries=baseline_entries,  # "option_id"， "step_id"， "step_key"， "step_name"， "score"
                                baseline_scores_by_step_key=baseline_scores_by_step_key,
                                substeps_by_step_key=video_substeps_by_step_key,
                                top_k_steps=args.top_k_steps,
                                none_text=args.none_text,
                                verbose=args.verbose,
                                step_score_aggregation=args.substep_step_aggregation,
                                step_to_substep_reweighting=args.step_to_substep_reweighting,
                                include_step_in_substeps=args.include_step_in_substeps,
                                omit_parent_prefix_for_parent_substep=(
                                    args.omit_parent_prefix_for_parent_substep
                                ),
                                source_segment_text=prompt_source_text,
                            )
                            chunk_record["refinement_backend"] = "substeps"
                            chunk_record["rerank_applied"] = bool(rerank_applied)
                            if rerank_applied:
                                refined_prediction = _select_prediction(reranked_entries)
                                refined_prediction = _finalize_refined_prediction_score(
                                    prediction=refined_prediction,
                                    substep_distribution=substep_distribution,
                                    score_source=args.refined_prediction_score_source,
                                )
                                chunk_record["refined_prediction"] = refined_prediction
                                chunk_record["substep_parent_distribution"] = reranked_entries
                                chunk_record["substep_distribution"] = substep_distribution
                                if args.verbose:
                                    _print_distribution("  Substep-ranked parent scores:", reranked_entries)
                    elif (
                        args.verbose
                        and chunk_record["refinement_trigger_reason"] == "top1_background_skip_enabled"
                    ):
                        print("  Skipping substep rerank: baseline top-1 is background.")
                else:
                    chunk_record["refinement_trigger"] = args.refinement_trigger
                    chunk_record["refinement_trigger_reason"] = "method_without_refinement"
            elif args.method == "entropy_substeps":
                # Substeps-only mode skips baseline step scoring and evaluates all
                # candidates through their substep-level candidates directly.
                all_shortlisted_steps = [
                    {
                        "step_id": candidate.get("step_id"),
                        "step_key": candidate.get("step_key"),
                        "step_name": str(candidate["step_name"]),
                    }
                    for candidate in step_candidates
                    if candidate.get("step_key") is not None
                    and (
                        args.include_step_in_substeps
                        or video_substeps_by_step_key.get(candidate.get("step_key"))
                    )
                ]
                rerank_applied, reranked_entries, substep_distribution = _classify_with_substeps(
                    model=model,
                    frame_chunk=frame_chunk,
                    fps=video["fps"],
                    goal=goal,
                    all_step_entries=candidate_entries,
                    shortlisted_steps=all_shortlisted_steps,
                    substeps_by_step_key=video_substeps_by_step_key,
                    none_text=args.none_text,
                    include_none_option=True,
                    verbose=args.verbose,
                    step_score_aggregation=args.substep_step_aggregation,
                    step_to_substep_reweighting=args.step_to_substep_reweighting,
                    include_step_in_substeps=args.include_step_in_substeps,
                    omit_parent_prefix_for_parent_substep=(
                        args.omit_parent_prefix_for_parent_substep
                    ),
                    source_segment_text=prompt_source_text,
                )
                refined_prediction = _select_prediction(reranked_entries)
                refined_prediction = _finalize_refined_prediction_score(
                    prediction=refined_prediction,
                    substep_distribution=substep_distribution,
                    score_source=args.refined_prediction_score_source,
                )
                chunk_record["rerank_applied"] = bool(rerank_applied)
                chunk_record["refined_prediction"] = refined_prediction
                chunk_record["substep_parent_distribution"] = reranked_entries
                chunk_record["substep_distribution"] = substep_distribution
                if args.verbose:
                    print(f"Chunk {chunk_index} | frames={start_frame}-{end_frame} | substeps_only")
                    if "source_segment_text" in chunk_record:
                        print(f"  Source segment: {chunk_record['source_segment_text']}")
                    _print_distribution("  Substep-ranked parent scores:", reranked_entries)
            else:
                raise ValueError(f"Unsupported method: {args.method}")

            chunk_results.append(chunk_record)

        per_video_baseline_chunk_summary[video_id] = {
            "num_chunks": int(len(chunk_results)),
            "num_correct_chunks": int(video_baseline_correct_chunks),
            "num_wrong_chunks": int(video_baseline_wrong_chunks),
        }

        # Convert chunk predictions into merged temporal segments, then persist
        # both the detailed chunk outputs and the derived segment outputs.
        video_elapsed = time.perf_counter() - video_start_time
        video_fps = (processed_frames / video_elapsed) if (processed_frames > 0 and video_elapsed > 0) else 0.0
        per_video_processing_times.append(video_elapsed)
        per_video_fps.append(video_fps)
        total_processed_frames += processed_frames
        prediction_segments = _build_prediction_segments(
            chunk_predictions=chunk_results,
            video_fps=_get_prediction_fps(video),
            merge_on_text=(args.dataset in {"ego4dgs", "crosstask"}),
            score_aggregation=args.merged_segment_score_aggregation,
        )

        output_data = {
            "video_id": video_id,
            "step_candidates": [
                {
                    "step_id": candidate["step_id"],
                    "step_key": candidate.get("step_key"),
                    "step_name": candidate["step_name"],
                }
                for candidate in step_candidates
            ],
            "chunk_predictions": chunk_results,
            "groundtruth_steps_segments": _groundtruth_steps(video),
            "chunking_mode": video.get("chunking_mode", args.chunking_mode),
        }

        out_path = os.path.join(exp_output_root, f"{video_id}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=4)
        segment_out_path = os.path.join(exp_output_root, f"{video_id}_segments.json")
        with open(segment_out_path, "w", encoding="utf-8") as f:
            json.dump(prediction_segments, f, indent=4)

        print(
            f"Saved {out_path} | time={video_elapsed:.3f}s | "
            f"frames={processed_frames} | fps={video_fps:.2f}"
        )
        print(f"Saved {segment_out_path}")

        all_results[video_id] = output_data
        all_segment_results[video_id] = prediction_segments

        del video
        del output_data
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Save merged outputs and aggregate speed statistics after all videos are done.
    merged_path = os.path.join(exp_output_root, "results.json")
    with open(merged_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=4)
    merged_segments_path = os.path.join(exp_output_root, "results_segments.json")
    with open(merged_segments_path, "w", encoding="utf-8") as f:
        json.dump(all_segment_results, f, indent=4)

    total_processing_time = float(sum(per_video_processing_times))
    avg_time_per_video = (total_processing_time / len(per_video_processing_times)) if per_video_processing_times else 0.0
    avg_video_fps = (sum(per_video_fps) / len(per_video_fps)) if per_video_fps else 0.0
    aggregate_fps = (total_processed_frames / total_processing_time) if total_processing_time > 0 else 0.0

    speed_metrics = {
        "num_videos": int(len(per_video_processing_times)),
        "total_processed_frames": int(total_processed_frames),
        "total_processing_time_seconds": total_processing_time,
        "avg_processing_time_per_video_seconds": avg_time_per_video,
        "avg_video_fps": avg_video_fps,
        "aggregate_fps_total_frames_over_total_time": aggregate_fps,
    }

    speed_metrics_path = os.path.join(exp_output_root, "speed_metrics.json")
    with open(speed_metrics_path, "w", encoding="utf-8") as f:
        json.dump(speed_metrics, f, indent=4)

    total_baseline_chunks = int(total_baseline_correct_chunks + total_baseline_wrong_chunks)
    baseline_chunk_statistics = {
        "num_videos": int(len(per_video_baseline_chunk_summary)),
        "num_chunks": total_baseline_chunks,
        "num_correct_chunks": int(total_baseline_correct_chunks),
        "num_wrong_chunks": int(total_baseline_wrong_chunks),
        "correct_rate": (
            float(total_baseline_correct_chunks) / float(total_baseline_chunks)
            if total_baseline_chunks > 0
            else 0.0
        ),
        "wrong_rate": (
            float(total_baseline_wrong_chunks) / float(total_baseline_chunks)
            if total_baseline_chunks > 0
            else 0.0
        ),
        "per_video": per_video_baseline_chunk_summary,
    }
    baseline_chunk_statistics_path = os.path.join(
        exp_output_root,
        "baseline_chunk_statistics.json",
    )
    with open(baseline_chunk_statistics_path, "w", encoding="utf-8") as f:
        json.dump(baseline_chunk_statistics, f, indent=4)

    if args.plot_entropy_distribution:
        _save_entropy_distribution_plot(
            entropy_values=baseline_entropy_values,
            output_root=exp_output_root,
            entropy_threshold=(
                args.entropy_threshold
                if args.method == "baseline"
                or (args.method == "both" and args.refinement_trigger == "entropy")
                else None
            ),
            num_bins=args.entropy_plot_bins,
        )

    print(f"\nCompleted. Merged file: {merged_path}")
    print(f"Merged segment file: {merged_segments_path}")
    print(f"Baseline chunk statistics saved: {baseline_chunk_statistics_path}")
    print(
        "Speed summary | "
        f"avg_time/video={avg_time_per_video:.3f}s | "
        f"avg_video_fps={avg_video_fps:.2f} | "
        f"aggregate_fps={aggregate_fps:.2f}"
    )
    print(f"Speed metrics saved: {speed_metrics_path}")


if __name__ == "__main__":
    main()
