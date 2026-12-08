import os
import json
import sys
import warnings
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from torch.utils.data import Dataset
from PIL import Image

# 1. Add project root to path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)
from hsd.models.utils import get_frame_paths_from_folder

# Shipped with the repository (assets/ego4dgs/), not part of the Ego4D download.
CANONICAL_STEPS_FILE = os.path.join(
    os.path.dirname(parent_dir), "assets", "ego4dgs",
    "ego4d_goalstep_video_to_original_to_canonical.json",
)


FRAME_SOURCES = ("jpeg", "video")


class JpegFrameSource:
    """The frames of one video, read from JPEG files. This is how the paper's runs read Ego4D.

    Layout: ``{folder}/000001.jpg, 000002.jpg, ...`` as written by ``tools/extract_ego4d_frames.py``;
    frame index ``i`` (0-based) is the ``(i+1)``-th file in sorted order.
    """

    def __init__(self, folder: str):
        """Input: ``folder`` with the video's JPEG frames. Lists the files without reading them."""
        self.frame_paths, self.num_frames = get_frame_paths_from_folder(folder)

    def __len__(self) -> int:
        return self.num_frames

    def load(self, indices: List[int]) -> List[Image.Image]:
        """Input: 0-based frame indices. Output: the frames as RGB PIL images, in the given order."""
        return [Image.open(self.frame_paths[int(i)]).convert("RGB") for i in indices]


class VideoFrameSource:
    """The frames of one video, decoded from its mp4 with torchcodec (as HT-Step is read).

    Frame index ``i`` is the mp4's ``i``-th decoded frame, i.e. the frame that
    ``tools/extract_ego4d_frames.py`` saves as ``{i+1:06d}.jpg``. On all 134 validation videos the
    frame count is the same and the decoded pixels equal OpenCV's before JPEG compression, so this
    source needs no extracted frames (2.2 TB). It does not reproduce the JPEG compression: frames
    differ from the stored JPEGs by about 0.8 of 255 on average (PSNR about 46 dB), so results can
    differ slightly from the paper's, which were computed on the JPEGs.
    """

    def __init__(self, video_path: str, device: str = "cpu"):
        """Input: ``video_path`` of the mp4; ``device`` where torchcodec decodes ("cpu" or "cuda").
        Opens the decoder once to read the frame count."""
        self.video_path = video_path
        self.device = device
        self._decoder = None
        self.num_frames = int(self._get_decoder().metadata.num_frames)

    def _get_decoder(self):
        """Open the torchcodec decoder on first use and keep it for the following chunks."""
        if self._decoder is None:
            from torchcodec.decoders import VideoDecoder

            self._decoder = VideoDecoder(self.video_path, device=self.device)
        return self._decoder

    def __getstate__(self) -> Dict[str, Any]:
        # A decoder cannot be pickled (e.g. into DataLoader workers); it is reopened on first use.
        state = dict(self.__dict__)
        state["_decoder"] = None
        return state

    def __len__(self) -> int:
        return self.num_frames

    def load(self, indices: List[int]) -> List[Image.Image]:
        """Input: 0-based frame indices. Output: the frames as RGB PIL images, in the given order."""
        if len(indices) == 0:
            return []
        batch = self._get_decoder().get_frames_at(indices=[int(i) for i in indices]).data  # (N, C, H, W) uint8
        return [Image.fromarray(frame.permute(1, 2, 0).cpu().numpy()) for frame in batch]


class LazyChunkSequence:
    """Lazy sequence that loads sampled PIL frames for one chunk on demand."""

    def __init__(
        self,
        frames: Any,
        chunk_ranges: List[Tuple[int, int]],
        num_frames_per_chunk: int,
        selected_positions_per_chunk: Optional[List[List[int]]] = None,
    ):
        # `frames`: a JpegFrameSource or VideoFrameSource of the video.
        self.frames = frames
        self.chunk_ranges = chunk_ranges
        self.num_frames_per_chunk = int(num_frames_per_chunk)
        self.selected_positions_per_chunk = selected_positions_per_chunk

    def __len__(self) -> int:
        return len(self.chunk_ranges)

    def __getitem__(self, idx: int) -> List[Image.Image]:
        if idx < 0 or idx >= len(self.chunk_ranges):
            raise IndexError(idx)

        if self.selected_positions_per_chunk is not None:
            indices = [int(i) for i in self.selected_positions_per_chunk[idx]]
            if not indices:
                return []
        else:
            start, end = self.chunk_ranges[idx]
            span = end - start
            if span <= 0:
                return []

            n_sample = min(self.num_frames_per_chunk, span)
            indices = np.linspace(start, end - 1, n_sample).astype(int).tolist()

        return self.frames.load(indices)


class Ego4DGoalStepDataset(Dataset):
    """
    Ego4D GoalStep dataset that returns full-video chunked samples.

    Frames are read from one of two sources (`frame_source`):
        "jpeg"  (default, the paper's setting): {base_dir}/{video_uid}/000001.jpg ...
        "video": decoded from {videos_dir}/{video_uid}{video_ext} with torchcodec;
                 no extracted frames needed, see VideoFrameSource.

    Expected annotation file format:
        {annotation_root}/goalstep_{split}.json
        with top-level key "videos".
    """

    def __init__(
        self,
        base_dir: str,
        annotation_root: str,
        split: str = "val",
        chunk_duration: float = 10.0,
        num_frames_per_chunk: int = 4,
        extracted_fps: float = 30.0,
        drop_incomplete_last_chunk: bool = True,
        lazy_load_chunks: bool = True,
        sort_by_duration: Optional[str] = None,
        max_videos: Optional[int] = None,
        start_idx: int = 0,
        end_idx: int = 1000000,
        chunking_mode: str = "fixed",
        cc_segments_root: Optional[str] = None,
        cc_max_frames_per_chunk: Optional[int] = None,
        frame_source: str = "jpeg",
        videos_dir: Optional[str] = None,
        video_ext: str = ".mp4",
        decode_device: str = "cpu",
    ):
        # frame_source / videos_dir / video_ext / decode_device: where frames are read from,
        # see the class docstring. `base_dir` is only read when frame_source == "jpeg".
        self.base_dir = base_dir
        self.frame_source = str(frame_source).strip().lower()
        self.videos_dir = videos_dir
        self.video_ext = video_ext
        self.decode_device = decode_device
        self.annotation_root = annotation_root
        self.split = str(split).strip().lower()
        self.annotation_file = os.path.join(
            self.annotation_root,
            f"goalstep_{self.split}.json",
        )
        self.canonical_steps_file = CANONICAL_STEPS_FILE
        self.chunk_duration = float(chunk_duration)
        self.num_frames_per_chunk = int(num_frames_per_chunk)
        self.extracted_fps = float(extracted_fps)
        self.drop_incomplete_last_chunk = drop_incomplete_last_chunk
        self.lazy_load_chunks = bool(lazy_load_chunks)
        self.sort_by_duration = sort_by_duration
        self.max_videos = max_videos
        self.start_idx = int(start_idx)
        self.end_idx = int(end_idx)
        self.chunking_mode = str(chunking_mode)
        self.cc_segments_root = cc_segments_root
        self.cc_max_frames_per_chunk = (
            int(cc_max_frames_per_chunk) if cc_max_frames_per_chunk is not None else None
        )

        if self.chunk_duration <= 0:
            raise ValueError("`chunk_duration` must be > 0.")
        if self.num_frames_per_chunk <= 0:
            raise ValueError("`num_frames_per_chunk` must be > 0.")
        if self.extracted_fps <= 0:
            raise ValueError("`extracted_fps` must be > 0.")
        if self.sort_by_duration not in (None, "short_to_long", "long_to_short"):
            raise ValueError("`sort_by_duration` must be one of: None, 'short_to_long', 'long_to_short'.")
        if self.max_videos is not None:
            self.max_videos = int(self.max_videos)
            if self.max_videos < 0:
                raise ValueError("`max_videos` must be >= 0 when provided.")
        if self.start_idx < 0:
            raise ValueError("`start_idx` must be >= 0.")
        if self.end_idx < self.start_idx:
            raise ValueError("`end_idx` must be >= `start_idx`.")
        if self.chunking_mode not in {"fixed", "cc_segments"}:
            raise ValueError(
                f"Unsupported chunking_mode '{self.chunking_mode}'. Expected 'fixed' or 'cc_segments'."
            )
        if self.chunking_mode == "cc_segments":
            if not self.cc_segments_root:
                raise ValueError("cc_segments_root is required when chunking_mode='cc_segments'.")
            if not os.path.isdir(self.cc_segments_root):
                raise FileNotFoundError(f"CC segments root not found: {self.cc_segments_root}")
        if self.cc_max_frames_per_chunk is not None and self.cc_max_frames_per_chunk <= 0:
            raise ValueError("cc_max_frames_per_chunk must be positive when provided.")
        if self.frame_source not in FRAME_SOURCES:
            raise ValueError(f"`frame_source` must be one of {FRAME_SOURCES}, got '{frame_source}'.")
        if self.frame_source == "video" and not self.videos_dir:
            raise ValueError("`videos_dir` is required when frame_source='video'.")

        self._annotations_by_uid = self._load_annotations(self.annotation_file)
        self._canonical_steps_by_video = self._load_canonical_steps(self.canonical_steps_file)

        self.video_list: List[Dict[str, Any]] = []
        for uid, ann in self._annotations_by_uid.items():
            if self.frame_source == "video":
                path = os.path.join(self.videos_dir, f"{uid}{self.video_ext}")
                if not os.path.isfile(path):
                    warnings.warn(f"Video file not found for video_uid={uid}: {path}")
                    continue
            else:
                path = os.path.join(self.base_dir, uid)
                if not os.path.isdir(path):
                    warnings.warn(f"Frame folder not found for video_uid={uid}: {path}")
                    continue

            
            start_time = float(ann.get("start_time", 0.0))
            end_time = float(ann.get("end_time", 0.0))
            duration_seconds = max(0.0, end_time - start_time)

            self.video_list.append({
                "video_id": uid,
                "video_path": path,
                "annotation": ann,
                "duration_seconds": duration_seconds,
            })

        if self.sort_by_duration == "short_to_long":
            self.video_list.sort(key=lambda x: x["duration_seconds"])
        elif self.sort_by_duration == "long_to_short":
            self.video_list.sort(key=lambda x: x["duration_seconds"], reverse=True)

        if self.max_videos is not None:
            self.video_list = self.video_list[: self.max_videos]
            print(f"Using max_videos={self.max_videos}. Total videos loaded: {len(self.video_list)} out of {len(self._annotations_by_uid)} available in annotations.")

        total_before_slice = len(self.video_list)
        self.video_list = self.video_list[self.start_idx : self.end_idx]
        print(
            f"Using start/end slicing [{self.start_idx}, {self.end_idx}). "
            f"Loaded {len(self.video_list)} videos out of {total_before_slice} after filtering."
        )

        if not self.video_list:
            warnings.warn("No videos were loaded. Check `base_dir` and annotation content.")

    @staticmethod
    def _normalize_step_text_key(text: Any) -> str:
        return " ".join(str(text).strip().lower().split())

    def _build_unique_step_candidates(
        self,
        video_id: str,
        video_ann: Dict[str, Any],
        num_frames: int,
    ) -> Tuple[
        List[Dict[str, str]],
        List[int],
        List[Tuple[int, int, str, int]],
        Dict[int, List[str]],
    ]:
        """Build unique step candidates by canonicalized normalized text.

        Ego4D GoalStep can contain duplicate top-level steps that only differ in casing or
        punctuation. For classification we collapse those duplicates so each canonical step
        appears once in the candidate list, while temporal segments can still map back to the
        same deduplicated step id.
        """
        goal = str(video_ann.get("goal_description", ""))
        texts: List[Dict[str, str]] = []
        step_ids: List[int] = []
        groundtruth_steps_segments: List[Tuple[int, int, str, int]] = []
        substeps_by_step_id: Dict[int, List[str]] = {}

        top_segments = video_ann.get("segments", []) or []
        canonical_key_to_step_id: Dict[str, int] = {}
        ordered_step_ids: List[int] = []

        for step in top_segments:
            if not isinstance(step, dict):
                continue

            canonical_step_text = self._canonicalize_step_text(
                video_id,
                step.get("step_description", ""),
            )
            normalized_step_key = self._normalize_step_text_key(canonical_step_text)
            if not normalized_step_key:
                continue

            if normalized_step_key not in canonical_key_to_step_id:
                deduped_step_id = len(canonical_key_to_step_id)
                canonical_key_to_step_id[normalized_step_key] = deduped_step_id
                ordered_step_ids.append(deduped_step_id)
                texts.append({"goal": goal, "step": canonical_step_text})
                step_ids.append(deduped_step_id)
                substeps_by_step_id[deduped_step_id] = []

            deduped_step_id = canonical_key_to_step_id[normalized_step_key]

            step_range = self._time_to_frame_range(
                step.get("start_time"),
                step.get("end_time"),
                num_frames,
            )
            if step_range is not None:
                groundtruth_steps_segments.append(
                    (step_range[0], step_range[1], canonical_step_text, deduped_step_id)
                )

            for sub in step.get("segments", []) or []:
                if not isinstance(sub, dict):
                    continue
                canonical_substep_text = self._canonicalize_step_text(
                    video_id,
                    sub.get("step_description", ""),
                )
                if not canonical_substep_text:
                    continue

                existing_substeps = substeps_by_step_id[deduped_step_id]
                if canonical_substep_text not in existing_substeps:
                    existing_substeps.append(canonical_substep_text)

        for deduped_step_id in ordered_step_ids:
            if not substeps_by_step_id[deduped_step_id]:
                step_text = str(texts[deduped_step_id]["step"]).strip()
                if step_text:
                    substeps_by_step_id[deduped_step_id] = [step_text]

        return texts, step_ids, groundtruth_steps_segments, substeps_by_step_id

    def _load_annotations(self, annotation_file: str) -> Dict[str, Dict[str, Any]]:
        if not os.path.exists(annotation_file):
            raise FileNotFoundError(f"Annotation file not found: {annotation_file}")

        with open(annotation_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        videos = data.get("videos", [])
        out: Dict[str, Dict[str, Any]] = {}
        for item in videos:
            uid = item.get("video_uid")
            if not uid:
                continue
            # Keep first occurrence if duplicates exist
            if uid not in out:
                out[uid] = item
        return out

    def _load_canonical_steps(self, canonical_steps_file: str) -> Dict[str, Dict[str, str]]:
        if not os.path.exists(canonical_steps_file):
            warnings.warn(
                f"Canonical step mapping file not found: {canonical_steps_file}. "
                "Using raw Ego4D GoalStep step descriptions."
            )
            return {}

        with open(canonical_steps_file, "r", encoding="utf-8") as f:
            raw_mapping = json.load(f)

        canonical_by_video: Dict[str, Dict[str, str]] = {}
        for raw_video_id, raw_step_mapping in raw_mapping.items():
            video_id = str(raw_video_id).strip()
            if not video_id or not isinstance(raw_step_mapping, dict):
                continue

            per_video_mapping: Dict[str, str] = {}
            for raw_original, raw_canonical in raw_step_mapping.items():
                original_text = str(raw_original)
                canonical_text = str(raw_canonical)
                if not original_text.strip() or not canonical_text:
                    continue
                per_video_mapping[original_text] = canonical_text
                normalized_original_text = self._normalize_step_text_key(original_text)
                if normalized_original_text and normalized_original_text != original_text:
                    per_video_mapping.setdefault(normalized_original_text, canonical_text)

            if per_video_mapping:
                canonical_by_video[video_id] = per_video_mapping

        return canonical_by_video

    def _canonicalize_step_text(self, video_id: str, step_text: Any) -> str:
        raw_text = str(step_text).strip()
        if not raw_text:
            return ""

        per_video_mapping = self._canonical_steps_by_video.get(str(video_id).strip(), {})
        if not per_video_mapping:
            return raw_text

        if raw_text in per_video_mapping:
            return per_video_mapping[raw_text]

        normalized_text = self._normalize_step_text_key(raw_text)
        return per_video_mapping.get(normalized_text, raw_text)

    def _load_cc_segments(self, video_uid: str) -> List[Tuple[int, int, str]]:
        if not self.cc_segments_root:
            return []

        cc_path = os.path.join(self.cc_segments_root, f"{video_uid}.json")
        if not os.path.exists(cc_path):
            raise FileNotFoundError(f"CC segment file for {video_uid} not found at {cc_path}")

        with open(cc_path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        raw_segments = payload.get("prediction_segments", [])
        cc_segments: List[Tuple[int, int, str]] = []
        for segment in raw_segments:
            if isinstance(segment, (list, tuple)) and len(segment) >= 3:
                cc_segments.append((int(segment[0]), int(segment[1]), str(segment[2])))
            elif isinstance(segment, dict):
                start = int(segment.get("start_frame", segment.get("t_start", 0)))
                end = int(segment.get("end_frame", segment.get("t_end", start)))
                description = str(segment.get("description", segment.get("step_description", "")))
                cc_segments.append((start, end, description))

        if not cc_segments:
            raise ValueError(f"No usable CC segments found in {cc_path}")

        return cc_segments

    @staticmethod
    def _positions_for_segment(num_frames: int, start_frame: int, end_frame: int) -> List[int]:
        if num_frames <= 0:
            return []

        start = max(0, min(int(start_frame), num_frames - 1))
        end = max(0, min(int(end_frame), num_frames - 1))
        if end < start:
            start, end = end, start

        return list(range(start, end + 1))

    def _limit_segment_positions(self, positions: List[int]) -> List[int]:
        max_frames = self.cc_max_frames_per_chunk or self.num_frames_per_chunk
        if len(positions) <= max_frames:
            return positions

        keep_indices = np.linspace(
            0,
            len(positions) - 1,
            num=max_frames,
        ).astype(int).tolist()
        keep_indices = sorted(set(keep_indices))
        return [positions[idx] for idx in keep_indices]

    def _open_frames(self, video_path: str) -> Any:
        """Input: the video's entry in `video_list` (frame folder or mp4 path).
        Output: a JpegFrameSource or VideoFrameSource (has len() and load(indices))."""
        if self.frame_source == "video":
            return VideoFrameSource(video_path, device=self.decode_device)
        return JpegFrameSource(video_path)

    def _build_fixed_chunks(self, frames: Any, num_frames: int):
        frames_per_window = int(self.chunk_duration * self.extracted_fps)
        if frames_per_window <= 0:
            frames_per_window = 1

        chunk_ranges: List[Tuple[int, int]] = []
        for start in range(0, num_frames, frames_per_window):
            end = min(start + frames_per_window, num_frames)
            if self.drop_incomplete_last_chunk and (end - start < frames_per_window):
                break
            chunk_ranges.append((start, end))

        if self.lazy_load_chunks:
            chunks = LazyChunkSequence(
                frames=frames,
                chunk_ranges=chunk_ranges,
                num_frames_per_chunk=self.num_frames_per_chunk,
            )
        else:
            chunks = []
            for start, end in chunk_ranges:
                span = end - start
                n_sample = min(self.num_frames_per_chunk, span)
                indices = np.linspace(start, end - 1, n_sample).astype(int)
                chunks.append(frames.load(indices.tolist()))

        chunk_source_texts = [""] * len(chunk_ranges)
        return chunks, chunk_ranges, chunk_source_texts

    def _build_cc_chunks(self, video_uid: str, frames: Any, num_frames: int):
        cc_segments = self._load_cc_segments(video_uid)
        selected_positions_per_chunk: List[List[int]] = []
        chunk_ranges: List[Tuple[int, int]] = []
        chunk_source_texts: List[str] = []

        for start_frame, end_frame, description in cc_segments:
            selected_positions = self._positions_for_segment(num_frames, start_frame, end_frame)
            selected_positions = self._limit_segment_positions(selected_positions)
            if not selected_positions:
                continue

            selected_positions_per_chunk.append(selected_positions)
            chunk_ranges.append((int(start_frame), int(end_frame)))
            chunk_source_texts.append(str(description))

        if not selected_positions_per_chunk:
            raise ValueError(f"No CC-based chunks could be built for {video_uid}")

        if self.lazy_load_chunks:
            chunks = LazyChunkSequence(
                frames=frames,
                chunk_ranges=chunk_ranges,
                num_frames_per_chunk=max(self.cc_max_frames_per_chunk or self.num_frames_per_chunk, 1),
                selected_positions_per_chunk=selected_positions_per_chunk,
            )
        else:
            chunks = [frames.load(positions) for positions in selected_positions_per_chunk]

        return chunks, chunk_ranges, chunk_source_texts

    def _time_to_frame_range(self, start_t: Any, end_t: Any, num_frames: int) -> Optional[Tuple[int, int]]:
        """
        Convert [start_time, end_time] in seconds to frame IDs [start_id, end_id]
        with INCLUSIVE end, clamped to [0, num_frames-1].
        """
        try:
            start_t = float(start_t)
            end_t = float(end_t)
        except (TypeError, ValueError):
            return None

        if end_t < start_t:
            return None

        # Frame IDs (inclusive): use floor for both start/end timestamps.
        start = int(np.floor(start_t * self.extracted_fps))
        end = int(np.floor(end_t * self.extracted_fps))

        if num_frames <= 0:
            return None

        start = max(0, min(start, num_frames - 1))
        end = max(0, min(end, num_frames - 1))

        if end < start:
            return None

        return start, end

    def _extract_steps_and_substeps(
        self,
        video_id: str,
        video_ann: Dict[str, Any],
        num_frames: int,
    ) -> Tuple[List[Tuple[int, int, str]], List[Tuple[int, int, str]]]:
        steps: List[Tuple[int, int, str]] = []
        substeps: List[Tuple[int, int, str]] = []

        top_segments = video_ann.get("segments", []) or []
        if not isinstance(top_segments, list):
            raise ValueError(
                f"Malformed annotation for video_uid={video_ann.get('video_uid', '<unknown>')}: "
                f"`segments` must be a list, got {type(top_segments).__name__}."
            )

        for step_idx, step in enumerate(top_segments):
            if not isinstance(step, dict):
                raise ValueError(
                    f"Malformed step at index {step_idx} for video_uid={video_ann.get('video_uid', '<unknown>')}: "
                    f"expected dict, got {type(step).__name__}."
                )

            step_range = self._time_to_frame_range(step.get("start_time"), step.get("end_time"), num_frames)
            if step_range is not None:
                step_desc = self._canonicalize_step_text(video_id, step.get("step_description", ""))
                steps.append((step_range[0], step_range[1], step_desc))

            nested = step.get("segments", []) or []
            if not isinstance(nested, list):
                raise ValueError(
                    f"Malformed nested `segments` at step index {step_idx} for "
                    f"video_uid={video_ann.get('video_uid', '<unknown>')}: "
                    f"expected list, got {type(nested).__name__}."
                )

            for sub_idx, sub in enumerate(nested):
                if not isinstance(sub, dict):
                    raise ValueError(
                        f"Malformed substep at step index {step_idx}, substep index {sub_idx} "
                        f"for video_uid={video_ann.get('video_uid', '<unknown>')}: "
                        f"expected dict, got {type(sub).__name__}."
                    )
                sub_range = self._time_to_frame_range(sub.get("start_time"), sub.get("end_time"), num_frames)
                if sub_range is None:
                    continue
                sub_desc = self._canonicalize_step_text(video_id, sub.get("step_description", ""))
                substeps.append((sub_range[0], sub_range[1], sub_desc))

        return steps, substeps

    def __len__(self) -> int:
        return len(self.video_list)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        video_meta = self.video_list[idx]
        video_id = video_meta["video_id"]
        video_path = video_meta["video_path"]
        ann = video_meta["annotation"]

        frames = self._open_frames(video_path)
        num_frames = len(frames)
        if self.chunking_mode == "cc_segments":
            chunks, chunk_ranges, chunk_source_texts = self._build_cc_chunks(
                video_id,
                frames,
                num_frames,
            )
        else:
            chunks, chunk_ranges, chunk_source_texts = self._build_fixed_chunks(
                frames,
                num_frames,
            )

        steps, substeps = self._extract_steps_and_substeps(video_id, ann, num_frames)
        goal = str(ann.get("goal_description", ""))
        texts, step_ids, groundtruth_steps_segments, substeps_by_step_id = (
            self._build_unique_step_candidates(video_id, ann, num_frames)
        )

        return {
            "video_id": video_id,
            "video_path": video_path,
            "num_frames": num_frames,
            "fps": self.num_frames_per_chunk / self.chunk_duration,
            "video_fps": self.extracted_fps,
            "duration_seconds": float(video_meta["duration_seconds"]),
            "chunks": chunks,
            "chunk_ranges": chunk_ranges,
            "goal": goal,
            "steps": steps,
            "substeps": substeps,
            "texts": texts,
            "step_ids": step_ids,
            "groundtruth_steps_segments": groundtruth_steps_segments,
            "substeps_by_step_id": substeps_by_step_id,
            "chunk_source_texts": chunk_source_texts,
            "chunking_mode": self.chunking_mode,
        }


if __name__ == "__main__":
    dataset = Ego4DGoalStepDataset(
        base_dir="data/Ego4dgs/frames",
        annotation_root="data/Ego4dgs/annotations",
        split="val",
        chunk_duration=1.0,
        num_frames_per_chunk=8,
        extracted_fps=30.0,
        lazy_load_chunks=True,
        sort_by_duration="short_to_long",
        max_videos=10,
    )

    print(f"Loaded videos: {len(dataset)}")
    for idx in range(min(10, len(dataset))):
        sample = dataset[idx]
        print("\n=== SAMPLE SUMMARY ===")
        print(f"video_id: {sample['video_id']}")
        print(f"video_path: {sample['video_path']}")
        print(f"num_frames: {sample['num_frames']}")
        print(f"duration_seconds: {sample['duration_seconds']}")
        print(f"sampled_fps: {sample['fps']}")
        print(f"goal: {sample['goal']}")

        print("\n=== CHUNKS ===")
        print(f"num_chunks: {len(sample['chunks'])}")
        if sample["chunk_ranges"]:
            print(f"first_chunk_range: {sample['chunk_ranges'][0]}")
            print(f"last_chunk_range:  {sample['chunk_ranges'][-1]}")
        if sample["chunks"]:
            print(f"frames_in_first_chunk: {len(sample['chunks'][0])}")

        print("\n=== STEPS (frame_start, frame_end, step_description) ===")
        print(f"num_steps: {len(sample['steps'])}")
        for i, s in enumerate(sample["steps"][:10]):
            print(f"  step[{i}]: {s}")
        if len(sample["steps"]) > 10:
            print(f"  ... ({len(sample['steps']) - 10} more)")

        print("\n=== SUBSTEPS (frame_start, frame_end, step_description) ===")
        print(f"num_substeps: {len(sample['substeps'])}")
        for i, ss in enumerate(sample["substeps"][:15]):
            print(f"  substep[{i}]: {ss}")
        if len(sample["substeps"]) > 15:
            print(f"  ... ({len(sample['substeps']) - 15} more)")
