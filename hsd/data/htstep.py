# remove_duplicate_annotations is adapted from the HT-Step evaluation code
# (https://github.com/facebookresearch/htstep, MIT License, Copyright (c) 2024 Meta Platforms, Inc.
# and affiliates). See THIRD_PARTY_NOTICES.md.

import collections
import math
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from torchvision.transforms.functional import to_pil_image
from torch.utils.data import Dataset

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from hsd.video_utils import (
    find_video_file,
    get_frame_indices,
    get_video_metadata,
    load_video,
)


def remove_duplicate_annotations(ants, tol=1e-3):
    # remove duplicate / very short annotations (same category and starting/ending time)
    valid_events = []
    for event in ants:
        if "label_id" not in event:
            event["label_id"] = str(int(event["id"]) - 1)
        s, e, l = event["segment"][0], event["segment"][1], event["label_id"]  # noqa: E741
        if (e - s) >= tol:
            valid = True
        else:
            valid = False
        for p_event in valid_events:
            if (
                (abs(s - p_event["segment"][0]) <= tol)
                and (abs(e - p_event["segment"][1]) <= tol)
                and (l == p_event["label_id"])
            ):
                valid = False
                break
        if valid:
            valid_events.append(event)
    return valid_events

class HTStep(Dataset):
    def __init__(
        self,
        dataset_dir,
        annotations_json,
        taxonomy_csv,
        split,
        result_dir,
        preprocess_fn=None,
        root_dir="./",
        start_idx=0,
        end_idx=1000000,
        segment_duration=2,
        sampling_fps=2,
        video_annots_file=None,
        store_video_segments=True,
        chunking_mode="fixed",
        cc_segments_root=None,
        cc_max_frames_per_chunk=None,
    ):
        self.dataset_dir = dataset_dir
        self.split = split
        self.root_dir = os.path.join(root_dir, "htstep")
        os.makedirs(self.root_dir, exist_ok=True)

        self.preprocess_fn = preprocess_fn
        self.video_dir = os.path.join(dataset_dir, f"videos/{split}")

        self.segment_duration = segment_duration
        self.sampling_fps = sampling_fps
        self.store_video_segments = bool(store_video_segments)
        self.chunking_mode = str(chunking_mode)
        self.cc_segments_root = cc_segments_root
        self.cc_max_frames_per_chunk = (
            int(cc_max_frames_per_chunk) if cc_max_frames_per_chunk is not None else None
        )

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

        taxonomy = pd.read_csv(taxonomy_csv)
        annotations = json.load(open(annotations_json))

        htstep_video_annots_file = video_annots_file or os.path.join(
            self.root_dir, "htstep_video_annots.json"
        )
        if os.path.exists(htstep_video_annots_file):
            with open(htstep_video_annots_file) as f:
                self.video_annots = json.load(f)
            self.video_annots = self.video_annots[start_idx:end_idx]
            self.video_annots = [
                vid
                for vid in self.video_annots
                if not os.path.exists(os.path.join(result_dir, f"{vid['video_uid']}.pt"))
            ]

            skipped_missing_path = 0
            filtered_video_annots = []
            for vid in self.video_annots:
                video_path = os.path.join(self.video_dir, f"{vid['video_uid']}{vid['video_ext']}")
                if not os.path.exists(video_path):
                    # A fresh download may have a different container than the cached
                    # entry (e.g. .mp4 instead of .webm); accept any supported extension.
                    alt_path = find_video_file(self.video_dir, vid["video_uid"], [".mp4", ".webm", ".mkv"])
                    if alt_path is None:
                        skipped_missing_path += 1
                        continue
                    vid = dict(vid, video_ext=os.path.splitext(alt_path)[1])
                filtered_video_annots.append(vid)

            self.video_annots = filtered_video_annots
            if skipped_missing_path > 0:
                print(
                    f"Warning: skipped {skipped_missing_path} videos because the video file does not exist."
                )
            return

        ants = {kk: vv for kk, vv in annotations.items() if vv["subset"] == split}

        print(f"{len(ants)} annotations found for {split} split")

        activity2step_ids = {
            kk: vv.global_step_index.values for kk, vv in taxonomy.groupby("activity")
        }
        activity2idx = {
            kk: ii
            for ii, (kk, vv) in enumerate(sorted(activity2step_ids.items(), key=lambda x: x[1][0]))
        }
        step_idx2headline = taxonomy.set_index("global_step_index")["headline"].to_dict()

        # -- for every annotated video get the variation and make a list of steps in that variation
        stepid2variation = {row.global_step_index: row.variation for _, row in taxonomy.iterrows()}
        vid2var = {}
        for vid, vid_annotations in ants.items():
            var = None
            for seg in vid_annotations["annotations"]:
                if var is None:
                    var = stepid2variation[seg["id"]]
                assert var == stepid2variation[seg["id"]]
            vid2var[vid] = var

        act2var2steps = {
            kk: {kkk: set(vvv.global_step_index.values) for kkk, vvv in vv.groupby("variation")}
            for kk, vv in taxonomy.groupby("activity")
        }

        extensions = [".mp4", ".webm"]
        failed_videos = []
        missing_path_videos = []
        vid_metadata = {}

        for vid in ants.keys():
            video_path = find_video_file(self.video_dir, vid, extensions)
            if not video_path:
                missing_path_videos.append(vid)
                continue

            metadata = get_video_metadata(video_path)
            if metadata is None:
                failed_videos.append(vid)
                continue

            metadata["ext"] = os.path.splitext(video_path)[-1]
            vid_metadata[vid] = metadata

        ants = {
            vid: vid_annotations for vid, vid_annotations in ants.items() if vid in vid_metadata
        }

        if missing_path_videos:
            print(
                f"Warning: skipped {len(missing_path_videos)} videos because the video file does not exist."
            )

        self.video_annots = [
            {
                "video_uid": vid,
                "video_ext": vid_metadata[vid]["ext"],
                "video_num_frames": int(vid_metadata[vid]["num_frames"]),
                "video_fps": float(vid_metadata[vid]["fps"]),
                "video_duration": float(vid_annotations["duration"]),
                "activity_idx": int(activity2idx[vid_annotations["activity"]]),
                "activity": vid_annotations["activity"],
                "variation": vid_annotations["variation"],
                "step_headline": [
                    step_idx2headline[step_idx]
                    for step_idx in act2var2steps[ants[vid]["activity"]][ants[vid]["variation"]]
                ],
                # new
                "step_ids": [
                    int(step_idx)
                    for step_idx in act2var2steps[ants[vid]["activity"]][ants[vid]["variation"]]
                ],
                "clips": [
                    {
                        "annotations": [
                            {
                                "language_queries": [
                                    {
                                        "clip_start_sec": float(event["segment"][0]),
                                        "clip_end_sec": float(event["segment"][1]),
                                        "query": step_idx2headline[event["id"]],
                                        "step": event["id"],
                                        "partial": event["partial"],
                                    }
                                    for event in remove_duplicate_annotations(
                                        vid_annotations["annotations"]
                                    )
                                ]
                            }
                        ]
                    }
                ],
            }
            for vid, vid_annotations in ants.items()
        ]

        with open(htstep_video_annots_file, "w") as f:
            json.dump(self.video_annots, f)

    def __len__(self):
        return len(self.video_annots)

    @property
    def video_lengths(self):
        length_list = []
        for sample in self.video_annots:
            length_list.append(sample["video_end_sec"])
        return length_list

    def _load_cc_segments(self, video_uid):
        if not self.cc_segments_root:
            return []

        cc_path = os.path.join(self.cc_segments_root, f"{video_uid}.json")
        if not os.path.exists(cc_path):
            raise FileNotFoundError(f"CC segment file for {video_uid} not found at {cc_path}")

        with open(cc_path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        raw_segments = payload.get("prediction_segments", [])
        cc_segments = []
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
    def _positions_for_segment(frame_indices, start_frame, end_frame):
        positions = [
            pos for pos, frame_idx in enumerate(frame_indices)
            if int(start_frame) <= int(frame_idx) <= int(end_frame)
        ]
        if positions:
            return positions

        if not frame_indices:
            return []

        midpoint = 0.5 * (float(start_frame) + float(end_frame))
        nearest_pos = min(
            range(len(frame_indices)),
            key=lambda pos: abs(float(frame_indices[pos]) - midpoint),
        )
        return [int(nearest_pos)]

    def _limit_segment_positions(self, positions):
        if self.cc_max_frames_per_chunk is None or len(positions) <= self.cc_max_frames_per_chunk:
            return positions

        keep_indices = np.linspace(
            0,
            len(positions) - 1,
            num=self.cc_max_frames_per_chunk,
        ).astype(int).tolist()
        keep_indices = sorted(set(keep_indices))
        return [positions[idx] for idx in keep_indices]

    def _finalize_segment_frames(self, raw_frames, selected_positions):
        segment_raw_frames = [raw_frames[pos] for pos in selected_positions]
        kwargs = {"nframes": len(segment_raw_frames)}

        processed_segment = None
        if self.store_video_segments:
            if self.preprocess_fn is not None:
                processed_frames = [
                    self.preprocess_fn(frame, **kwargs)
                    for frame in segment_raw_frames
                ]
            else:
                processed_frames = segment_raw_frames
            processed_segment = torch.cat(processed_frames)

        pil_frames = [to_pil_image(frame) for frame in segment_raw_frames]
        return processed_segment, pil_frames

    def _build_fixed_chunks(self, raw_frames, frame_indices):
        frames_per_segment = int(self.segment_duration * self.sampling_fps)
        video_segments = [] if self.store_video_segments else None
        chunks = []
        chunk_ranges = []
        chunk_source_texts = []

        for i in range(0, len(raw_frames), frames_per_segment):
            segment_raw_frames = raw_frames[i : i + frames_per_segment]
            if len(segment_raw_frames) != frames_per_segment:
                continue

            selected_positions = list(range(i, i + frames_per_segment))
            processed_segment, pil_frames = self._finalize_segment_frames(raw_frames, selected_positions)
            if self.store_video_segments and processed_segment is not None:
                video_segments.append(processed_segment)
            chunks.append(pil_frames)

            start_frame_idx = int(frame_indices[i])
            end_idx_pos = i + frames_per_segment - 1
            if end_idx_pos < len(frame_indices):
                end_frame_idx = int(frame_indices[end_idx_pos]) + 1
            else:
                end_frame_idx = int(frame_indices[-1]) + 1
            chunk_ranges.append((start_frame_idx, end_frame_idx))
            chunk_source_texts.append("")

        return video_segments, chunks, chunk_ranges, chunk_source_texts

    def _build_cc_chunks(self, video_uid, raw_frames, frame_indices):
        cc_segments = self._load_cc_segments(video_uid)
        video_segments = [] if self.store_video_segments else None
        chunks = []
        chunk_ranges = []
        chunk_source_texts = []

        for start_frame, end_frame, description in cc_segments:
            selected_positions = self._positions_for_segment(frame_indices, start_frame, end_frame)
            selected_positions = self._limit_segment_positions(selected_positions)
            if not selected_positions:
                continue

            processed_segment, pil_frames = self._finalize_segment_frames(raw_frames, selected_positions)
            if self.store_video_segments and processed_segment is not None:
                video_segments.append(processed_segment)
            chunks.append(pil_frames)
            chunk_ranges.append((int(start_frame), int(end_frame)))
            chunk_source_texts.append(description)

        if not chunks:
            raise ValueError(f"No CC-based chunks could be built for {video_uid}")

        return video_segments, chunks, chunk_ranges, chunk_source_texts

    def __getitem__(self, idx):
        item = self.video_annots[idx]

        video_uid = item["video_uid"]
        video_path = os.path.join(self.video_dir, f"{video_uid}{item['video_ext']}")
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file for {video_uid} not found at {video_path}.")

        num_frames, fps = item["video_num_frames"], item["video_fps"]

        frame_indices = get_frame_indices(num_frames, fps, self.sampling_fps)

        decoded_frames = load_video(video_path, frame_indices)
        if hasattr(decoded_frames, "data"):
            raw_frames = list(decoded_frames.data)
        else:
            raw_frames = [
                frame.data if hasattr(frame, "data") else frame
                for frame in decoded_frames
            ]
        if self.chunking_mode == "cc_segments":
            video_segments, chunks, chunk_ranges, chunk_source_texts = self._build_cc_chunks(
                video_uid=video_uid,
                raw_frames=raw_frames,
                frame_indices=frame_indices,
            )
        else:
            video_segments, chunks, chunk_ranges, chunk_source_texts = self._build_fixed_chunks(
                raw_frames=raw_frames,
                frame_indices=frame_indices,
            )

        texts = [{"goal": item["activity"], "step": step} for step in item["step_headline"]]
        step_ids = item.get("step_ids", [])
        groundtruth_steps_segments = []
        for clip in item.get("clips", []):
            for annotation in clip.get("annotations", []):
                for query in annotation.get("language_queries", []):
                    start_sec = float(query["clip_start_sec"])
                    end_sec = float(query["clip_end_sec"])
                    step_id = int(query["step"])
                    start_frame = max(0, int(math.floor(start_sec * item["video_fps"])))
                    end_frame = max(start_frame, int(math.ceil(end_sec * item["video_fps"])) - 1)
                    groundtruth_steps_segments.append(
                        (
                            start_frame,
                            end_frame,
                            str(query["query"]),
                            step_id,
                        )
                    )

        return {
            "video_uid": video_uid,
            "video_id": video_uid,
            "videos": video_segments if self.store_video_segments else [],
            "chunks": chunks,
            "chunk_ranges": chunk_ranges,
            "fps": self.sampling_fps,
            "task_id": item["activity_idx"],
            "texts": texts,
            "step_ids": step_ids,
            "groundtruth_steps_segments": groundtruth_steps_segments,
            "video_fps": item["video_fps"],
            "chunk_source_texts": chunk_source_texts,
            "chunking_mode": self.chunking_mode,
        }


if __name__ == "__main__":
    ht_step_dataset = HTStep(
        dataset_dir="data/htstep",
        annotations_json="data/htstep/annotations.json",
        taxonomy_csv="data/htstep/taxonomy.csv",
        split="val_seen",
        result_dir="results/htstep",
        video_annots_file="data/htstep/htstep_video_annots.json")

    print(f"Dataset length: {len(ht_step_dataset)}")
    sample = ht_step_dataset[50]
    for key, value in sample.items():
        if isinstance(value, torch.Tensor):
            print(f"{key}: shape={tuple(value.shape)}")
        elif isinstance(value, list):
            if len(value) > 0 and isinstance(value[0], torch.Tensor):
                print(f"{key}: list_len={len(value)}, first_shape={tuple(value[0].shape)}")
            elif len(value) > 0 and isinstance(value[0], list):
                if len(value[0]) > 0:
                    inner_type = type(value[0][0]).__name__
                    print(f"{key}: list_len={len(value)}, content_type=list[{inner_type}]")
                else:
                    print(f"{key}: list_len={len(value)}, content_type=list[empty]")
            else:
                content_type = type(value[0]).__name__ if len(value) > 0 else "empty"
                print(f"{key}: list_len={len(value)}, content_type={content_type}")
        elif isinstance(value, dict):
            print(f"{key}: dict_keys={list(value.keys())}")
        else:
            print(f"{key}: type={type(value).__name__}")
    print("Groundtruth steps segments:")
    for start, end, query, step_id in sample["groundtruth_steps_segments"]:
        print(f"  {start}-{end}: {query} (Step ID: {step_id})")
