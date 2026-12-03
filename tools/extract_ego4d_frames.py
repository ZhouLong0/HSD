#!/usr/bin/env python3
"""
Extract frames for all videos listed in goalstep_val.json.

Output layout:
    data/Ego4dgs/frames/{video_id}/000001.jpg
    data/Ego4dgs/frames/{video_id}/000002.jpg
    ...

Frames are extracted at the original video frame rate (expected 30 FPS).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, List, Set

import cv2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract frames for Ego4D GoalStep val videos.")
    parser.add_argument(
        "--ann",
        type=Path,
        default=Path("data/Ego4dgs/annotations/goalstep_val.json"),
        help="Path to goalstep_val.json",
    )
    parser.add_argument(
        "--videos-dir",
        type=Path,
        default=Path("data/Ego4dgs/full_scale"),
        help="Directory containing source .mp4 videos",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/Ego4dgs/frames"),
        help="Output root directory for frames",
    )
    parser.add_argument(
        "--expected-fps",
        type=float,
        default=30.0,
        help="Expected source FPS (warning will be printed if mismatch)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="If set, overwrite existing JPGs in output folders",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="Total number of shards for parallel extraction",
    )
    parser.add_argument(
        "--shard-index",
        type=int,
        default=0,
        help="0-based shard index in [0, num-shards)",
    )
    return parser.parse_args()


def load_video_uids(annotation_path: Path) -> List[str]:
    with annotation_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    videos = data.get("videos", [])
    uids: List[str] = []
    seen: Set[str] = set()
    for item in videos:
        uid = item.get("video_uid")
        if not uid:
            continue
        if uid in seen:
            continue
        seen.add(uid)
        uids.append(uid)
    return uids


def iter_video_paths(video_uids: Iterable[str], videos_dir: Path):
    for uid in video_uids:
        yield uid, videos_dir / f"{uid}.mp4"


def extract_video_frames(
    video_uid: str,
    video_path: Path,
    out_root: Path,
    expected_fps: float,
    overwrite: bool,
) -> tuple[int, float]:
    out_dir = out_root / video_uid
    out_dir.mkdir(parents=True, exist_ok=True)

    if not overwrite and any(out_dir.glob("*.jpg")):
        existing = sum(1 for _ in out_dir.glob("*.jpg"))
        print(f"[SKIP] {video_uid}: {existing} frames already exist")
        return existing, -1.0

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if expected_fps > 0 and fps > 0 and abs(fps - expected_fps) > 1e-3:
        print(f"[WARN] {video_uid}: fps={fps:.6f}, expected={expected_fps:.6f}")

    idx = 1
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame_path = out_dir / f"{idx:06d}.jpg"
        ok_write = cv2.imwrite(str(frame_path), frame)
        if not ok_write:
            cap.release()
            raise RuntimeError(f"Failed writing frame: {frame_path}")
        idx += 1

    cap.release()
    n_frames = idx - 1
    return n_frames, fps


def main() -> None:
    args = parse_args()

    if not args.ann.exists():
        raise FileNotFoundError(f"Annotation file not found: {args.ann}")
    if not args.videos_dir.exists():
        raise FileNotFoundError(f"Videos directory not found: {args.videos_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    video_uids = load_video_uids(args.ann)
    print(f"Found {len(video_uids)} unique video_uids in {args.ann}")

    if args.num_shards < 1:
        raise ValueError(f"num-shards must be >= 1, got {args.num_shards}")
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError(
            f"shard-index must be in [0, {args.num_shards}), got {args.shard_index}"
        )

    shard_video_uids = [
        uid for i, uid in enumerate(video_uids) if i % args.num_shards == args.shard_index
    ]
    print(
        f"Shard {args.shard_index}/{args.num_shards}: "
        f"{len(shard_video_uids)} videos assigned"
    )

    missing = 0
    done = 0
    total_frames = 0

    for i, (uid, path) in enumerate(iter_video_paths(shard_video_uids, args.videos_dir), start=1):
        if not path.exists():
            print(f"[MISS] ({i}/{len(shard_video_uids)}) {uid}: {path} not found")
            missing += 1
            continue

        print(f"[PROC] ({i}/{len(shard_video_uids)}) {uid}")
        n_frames, fps = extract_video_frames(
            video_uid=uid,
            video_path=path,
            out_root=args.out_dir,
            expected_fps=args.expected_fps,
            overwrite=args.overwrite,
        )
        total_frames += n_frames
        done += 1
        if fps >= 0:
            print(f"[OK] {uid}: {n_frames} frames extracted (fps={fps:.6f})")

    print("\n===== SUMMARY =====")
    print(f"Processed videos : {done}")
    print(f"Missing videos   : {missing}")
    print(f"Total frames     : {total_frames}")
    print(f"Shard info       : {args.shard_index}/{args.num_shards}")
    print(f"Output root      : {args.out_dir}")


if __name__ == "__main__":
    main()
