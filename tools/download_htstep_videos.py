"""Download the HT-Step videos of one split from YouTube with yt-dlp.

Example:
    python tools/download_htstep_videos.py \
        --splits_json data/htstep/video_splits.json --split val_seen \
        --out_dir data/htstep/videos/val_seen

Already-downloaded videos are skipped, so the script can be re-run to resume.
Videos that are no longer available on YouTube are reported at the end.
"""

import argparse
import json
from pathlib import Path

import yt_dlp


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--splits_json", type=Path, default=Path("data/htstep/video_splits.json"))
    parser.add_argument("--split", type=str, default="val_seen")
    parser.add_argument("--out_dir", type=Path, default=Path("data/htstep/videos/val_seen"))
    args = parser.parse_args()

    video_ids = json.load(open(args.splits_json))[args.split]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    existing = {p.stem for p in args.out_dir.glob("*.*")}
    pending = [vid for vid in video_ids if vid not in existing]
    print(f"split '{args.split}': {len(video_ids)} videos, {len(video_ids) - len(pending)} already present, "
          f"{len(pending)} to download")

    ydl_opts = {
        "outtmpl": str(args.out_dir / "%(id)s.%(ext)s"),
        "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]",
        "merge_output_format": "mp4",
        "overwrites": False,
        "ignoreerrors": True,
    }
    unavailable = []
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        for vid in pending:
            try:
                ydl.download([f"https://www.youtube.com/watch?v={vid}"])
            except yt_dlp.utils.DownloadError:
                pass
            if not any(args.out_dir.glob(f"{vid}.*")):
                unavailable.append(vid)

    present = len(video_ids) - len(unavailable)
    print(f"done: {present}/{len(video_ids)} videos present in {args.out_dir}")
    if unavailable:
        missing_file = args.out_dir.parent / f"{args.split}_unavailable_ids.txt"
        missing_file.write_text("\n".join(unavailable) + "\n")
        print(f"{len(unavailable)} videos could not be downloaded; their ids are in {missing_file}")


if __name__ == "__main__":
    main()
