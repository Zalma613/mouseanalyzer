#!/usr/bin/env python3
"""
Headless batch analyzer for Hotpad (Hotplate) top-view mouse recordings.

Usage:
    python3 scripts/analyze_hotpad_batch.py \
        --videos "/path/to/hotpad" \
        --out "/path/to/hotpad_eredmenyek" \
        [--only IMG_9245.MOV IMG_9258.MOV] \
        [--cutoff 30.0] [--dlc | --no-dlc] [--model hrnet_w32] \
        [--sensitivity 1.0] [--stride 1] [--audit-video | --no-audit-video] [--decimal .|,]
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
import unicodedata

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_DIR)

import hotpad_engine as hpe  # noqa: E402

VIDEO_EXTS = (".mov", ".mp4", ".avi", ".mkv", ".m4v")


def _clean_subject_id(video_path: str, input_root: str) -> str:
    stem = os.path.splitext(os.path.basename(video_path))[0]
    norm = unicodedata.normalize("NFC", stem).strip()
    # Keep descriptive names intact; strip trailing commas/whitespace
    cleaned = re.sub(r"[\s,]+$", "", norm)
    # If nested in subfolders (e.g., "0. nap", "félidő (07.07.)"), prefix subfolder only on collision
    return cleaned or "subject"


def discover_hotpad_videos(input_root: str) -> list[dict[str, str]]:
    input_root = os.path.abspath(os.path.expanduser(input_root))
    paths: list[str] = []
    if os.path.isfile(input_root):
        paths = [input_root]
        input_root = os.path.dirname(input_root)
    else:
        for root, dirs, files in os.walk(input_root):
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))
            for f in sorted(files):
                if f.startswith("."):
                    continue
                if os.path.splitext(f)[1].lower() in VIDEO_EXTS:
                    paths.append(os.path.join(root, f))

    raw_ids = [_clean_subject_id(p, input_root) for p in paths]
    has_dup = len(raw_ids) != len(set(raw_ids))

    items = []
    seen = set()
    for p, raw_id in zip(paths, raw_ids, strict=False):
        rel_dir = os.path.relpath(os.path.dirname(p), input_root)
        if has_dup and rel_dir != ".":
            sub_prefix = unicodedata.normalize("NFC", rel_dir.replace(os.sep, "_")).strip("_")
            subj_id = f"{sub_prefix}__{raw_id}"
        else:
            subj_id = raw_id
        base = subj_id
        k = 2
        while subj_id in seen:
            subj_id = f"{base}_{k}"
            k += 1
        seen.add(subj_id)
        items.append({"path": p, "name": os.path.basename(p), "id": subj_id})
    return items


def main() -> int:
    parser = argparse.ArgumentParser(description="Headless Hotpad behavioral analyzer")
    parser.add_argument("--videos", required=True, help="Video file or directory")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--only", nargs="*", default=None, help="Filter by filename or stem")
    parser.add_argument("--cutoff", type=float, default=hpe.DEFAULT_CUTOFF_SEC, help="Cutoff duration in seconds (default 30.0)")
    parser.add_argument("--dlc", dest="use_dlc", action="store_true", default=True, help="Enable DeepLabCut TopViewMouse (default)")
    parser.add_argument("--no-dlc", dest="use_dlc", action="store_false", help="Disable DLC and use OpenCV fallback")
    parser.add_argument("--model", default=hpe.DEFAULT_DLC_MODEL, choices=["hrnet_w32", "resnet_50"], help="DLC SuperAnimal TopView model")
    parser.add_argument("--sensitivity", type=float, default=1.0, help="Detection sensitivity multiplier (0.5..1.6)")
    parser.add_argument("--stride", type=int, default=1, help="Frame stride (default 1)")
    parser.add_argument("--audit-video", dest="audit_video", action="store_true", default=True, help="Write annotated audit MP4 (default)")
    parser.add_argument("--no-audit-video", dest="audit_video", action="store_false", help="Skip audit MP4 generation")
    parser.add_argument("--decimal", default=".", choices=[".", ","], help="CSV decimal separator")
    args = parser.parse_args()

    items = discover_hotpad_videos(args.videos)
    if args.only:
        filters = {unicodedata.normalize("NFC", s).lower() for s in args.only}
        items = [
            it for it in items
            if unicodedata.normalize("NFC", it["name"]).lower() in filters
            or unicodedata.normalize("NFC", os.path.splitext(it["name"])[0]).lower() in filters
            or unicodedata.normalize("NFC", it["id"]).lower() in filters
        ]

    if not items:
        print("No matching videos found.", file=sys.stderr)
        return 1

    t_start = time.time()
    print(f"Found {len(items)} video(s). Cutoff={args.cutoff:.1f}s | DLC={args.use_dlc} ({args.model}) | Stride={args.stride}")

    results = []
    for idx, it in enumerate(items, start=1):
        print(f"\n[{idx}/{len(items)}] Analyzing {it['name']} (ID #{it['id']})...")
        res = hpe.analyze_hotpad_video(
            video_path=it["path"],
            animal_id=it["id"],
            output_dir=args.out,
            cutoff_sec=args.cutoff,
            use_dlc=args.use_dlc,
            dlc_model=args.model,
            sensitivity=args.sensitivity,
            stride=args.stride,
            log_cb=print,
        )
        if res is not None:
            results.append(res)

    if not results:
        print("No videos produced results.", file=sys.stderr)
        return 2

    sum_csv, ev_csv = hpe.export_hotpad_results(
        results,
        args.out,
        use_comma=(args.decimal == ","),
        save_audit_video=args.audit_video,
        log_cb=print,
    )
    print(f"\nDone in {time.time() - t_start:.1f}s")
    print(f"Summary CSV: {sum_csv}")
    print(f"Events CSV:  {ev_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
