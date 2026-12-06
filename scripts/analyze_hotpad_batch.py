#!/usr/bin/env python3
"""
Headless batch analyzer for Hotpad (Hotplate) top-view mouse recordings.

Usage:
    python3 scripts/analyze_hotpad_batch.py \
        --videos "/path/to/hotpad" \
        --out "/path/to/hotpad_eredmenyek" \
        [--only IMG_9245.MOV IMG_9258.MOV] \
        [--cutoff 30.0] [--latency-mode removal|reaction] [--dlc | --no-dlc] [--model hrnet_w32] \
        [--sensitivity 1.0] [--stride 1] [--audit-video | --no-audit-video] [--decimal .|,]
"""

from __future__ import annotations

import argparse
import csv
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


def rebuild_hotpad_master_csvs(out_dir: str) -> tuple[str, str]:
    """Deterministically rebuilds Hotpad_Osszesito.csv and Hotpad_Osszes_Esemeny.csv from per-subject CSVs."""
    summary_csv = os.path.join(out_dir, "Hotpad_Osszesito.csv")
    events_csv = os.path.join(out_dir, "Hotpad_Osszes_Esemeny.csv")
    sum_header = None
    sum_rows = []
    ev_header = None
    ev_rows = []

    for dname in sorted(os.listdir(out_dir)):
        sdir = os.path.join(out_dir, dname)
        if not (dname.startswith("Egyed_") and dname.endswith("_hotpad") and os.path.isdir(sdir)):
            continue
        for fn in sorted(os.listdir(sdir)):
            if fn.endswith("_hotpad_osszesito.csv"):
                with open(os.path.join(sdir, fn), encoding="utf-8-sig") as f:
                    lst = list(csv.reader(f, delimiter=";"))
                if lst:
                    sum_header = sum_header or lst[0]
                    sum_rows.extend(r for r in lst[1:] if r)
            elif fn.endswith("_hotpad_esemenyek.csv"):
                with open(os.path.join(sdir, fn), encoding="utf-8-sig") as f:
                    lst = list(csv.reader(f, delimiter=";"))
                if lst:
                    ev_header = ev_header or lst[0]
                    ev_rows.extend(r for r in lst[1:] if r)

    if sum_header:
        with open(summary_csv, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(sum_header)
            w.writerows(sum_rows)
    if ev_header:
        with open(events_csv, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(ev_header)
            w.writerows(ev_rows)
    return summary_csv, events_csv


def main() -> int:
    parser = argparse.ArgumentParser(description="Headless Hotpad behavioral analyzer")
    parser.add_argument("--videos", default="", help="Video file or directory")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--only", nargs="*", default=None, help="Filter by filename or stem")
    parser.add_argument("--cutoff", type=float, default=hpe.DEFAULT_CUTOFF_SEC, help="Cutoff duration in seconds (default 30.0)")
    parser.add_argument("--dlc", dest="use_dlc", action="store_true", default=True, help="Enable pose model (default)")
    parser.add_argument("--no-dlc", dest="use_dlc", action="store_false", help="Disable pose model and use OpenCV fallback")
    parser.add_argument("--model", default=hpe.DEFAULT_DLC_MODEL, choices=["hrnet_w32", "resnet_50"], help="DLC SuperAnimal TopView model")
    parser.add_argument("--pose-backend", default="auto", choices=["auto", "yolo", "dlc", "opencv"], help="Pose backend (auto prefers trained hotpad_pose_ai.pt)")
    parser.add_argument("--yolo-pose", default=None, help="Optional path to custom Hotpad YOLO-Pose .pt weights")
    parser.add_argument("--ml-behavior", dest="use_ml_behavior", action="store_true", default=True, help="Use trained ML behavior classifier when available (default)")
    parser.add_argument("--no-ml-behavior", dest="use_ml_behavior", action="store_false", help="Disable ML behavior classifier and use rule-based detector only")
    parser.add_argument("--sam", dest="use_sam", action="store_true", default=None, help="Force SAM mask refinement")
    parser.add_argument("--no-sam", dest="use_sam", action="store_false", help="Disable SAM refinement and keep pure OpenCV mask")
    parser.add_argument("--sensitivity", type=float, default=1.0, help="Detection sensitivity multiplier (0.5..1.6)")
    parser.add_argument(
        "--latency-mode", default=hpe.DEFAULT_LATENCY_MODE, choices=list(hpe.LATENCY_MODES),
        help="Animal time: 'removal' = assistant takes the animal out (default), 'reaction' = reaction just before removal",
    )
    parser.add_argument("--score-cap", type=float, default=hpe.DEFAULT_SCORE_CAP_SEC, help="Reported animal time is capped at this many seconds (default 20.0; 0 = no cap). The cutoff stays the max time on the plate.")
    parser.add_argument("--reaction-window", type=float, default=hpe.DEFAULT_REACTION_WINDOW_S, help="Seconds before removal searched for the pre-removal reaction (default 3.0)")
    parser.add_argument("--stride", type=int, default=1, help="Frame stride (default 1)")
    parser.add_argument("--audit-video", dest="audit_video", action="store_true", default=True, help="Write annotated audit MP4 (default)")
    parser.add_argument("--no-audit-video", dest="audit_video", action="store_false", help="Skip audit MP4 generation")
    parser.add_argument("--decimal", default=".", choices=[".", ","], help="CSV decimal separator")
    parser.add_argument("--merge-only", action="store_true", help="Only rebuild master CSVs from existing Egyed_*_hotpad dirs")
    args = parser.parse_args()

    if args.merge_only:
        sum_csv, ev_csv = rebuild_hotpad_master_csvs(args.out)
        print(f"Merged Summary CSV: {sum_csv}")
        print(f"Merged Events CSV:  {ev_csv}")
        return 0
    if not args.videos:
        parser.error("--videos is required unless --merge-only is set")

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
    print(f"Found {len(items)} video(s). Cutoff={args.cutoff:.1f}s | Backend={args.pose_backend} (DLC={args.model}) | SAM={args.use_sam} | Stride={args.stride}")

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
            use_sam=args.use_sam,
            pose_backend=args.pose_backend,
            yolo_pose_model=args.yolo_pose,
            use_ml_classifier=args.use_ml_behavior,
            sensitivity=args.sensitivity,
            stride=args.stride,
            latency_mode=args.latency_mode,
            reaction_window_s=args.reaction_window,
            score_cap_sec=args.score_cap,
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
    if args.only:
        sum_csv, ev_csv = rebuild_hotpad_master_csvs(args.out)
    print(f"\nDone in {time.time() - t_start:.1f}s")
    print(f"Summary CSV: {sum_csv}")
    print(f"Events CSV:  {ev_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
