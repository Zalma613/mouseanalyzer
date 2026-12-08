#!/usr/bin/env python3
"""Split hotpad recordings that contain several animals into one clip per trial.

The hotpad analyzer expects one trial (one animal) per video. In some sessions several animals
were recorded in one take, with the animal IDs in the file name:

    1-5Kezelt.MOV        -> 1Kezelt, 2Kezelt, 3Kezelt, 4Kezelt, 5Kezelt
    19,20Kontroll.MOV    -> 19Kontroll, 20Kontroll
    1-5Kontroll megegy   -> 1Kontroll megegy, ... (the rest of the name is kept as a suffix)

Trials are found from a cheap motion signal: the share of plate pixels that change between
samples taken ~5 times per second, held over +-3 s. A trial is a run of "occupied"
samples of at least `--min-trial` seconds; runs separated by less than `--min-gap` seconds of
empty plate are merged. Each clip is cut with stream copy around the trial, padded into the empty
gaps (the analyzer needs empty-plate frames for its background and sees the placement/removal hand).

Single-animal files are linked unchanged into the output folder, so the output folder can be fed
directly to `scripts/analyze_hotpad_batch.py --videos <out>`. A CSV report lists every clip with
its time range in the source video; files whose trial count does not match the IDs in the name are
cut as `<name>_trial<k>` and flagged.
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
import unicodedata

import cv2
import numpy as np

VIDEO_EXT = (".mov", ".mp4", ".m4v", ".avi", ".mts")


def _norm(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def parse_ids(stem: str) -> tuple[list[int], str]:
    """'1-5Kezelt' -> ([1..5], 'Kezelt'); '19,20Kontroll' -> ([19, 20], 'Kontroll'); '18Kezelt' -> ([18], 'Kezelt')."""
    stem = _norm(stem).strip()
    m = re.match(r"^\s*(\d+)\s*-\s*(\d+)(.*)$", stem)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        if 0 < b - a < 50:
            return list(range(a, b + 1)), m.group(3)
    m = re.match(r"^\s*(\d+(?:\s*,\s*\d+)+)(.*)$", stem)
    if m:
        return [int(x) for x in re.split(r"\s*,\s*", m.group(1))], m.group(2)
    m = re.match(r"^\s*(\d+)(.*)$", stem)
    if m:
        return [int(m.group(1))], m.group(2)
    return [], stem


def presence_signal(path: str, sample_fps: float = 5.0, diff_thr: int = 18, hold_s: float = 3.0
                    ) -> tuple[np.ndarray, np.ndarray, float]:
    """Motion-based occupancy: share of plate pixels changing between ~0.2 s samples, held by a
    +-`hold_s` rolling maximum. A static background model fails here: droppings accumulate on the
    plate and the exposure jumps after the hand passes (a test recording: empty-plate level 0.009-0.052),
    while the empty plate is static and a mouse on the hot plate is never still for long."""
    cap = cv2.VideoCapture(path)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if not np.isfinite(fps) or fps <= 1.0:
        fps = 30.0
    step = max(1, int(round(fps / sample_fps)))
    frames, ts = [], []
    i = 0
    while True:
        if not cap.grab():
            break
        if i % step == 0:
            ok, f = cap.retrieve()
            if ok:
                g = cv2.resize(f, (max(1, f.shape[1] // 8), max(1, f.shape[0] // 8)), interpolation=cv2.INTER_AREA)
                g = cv2.GaussianBlur(cv2.cvtColor(g, cv2.COLOR_BGR2GRAY), (3, 3), 0)
                frames.append(g.astype(np.int16))
                ts.append(i / fps)
        i += 1
    cap.release()
    if len(frames) < 2:
        return np.asarray(ts), np.zeros(len(ts)), i / fps
    arr = np.asarray(frames)
    h, w = arr.shape[1:]
    roi = (slice(int(0.05 * h), int(0.95 * h)), slice(int(0.10 * w), int(0.90 * w)))
    mot = np.zeros(len(arr))
    for k in range(1, len(arr)):
        mot[k] = float((np.abs(arr[k] - arr[k - 1])[roi] > diff_thr).mean())
    half = max(1, int(round(hold_s * fps / step)))
    held = np.array([mot[max(0, j - half): j + half + 1].max() for j in range(len(mot))])
    return np.asarray(ts), held, i / fps


def find_trials(ts: np.ndarray, frac: np.ndarray, occ_thr: float = 0.02, min_trial_s: float = 3.0,
                min_gap_s: float = 3.0, edge_burst_s: float = 8.0) -> list[tuple[float, float]]:
    """Runs of occupied samples (>= min_trial_s), merging runs split by short empty gaps."""
    if ts.size == 0:
        return []
    occ = frac > occ_thr
    runs: list[list[float]] = []
    start = None
    for t, o in zip(ts, occ, strict=True):
        if o and start is None:
            start = float(t)
        elif not o and start is not None:
            runs.append([start, float(t)])
            start = None
    if start is not None:
        runs.append([start, float(ts[-1])])
    merged: list[list[float]] = []
    for r in runs:
        if merged and r[0] - merged[-1][1] < min_gap_s:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    trials = [(a, b) for a, b in merged if b - a >= min_trial_s]
    # Short motion bursts touching the start / end of the recording are the operator starting or
    # stopping the camera, not a trial (a test recording: 4 s burst in the last seconds).
    t_first, t_last = float(ts[0]), float(ts[-1])
    return [
        (a, b) for a, b in trials
        if not ((b - a) < edge_burst_s and (a <= t_first + 0.5 or b >= t_last - 0.5))
    ]


def cut_windows(trials: list[tuple[float, float]], duration: float, pad_s: float = 6.0) -> list[tuple[float, float]]:
    """Pad each trial into the neighbouring empty gaps (never past the gap midpoint)."""
    out = []
    for k, (a, b) in enumerate(trials):
        lo = 0.0 if k == 0 else 0.5 * (trials[k - 1][1] + a)
        hi = duration if k == len(trials) - 1 else 0.5 * (b + trials[k + 1][0])
        out.append((max(lo, a - pad_s), min(hi, b + pad_s)))
    return out


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # pragma: no cover - environment dependent
        raise SystemExit("ffmpeg not found (install ffmpeg or imageio-ffmpeg)") from exc


def cut_clip(src: str, dst: str, t0: float, t1: float) -> None:
    cmd = [_ffmpeg(), "-y", "-loglevel", "error", "-ss", f"{t0:.3f}", "-i", src, "-t", f"{t1 - t0:.3f}",
           "-map", "0:v:0", "-c", "copy", "-avoid_negative_ts", "make_zero", dst]
    subprocess.run(cmd, check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", required=True, help="Folder with the hotpad recordings")
    ap.add_argument("--out", required=True, help="Output folder (clips + links to single-animal files)")
    ap.add_argument("--min-trial", type=float, default=3.0)
    ap.add_argument("--min-gap", type=float, default=3.0)
    ap.add_argument("--pad", type=float, default=6.0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    files = sorted(f for f in os.listdir(args.videos) if f.lower().endswith(VIDEO_EXT) and not f.startswith("."))
    report = []
    for fn in files:
        src = os.path.join(args.videos, fn)
        stem, ext = os.path.splitext(fn)
        ids, rest = parse_ids(stem)
        ts, frac, dur = presence_signal(src)
        trials = find_trials(ts, frac, min_trial_s=args.min_trial, min_gap_s=args.min_gap)
        wins = cut_windows(trials, dur, pad_s=args.pad)
        if len(ids) <= 1:
            note = "" if len(trials) <= 1 else f"FIGYELEM: {len(trials)} jelenlét-szakasz egy azonosítóhoz"
            dst = os.path.join(args.out, fn)
            if not args.dry_run and not os.path.lexists(dst):
                os.symlink(os.path.abspath(src), dst)
            report.append([fn, fn, ids[0] if ids else "", "", "", f"{dur:.2f}", len(trials), note])
            segs = ", ".join(f"{a:.1f}-{b:.1f}" for a, b in trials)
            print(f"{fn}: 1 állat, {len(trials)} szakasz ({segs} s) {note}", flush=True)
            continue
        ok = len(trials) == len(ids)
        note = "" if ok else f"FIGYELEM: {len(trials)} szakasz, {len(ids)} azonosító -> sorszámozott klipek"
        print(f"{fn}: {len(ids)} azonosító, {len(trials)} szakasz {note}", flush=True)
        for k, (a, b) in enumerate(wins):
            name = f"{ids[k]}{rest}{ext}" if ok else f"{stem}_trial{k + 1}{ext}"
            dst = os.path.join(args.out, name)
            if not args.dry_run:
                cut_clip(src, dst, a, b)
            report.append([fn, name, ids[k] if ok else "", f"{a:.2f}", f"{b:.2f}", f"{dur:.2f}", len(trials), note])
            print(f"   {name}: {a:.1f}-{b:.1f} s (trial {trials[k][0]:.1f}-{trials[k][1]:.1f} s)", flush=True)
    with open(os.path.join(args.out, "_felosztas.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["Forras_Video", "Klip", "Egyed_ID", "Kezdet_mp", "Veg_mp", "Forras_Hossz_mp", "Szakaszok", "Megjegyzes"])
        w.writerows(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
