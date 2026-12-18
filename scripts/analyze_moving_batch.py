#!/usr/bin/env python3
"""
Headless batch analyzer & visual auditor for moving-camera (.MTS) and paired
overhead perspective (*felulrol*.MOV) ladder recordings.

Usage:
    python3 scripts/analyze_moving_batch.py \
        --input "/path/to/ladder_videos" \
        --out "/path/to/output" \
        [--only 10 1] [--gate-cm 60.0] [--corridor-width-cm 8.0] \
        [--stride 2] [--runs 3] [--workers 2] [--audit-video] [--no-overhead]
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import shutil
import sys
import time
import unicodedata

import cv2
import numpy as np

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_DIR)
import MouseTracker as mt  # noqa: E402
import moving_camera_engine as mce  # noqa: E402

SIDE_EXTS = (".mts", ".m2ts")
OVERHEAD_EXTS = (".mov", ".mp4", ".avi", ".mkv", ".m4v")


def _norm(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def _slug(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^A-Za-z0-9_-]+", "_", s).strip("_") or "session"


def _is_overhead_name(fname: str) -> bool:
    low = _norm(fname).lower()
    return ("felulrol" in low or "felülről" in low) and os.path.splitext(low)[1] in OVERHEAD_EXTS


def discover_paired_recordings(input_root: str) -> list[dict]:
    """
    Recursively discovers moving-camera (.MTS) recordings and pairs each with any
    sibling overhead (*felulrol*.mov) recording in the same subject directory.
    """
    input_root = os.path.abspath(os.path.expanduser(input_root))
    mts_files = []
    for root, dirs, files in os.walk(input_root):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for f in sorted(files):
            if f.startswith("."):
                continue
            if os.path.splitext(f)[1].lower() in SIDE_EXTS:
                mts_files.append(os.path.join(root, f))

    # Check if raw stems collide across folders (e.g. the same animal at several time points)
    raw_stems = [os.path.splitext(os.path.basename(p))[0] for p in mts_files]
    has_collisions = len(raw_stems) != len(set(raw_stems))

    entries = []
    seen_ids = set()
    for mts_path in mts_files:
        parent = os.path.dirname(mts_path)
        fname = os.path.basename(mts_path)
        stem = os.path.splitext(fname)[0]

        # Find sibling overhead video(s) in the same folder
        overhead_path = None
        for f in sorted(os.listdir(parent)):
            if not f.startswith(".") and _is_overhead_name(f):
                cand = os.path.join(parent, f)
                if os.path.isfile(cand):
                    overhead_path = cand
                    break

        rel_dir = os.path.relpath(parent, input_root)
        top_session = rel_dir.split(os.sep)[0] if rel_dir != "." else ""
        if has_collisions and top_session:
            subj_id = f"{_slug(top_session)}__{_slug(stem)}"
        else:
            subj_id = _slug(stem)

        base_id = subj_id
        suffix = 2
        while subj_id in seen_ids:
            subj_id = f"{base_id}_{suffix}"
            suffix += 1
        seen_ids.add(subj_id)

        entries.append({
            "subject_id": subj_id,
            "stem": stem,
            "mts_path": mts_path,
            "overhead_path": overhead_path,
            "rel_dir": rel_dir,
        })

    return entries


def make_dip_contact_sheet(pending_results: list[dict], audit_dir: str):
    """Generates a visual contact sheet of detected dips per subject for rapid verification."""
    os.makedirs(audit_dir, exist_ok=True)
    for res in pending_results:
        safe_id = res["safe_id"]
        tiles = []
        for r in res.get("runs", []):
            for di, d in enumerate(r.get("dips", []), 1):
                if not d.get("valid", True):
                    continue
                snap = mt.decode_frame_compressed(d.get("frame_buf"))
                if snap is None:
                    continue
                vis = snap.copy()
                if d.get("fault_curve_poly") is not None:
                    sh_s, sw = vis.shape[:2]
                    f_curve = mce.eval_fault_curve_poly(d["fault_curve_poly"], sw, sh_s)
                    xs_c = np.linspace(0, sw - 1, 72, dtype=np.int32)
                    pts_c = np.array([[int(x), int(f_curve[int(x)])] for x in xs_c], dtype=np.int32)
                    cv2.polylines(vis, [pts_c.reshape(-1, 1, 2)], False, (0, 0, 255), 2, cv2.LINE_AA)
                elif "rail_slope" in d and "rail_intercept" in d:
                    sw = vis.shape[1]
                    fy0 = int(round(d["rail_intercept"] + 14.0))
                    fy1 = int(round(d["rail_slope"] * (sw - 1) + d["rail_intercept"] + 14.0))
                    cv2.line(vis, (0, fy0), (sw - 1, fy1), (0, 0, 255), 2)
                if d.get("anatomy") is not None:
                    mt.PerVideoIDTrackerApp._draw_rodent_skeleton(vis, d["anatomy"])
                cv2.circle(vis, (int(d["x"]), int(d["y"])), 18, (0, 0, 255), 3)
                # Crop around the mouse / dip for high-detail inspection
                cx, cy = int(d["x"]), int(d["y"])
                x1 = max(0, cx - 240)
                x2 = min(vis.shape[1], cx + 240)
                y1 = max(0, cy - 200)
                y2 = min(vis.shape[0], cy + 160)
                crop = vis[y1:y2, x1:x2]
                tile = cv2.resize(crop, (420, 315))
                lbl = f"R{r['run_num']} D{di} {d['sec']:.2f}s {d.get('dlc_subcode', 'PAW')} d={d.get('dip_depth', 0):.0f}px"
                cv2.rectangle(tile, (0, 0), (420, 28), (15, 23, 42), -1)
                cv2.putText(tile, lbl, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
                tiles.append(tile)

        if not tiles:
            continue
        cols = min(3, len(tiles))
        rows = math.ceil(len(tiles) / cols)
        sheet = np.full((rows * 315, cols * 420, 3), 24, dtype=np.uint8)
        for idx, tile in enumerate(tiles):
            rr, cc = divmod(idx, cols)
            sheet[rr * 315 : (rr + 1) * 315, cc * 420 : (cc + 1) * 420] = tile
        cv2.imwrite(os.path.join(audit_dir, f"{safe_id}_dips_sheet.jpg"), sheet)


def write_overhead_csv(overhead_results: list[dict], out_csv_path: str):
    headers = [
        "Egyed_ID", "Felulrol_Video", "Futas_Sorszam", "Irany",
        "Belepesi_Ido_mp", "Kilepesi_Ido_mp", "Athaladasi_Ido_mp",
        "Megtett_Ut_cm", "Atlagsebesseg_cm_mp", "Max_Sebesseg_cm_mp",
        "Lateral_Drift_Mean_Abs_cm", "Lateral_Drift_SD_cm", "Lateral_Drift_Max_cm",
        "Lateral_Bias_cm", "Lateral_Total_Travel_cm", "Straightness_Index",
    ]
    with open(out_csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(headers)
        for res in overhead_results:
            for r in res.get("runs", []):
                w.writerow([
                    res["subject_id"],
                    res["video_name"],
                    r["run_num"],
                    r["direction"],
                    f"{r['start_time_s']:.3f}",
                    f"{r['end_time_s']:.3f}",
                    f"{r['transit_time_s']:.3f}",
                    f"{r['path_len_cm']:.2f}",
                    f"{r['avg_speed_cm_s']:.2f}",
                    f"{r['max_speed_cm_s']:.2f}",
                    f"{r['lateral_drift_mean_abs_cm']:.3f}",
                    f"{r['lateral_drift_sd_cm']:.3f}",
                    f"{r['lateral_drift_max_cm']:.3f}",
                    f"{r['lateral_bias_cm']:+.3f}",
                    f"{r['lateral_total_travel_cm']:.2f}",
                    f"{r['straightness_index']:.4f}",
                ])


def write_paired_summary_csv(
    pending_results: list[dict],
    overhead_by_id: dict[str, dict],
    out_csv_path: str,
):
    headers = [
        "Egyed_ID", "MTS_Video", "MTS_Runs",
        "MTS_Mean_Transit_s", "MTS_Mean_Speed_cm_s", "MTS_Total_Paw_Faults",
        "MTS_Forepaw_Faults", "MTS_Hindpaw_Faults", "MTS_Nose_Dips", "MTS_Scale_px_per_cm",
        "Felulrol_Video", "Felulrol_Runs",
        "Felulrol_Mean_Transit_s", "Felulrol_Mean_Speed_cm_s",
        "Felulrol_Mean_Drift_SD_cm", "Felulrol_Max_Drift_cm", "Felulrol_Mean_Bias_cm",
        "Speed_Diff_Pct",
    ]
    with open(out_csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(headers)
        for res in pending_results:
            sid = res["animal_id"]
            runs = res.get("runs", [])
            px_per_cm = res["roi_data"][15] if len(res.get("roi_data", ())) > 15 else 0.0
            mts_t = float(np.mean([r["transit_time"] for r in runs])) if runs else 0.0
            mts_v = float(np.mean([r["avg_speed_cm_s"] for r in runs])) if runs else 0.0

            paws = fore = hind = nose = 0
            for r in runs:
                for d in r.get("dips", []):
                    if not d.get("valid", True):
                        continue
                    code = d.get("dlc_code")
                    sub = d.get("dlc_subcode")
                    if code == "PAW":
                        paws += 1
                        if sub == "HINDPAW":
                            hind += 1
                        else:
                            fore += 1
                    elif code == "NOSE":
                        nose += 1

            ov = overhead_by_id.get(sid)
            ov_runs = ov.get("runs", []) if ov else []
            ov_name = ov["video_name"] if ov else ""
            ov_t = float(np.mean([r["transit_time_s"] for r in ov_runs])) if ov_runs else 0.0
            ov_v = float(np.mean([r["avg_speed_cm_s"] for r in ov_runs])) if ov_runs else 0.0
            ov_sd = float(np.mean([r["lateral_drift_sd_cm"] for r in ov_runs])) if ov_runs else 0.0
            ov_mx = float(np.max([r["lateral_drift_max_cm"] for r in ov_runs])) if ov_runs else 0.0
            ov_bias = float(np.mean([r["lateral_bias_cm"] for r in ov_runs])) if ov_runs else 0.0
            spd_diff_pct = (
                ((mts_v - ov_v) / max(0.1, ov_v) * 100.0)
                if (mts_v > 0 and ov_v > 0) else 0.0
            )

            w.writerow([
                sid, res["video_name"], len(runs),
                f"{mts_t:.2f}", f"{mts_v:.2f}", paws, fore, hind, nose, f"{px_per_cm:.2f}",
                ov_name, len(ov_runs),
                f"{ov_t:.2f}" if ov_runs else "",
                f"{ov_v:.2f}" if ov_runs else "",
                f"{ov_sd:.3f}" if ov_runs else "",
                f"{ov_mx:.3f}" if ov_runs else "",
                f"{ov_bias:+.3f}" if ov_runs else "",
                f"{spd_diff_pct:+.1f}%" if (mts_v > 0 and ov_v > 0) else "",
            ])


def main():
    ap = argparse.ArgumentParser(description="Batch analyzer for moving-camera (.MTS) and overhead (felulrol.MOV) videos.")
    ap.add_argument("--input", required=True, help="Root folder containing .MTS and/or felulrol.MOV files.")
    ap.add_argument("--out", required=True, help="Output directory for CSV reports, images, and audit sheets.")
    ap.add_argument("--only", nargs="*", default=None, help="Filter by subject ID, stem, or path substring.")
    ap.add_argument("--gate-cm", type=float, default=60.0)
    ap.add_argument("--corridor-width-cm", type=float, default=8.0)
    ap.add_argument("--stride", type=int, default=0, help="Frame step; 0 = from the frame rate (about 60 analysed frames per second)")
    ap.add_argument("--runs", default="3")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--audit-video", action="store_true", help="Write annotated overlay MP4 verification videos.")
    ap.add_argument("--no-overhead", action="store_true", help="Skip overhead felulrol.MOV drift analysis.")
    args = ap.parse_args()

    out_dir = os.path.abspath(os.path.expanduser(args.out))
    audit_dir = os.path.join(out_dir, "_audit")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(audit_dir, exist_ok=True)

    entries = discover_paired_recordings(args.input)
    if args.only:
        tokens = [_norm(t).lower().strip("/") for t in args.only]

        def _match_only(entry, tok):
            sid = entry["subject_id"].lower()
            stem = entry["stem"].lower()
            base = os.path.basename(entry["mts_path"]).lower()
            mts_norm = _norm(entry["mts_path"]).lower()
            if "/" in tok:
                return mts_norm == tok or mts_norm.endswith("/" + tok)
            segs = [s for s in mts_norm.split("/") if s]
            return tok == sid or tok == stem or tok == base or tok in segs

        entries = [e for e in entries if any(_match_only(e, tok) for tok in tokens)]

    if not entries:
        sys.exit("No matching .MTS recordings found.")

    print(f"Found {len(entries)} moving-camera recording(s):", flush=True)
    for e in entries:
        ov_tag = os.path.basename(e["overhead_path"]) if e["overhead_path"] else "none"
        print(f"  ID={e['subject_id']:18s} | side={os.path.basename(e['mts_path'])} | overhead={ov_tag}", flush=True)

    # Clean master CSV / previous Egyed_* folders when running fresh without --only
    if not args.only:
        for name in os.listdir(out_dir):
            p = os.path.join(out_dir, name)
            if name.startswith("Egyed_") and os.path.isdir(p):
                shutil.rmtree(p, ignore_errors=True)
            elif name == "Minden_Egyed_Meresi_Adatai.csv":
                os.remove(p)
    else:
        for e in entries:
            safe_id = "".join(c for c in e["subject_id"] if c.isalnum() or c in ("-", "_")) or "1"
            shutil.rmtree(os.path.join(out_dir, f"Egyed_{safe_id}_eredmenyek"), ignore_errors=True)

    t0 = time.time()
    app = mt.PerVideoIDTrackerApp()  # fej nélküli munkamenet: nincs szükség Tk-ablakra
    app.output_base_dir = out_dir
    app.var_enable_review.set(False)
    app.var_auto_calib.set(False)
    app.var_moving_camera.set(True)
    app.var_yolo_fusion.set(True)
    app.var_use_kalman.set(True)
    app.var_enable_zones.set(True)
    app.var_enable_kinematics.set(True)
    app.var_lock_lr_direction.set(True)
    app.var_bidirectional.set(False)
    app.var_protocol_runs.set(args.runs)

    def log(msg):
        print(msg, flush=True)

    app.log = app.auto_engine.log = app.hybrid_locator.log = app.dlc_addon.log = log

    roi_cfg = mt.ROIConfig(
        rx=0, ry=0, rw=1440, rh=1080, left_gate_x=120, right_gate_x=1320,
        dark_t=135, diff_t=24, ladder_t=132, fault_pct=62,
        z_active=True, kin_active=True, dip_cooldown_sec=0.50, dip_min_dist_px=30,
        gate_dist_cm=args.gate_cm, px_per_cm=20.0,
        frame_stride=args.stride, use_gpu=app.gpu_available, use_kalman=True,
        bidirectional=False, protocol_runs=args.runs, lock_lr=True,
    )
    app._run_flags = {
        "use_gpu": app.gpu_available,
        "auto_calib": False,
        "moving_camera": True,
        "use_yolo_fusion": True,
        "dlc_superanimal": False,
        "dlc_export_train": False,
        "enable_review": False,
        "lock_lr_active": True,
        "use_comma": False,
    }

    pending = []
    for idx, e in enumerate(entries):
        sid = e["subject_id"]
        safe_id = "".join(c for c in sid if c.isalnum() or c in ("-", "_")) or "1"
        subj_out = os.path.join(out_dir, f"Egyed_{safe_id}_eredmenyek")
        print(f"\n[{idx + 1}/{len(entries)}] Analyzing moving-camera video: {e['mts_path']}", flush=True)
        res = mce.analyze_moving_camera_video(
            video_path=e["mts_path"],
            animal_id=sid,
            output_dir=subj_out,
            roi_cfg=roi_cfg,
            yolo_engine=app.hybrid_locator,
            uid=f"mc_{idx}",
            log_cb=log,
            save_audit_overlay=bool(args.audit_video),
            audit_dir=audit_dir,
            skin_fn=app._compute_skin_chromaticity,
            classify_fn=mt.DLCAddonManager.classify_dip_with_anatomy,
            encode_fn=mt.encode_frame_compressed,
        )
        if res is not None:
            pending.append(res)

    app.pending_results = list(pending)
    make_dip_contact_sheet(pending, audit_dir)
    app._export_worker()
    app.hybrid_locator.stop()

    # Rebuild Minden_Egyed_Meresi_Adatai.csv cleanly from per-subject CSVs (prevents duplicate rows on --only runs)
    master_csv = os.path.join(out_dir, "Minden_Egyed_Meresi_Adatai.csv")
    master_header = None
    master_rows = []
    for dname in sorted(os.listdir(out_dir)):
        sdir = os.path.join(out_dir, dname)
        if not (dname.startswith("Egyed_") and dname.endswith("_eredmenyek") and os.path.isdir(sdir)):
            continue
        for fn in sorted(os.listdir(sdir)):
            if fn.startswith("egyed_") and fn.endswith("_meresi_adatok.csv"):
                with open(os.path.join(sdir, fn), encoding="utf-8-sig") as f_s:
                    lst = list(csv.reader(f_s, delimiter=";"))
                if lst:
                    master_header = master_header or lst[0]
                    master_rows.extend(row for row in lst[1:] if row)
                break
    if master_header:
        with open(master_csv, "w", newline="", encoding="utf-8-sig") as f_m:
            wm = csv.writer(f_m, delimiter=";")
            wm.writerow(master_header)
            wm.writerows(master_rows)

    # Overhead drift analysis
    overhead_results = []
    overhead_by_id = {}
    if not args.no_overhead:
        ov_analyzer = mce.OverheadCorridorAnalyzer(
            corridor_length_cm=args.gate_cm, corridor_width_cm=args.corridor_width_cm
        )
        for e in entries:
            if not e["overhead_path"]:
                continue
            print(f"\n[Overhead] Analyzing: {e['overhead_path']}", flush=True)
            ov_res = ov_analyzer.analyze_overhead_video(
                video_path=e["overhead_path"],
                subject_id=e["subject_id"],
                stride=args.stride,
                audit_dir=audit_dir,
            )
            overhead_results.append(ov_res)
            overhead_by_id[e["subject_id"]] = ov_res
            for r in ov_res.get("runs", []):
                print(
                    f"   ✔ [#{e['subject_id']} Overhead] Run #{r['run_num']} ({r['direction']}): "
                    f"Time={r['transit_time_s']:.2f}s | Speed={r['avg_speed_cm_s']:.1f} cm/s | "
                    f"DriftSD={r['lateral_drift_sd_cm']:.2f}cm | Max={r['lateral_drift_max_cm']:.2f}cm | "
                    f"Bias={r['lateral_bias_cm']:+.2f}cm",
                    flush=True,
                )

    ov_csv = os.path.join(out_dir, "felulrol_drift_adatok.csv")
    write_overhead_csv(overhead_results, ov_csv)
    paired_csv = os.path.join(out_dir, "parositott_osszesito.csv")
    write_paired_summary_csv(pending, overhead_by_id, paired_csv)

    print(f"\n✅ Done in {time.time() - t0:.1f}s. Output directory: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
