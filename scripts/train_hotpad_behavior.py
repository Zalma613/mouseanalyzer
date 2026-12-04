#!/usr/bin/env python3
"""
Trains and evaluates the scikit-learn ML behavioral classifier for Hotpad
(NONE vs REARING vs PAW_LICKING) using verified human video intervals + negative controls.

Usage:
    python3 scripts/train_hotpad_behavior.py \
        --videos "/Users/zalma/Dokumentumok/AOK/1. round/hotpad" \
        --feedback "/path/to/hotpad_feedback.json" \
        --out "/Users/zalma/Dokumentumok/AOK/MouseAnalyzer/assets/hotpad_behavior_clf.joblib"
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import unicodedata
from typing import Any

import cv2
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

import hotpad_engine as hpe  # noqa: E402
from scripts.analyze_hotpad_batch import discover_hotpad_videos  # noqa: E402

DEFAULT_FEEDBACK_JSON = (
    "/Users/zalma/.gemini/antigravity/brain/908b48bb-611c-41b5-8f34-672e6d50e251/scratch/hotpad_feedback.json"
)
DEFAULT_OUT_JOBLIB = os.path.join(REPO_DIR, "assets", hpe.DEFAULT_HOTPAD_BEHAVIOR_MODEL)
DEFAULT_NEGATIVES = ("27.mov", "28.mov")


def _extract_full_video_features(
    video_path: str,
    yolo_model_path: str | None,
    stride: int = 2,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Extracts secs, (N, 24) ML feature matrix, t0_sec, t_end_sec using YOLO-Pose + accelerated OpenCV."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Nem nyitható meg: {video_path}")
    try:
        bg_bgr = hpe.compute_clean_hotpad_bg(cap)
        if bg_bgr is None:
            raise RuntimeError(f"Nincs háttér: {video_path}")
        plate_info = hpe.detect_hotpad_plate_roi(bg_bgr)
        presence = hpe.scan_video_presence(cap, bg_bgr, plate_info, stride=stride)
        fps = presence["fps"]
        t0_sec = presence["t0_sec"]
        t_end_sec = presence["t_end_sec"]
        records = presence["records"]

        win_start = max(0.0, t0_sec - 1.0)
        win_end = min(presence["duration_s"], t_end_sec + 0.5)
        win_records = [r for r in records if win_start <= r["sec"] <= win_end] or list(records)
        wanted = {r["frame_idx"] for r in win_records}
        frame_map: dict[int, np.ndarray] = {}
        if wanted:
            lo_f, hi_f = min(wanted), max(wanted)
            cap.set(cv2.CAP_PROP_POS_FRAMES, lo_f)
            cur_f = lo_f
            while cur_f <= hi_f:
                ok, fr = cap.read()
                if not ok or fr is None:
                    break
                if cur_f in wanted:
                    frame_map[cur_f] = fr
                cur_f += 1
    finally:
        cap.release()

    px, py, pw, ph = plate_info["bbox"]
    default_box = (px + pw // 4, py + ph // 4, max(40, pw // 2), max(40, ph // 2))
    valid_recs: list[dict[str, Any]] = []
    win_frames: list[np.ndarray] = []
    win_bboxes: list[tuple[int, int, int, int]] = []
    last_box = default_box
    for r in win_records:
        fr = frame_map.get(r["frame_idx"])
        if fr is None:
            continue
        valid_recs.append(r)
        win_frames.append(fr)
        box = r.get("dlc_bbox") or r.get("bbox") or last_box
        last_box = box
        win_bboxes.append(box)

    kps = None
    if yolo_model_path and win_frames:
        kps, _, _ = hpe.run_yolo_hotpad_pose_on_frames(
            win_frames,
            bboxes=win_bboxes,
            plate_bbox=plate_info["bbox"],
            model_path=yolo_model_path,
        )
        new_t0, new_t_end, trimmed = hpe._refine_t0_tend_with_yolo(
            valid_recs, kps, t0_sec, t_end_sec, hpe.DEFAULT_CUTOFF_SEC
        )
        if trimmed:
            t0_sec, t_end_sec = new_t0, new_t_end
        if kps is not None:
            kps = hpe._refine_skeleton_anatomical_flow(kps, win_frames, valid_recs)

    feats = hpe.extract_hotpad_features(valid_recs, kps, plate_info, fps=fps, stride=stride)
    x_mat = hpe.build_behavior_feature_matrix(feats)
    return feats["secs"], x_mat, t0_sec, t_end_sec


def train_behavior_classifier(
    videos_root: str,
    feedback_json: str = DEFAULT_FEEDBACK_JSON,
    negatives: tuple[str, ...] = DEFAULT_NEGATIVES,
    yolo_model: str | None = None,
    out_path: str = DEFAULT_OUT_JOBLIB,
    stride: int = 2,
) -> dict[str, Any]:
    with open(feedback_json, encoding="utf-8") as fh:
        fb_items = json.load(fh)

    by_video: dict[str, list[dict[str, Any]]] = {}
    for it in fb_items:
        vname = unicodedata.normalize("NFC", str(it["video"]))
        by_video.setdefault(vname, []).append(it)
    for neg_v in negatives:
        vn = unicodedata.normalize("NFC", neg_v)
        by_video.setdefault(vn, [])

    all_videos = discover_hotpad_videos(videos_root)
    path_by_name = {unicodedata.normalize("NFC", v["name"]).lower(): v["path"] for v in all_videos}
    yolo_path = hpe.find_hotpad_yolo_model(yolo_model)
    print(f"Behavior ML Trainer | YOLO pose: {yolo_path} | Videók: {len(by_video)}")

    x_chunks: list[np.ndarray] = []
    y_chunks: list[np.ndarray] = []
    g_chunks: list[np.ndarray] = []

    for v_idx, (vname, ann_list) in enumerate(sorted(by_video.items()), start=1):
        vpath = path_by_name.get(vname.lower())
        if not vpath:
            print(f"  ⚠️ Hiányzó videó: {vname}")
            continue
        print(f"  [{v_idx}/{len(by_video)}] Jellemzők kinyerése: {vname}...")
        secs, x_mat, t0_sec, t_end_sec = _extract_full_video_features(vpath, yolo_path, stride=stride)
        n = len(secs)
        labels = np.full(n, "", dtype=object)
        active = (secs >= t0_sec + 0.30) & (secs <= t_end_sec - 0.15)
        labels[active] = "NONE"

        # First mark buffers around uncertain/positive spans as excluded unless explicitly labeled
        for ann in ann_list:
            tl = str(ann.get("true_label") or "")
            s_v = float(ann["start_video_s"])
            e_v = float(ann["end_video_s"])
            if tl in (hpe.EVENT_REARING, hpe.EVENT_PAW_LICKING):
                buf = (secs >= s_v - 0.85) & (secs <= e_v + 0.85)
                labels[buf] = "EXCLUDE"
            elif tl == "UNCERTAIN":
                unc = (secs >= s_v - 0.40) & (secs <= e_v + 0.40)
                labels[unc] = "EXCLUDE"

        # Apply explicit human ground truth labels
        for ann in ann_list:
            tl = str(ann.get("true_label") or "")
            s_v = float(ann["start_video_s"])
            e_v = float(ann["end_video_s"])
            if tl in (hpe.EVENT_REARING, hpe.EVENT_PAW_LICKING, "NONE"):
                span = (secs >= s_v - 0.10) & (secs <= e_v + 0.10)
                labels[span] = tl

        keep = np.isin(labels, ["NONE", hpe.EVENT_REARING, hpe.EVENT_PAW_LICKING])
        if int(np.count_nonzero(keep)) == 0:
            continue
        x_chunks.append(x_mat[keep])
        y_chunks.append(labels[keep])
        g_chunks.append(np.full(int(np.count_nonzero(keep)), vname, dtype=object))

    x_all = np.vstack(x_chunks)
    y_all = np.concatenate(y_chunks)
    groups = np.concatenate(g_chunks)
    uniq_videos = sorted(set(groups.tolist()))

    # Leave-One-Video-Out Cross-Validation
    y_pred_cv = np.empty_like(y_all)
    for held_out in uniq_videos:
        tr_m = groups != held_out
        te_m = groups == held_out
        clf_cv = RandomForestClassifier(
            n_estimators=250,
            max_depth=6,
            min_samples_leaf=8,
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
        )
        clf_cv.fit(x_all[tr_m], y_all[tr_m])
        y_pred_cv[te_m] = clf_cv.predict(x_all[te_m])

    cls_names = ["NONE", hpe.EVENT_REARING, hpe.EVENT_PAW_LICKING]
    report = classification_report(y_all, y_pred_cv, labels=cls_names, zero_division=0, output_dict=True)
    cm = confusion_matrix(y_all, y_pred_cv, labels=cls_names)
    print("\n=== Leave-One-Video-Out CV eredmények (8 videó) ===")
    print(classification_report(y_all, y_pred_cv, labels=cls_names, zero_division=0))
    print("Konfúziós mátrix [NONE, REARING, PAW_LICKING]:")
    print(cm)

    # Final model trained on all 8 verified videos
    final_clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=6,
        min_samples_leaf=6,
        class_weight="balanced",
        random_state=42,
        n_jobs=1,
    )
    final_clf.fit(x_all, y_all)

    bundle = {
        "model": final_clf,
        "classes": list(final_clf.classes_),
        "feature_names": list(hpe.BEHAVIOR_FEATURE_NAMES),
        "videos": uniq_videos,
        "n_samples": int(len(y_all)),
        "cv_report": report,
        "cv_confusion_matrix": cm.tolist(),
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    joblib.dump(bundle, out_path, compress=3)
    out_npz = os.path.splitext(out_path)[0] + ".npz"
    export_rf_to_npz(final_clf, hpe.BEHAVIOR_FEATURE_NAMES, out_npz)
    cache_path = os.path.expanduser(os.path.join("~", ".cache", "mouseanalyzer", hpe.DEFAULT_HOTPAD_BEHAVIOR_MODEL))
    cache_npz = os.path.expanduser(os.path.join("~", ".cache", "mouseanalyzer", hpe.DEFAULT_HOTPAD_BEHAVIOR_NPZ))
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    if os.path.abspath(out_path) != os.path.abspath(cache_path):
        joblib.dump(bundle, cache_path, compress=3)
    if os.path.abspath(out_npz) != os.path.abspath(cache_npz):
        export_rf_to_npz(final_clf, hpe.BEHAVIOR_FEATURE_NAMES, cache_npz)
    print(f"\n✅ Viselkedés-osztályozó mentve: {out_path} & {out_npz} ({len(y_all)} képkocka)")
    return bundle


def export_rf_to_npz(
    clf: RandomForestClassifier,
    feature_names: tuple[str, ...] | list[str],
    out_npz_path: str,
) -> str:
    """Packs sklearn RandomForestClassifier trees into a portable pure-NumPy .npz bundle."""
    cl_parts, cr_parts, feat_parts, th_parts, lp_parts = [], [], [], [], []
    offsets = [0]
    for est in clf.estimators_:
        t = est.tree_
        cl_parts.append(t.children_left.astype(np.int32))
        cr_parts.append(t.children_right.astype(np.int32))
        feat_parts.append(t.feature.astype(np.int32))
        th_parts.append(t.threshold.astype(np.float64))
        vals = t.value[:, 0, :].astype(np.float64)
        sums = np.maximum(1e-12, vals.sum(axis=1, keepdims=True))
        lp_parts.append(vals / sums)
        offsets.append(offsets[-1] + int(t.node_count))

    os.makedirs(os.path.dirname(os.path.abspath(out_npz_path)), exist_ok=True)
    np.savez_compressed(
        out_npz_path,
        children_left=np.concatenate(cl_parts),
        children_right=np.concatenate(cr_parts),
        feature=np.concatenate(feat_parts),
        threshold=np.concatenate(th_parts),
        leaf_probs=np.vstack(lp_parts),
        offsets=np.array(offsets, dtype=np.int32),
        classes=np.array([str(c) for c in clf.classes_]),
        feature_names=np.array([str(f) for f in feature_names]),
    )
    return out_npz_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Train ML Hotpad behavior classifier")
    parser.add_argument("--videos", default="/Users/zalma/Dokumentumok/AOK/1. round/hotpad", help="Hotpad video root")
    parser.add_argument("--feedback", default=DEFAULT_FEEDBACK_JSON, help="Human review JSON path")
    parser.add_argument("--negatives", nargs="*", default=list(DEFAULT_NEGATIVES), help="Verified negative-control videos")
    parser.add_argument("--yolo-pose", default=None, help="Optional YOLO-Pose .pt path")
    parser.add_argument("--out", default=DEFAULT_OUT_JOBLIB, help="Output .joblib path")
    parser.add_argument("--stride", type=int, default=2, help="Frame stride (default 2)")
    args = parser.parse_args()

    train_behavior_classifier(
        videos_root=args.videos,
        feedback_json=args.feedback,
        negatives=tuple(args.negatives),
        yolo_model=args.yolo_pose,
        out_path=args.out,
        stride=args.stride,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
