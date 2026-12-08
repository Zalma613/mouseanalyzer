#!/usr/bin/env python3
"""
Hotpad 8-keypoint YOLO-Pose dataset builder, interactive Tkinter labeler, and trainer.

Subcommands:
    extract   Sample diverse active frames from hotpad videos, refine mouse boxes with
              SAM2.1, pre-label the 8 keypoints with DLC SuperAnimal, and build preview.
    label     Launch interactive Tkinter click/drag studio to verify or fix 8 keypoints.
    train     Export verified annotations to YOLO-Pose format, fine-tune yolo11s-pose,
              save weights to assets/hotpad_pose_ai.pt, and render validation preview.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
from typing import Any, Callable, Optional

import cv2
import numpy as np

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

import hotpad_engine as hpe  # noqa: E402
from scripts.analyze_hotpad_batch import discover_hotpad_videos  # noqa: E402

KEYPOINT_NAMES = list(hpe.HOTPAD_YOLO_KEYPOINTS)
KEYPOINT_LABELS_HU = [
    "1: Orr",
    "2: Bal fül",
    "3: Jobb fül",
    "4: Nyak",
    "5: Hátközép",
    "6: Bal csípő",
    "7: Jobb csípő",
    "8: Faroktő",
]
# Symmetric swap map for horizontal flip: left_ear<->right_ear (1<->2), left_hip<->right_hip (5<->6)
FLIP_IDX = [0, 2, 1, 3, 4, 6, 5, 7]

KEYPOINT_EDGES = [
    (0, 1), (0, 2), (0, 3),
    (1, 2), (1, 3), (2, 3),
    (3, 4), (4, 7),
    (3, 5), (3, 6),
    (5, 7), (6, 7),
]

KEYPOINT_COLORS_BGR = [
    (0, 0, 255),      # nose - red
    (255, 220, 0),    # left_ear - cyan-yellow
    (0, 210, 255),    # right_ear - amber
    (0, 255, 140),    # neck - green
    (80, 255, 80),    # mid_back - light green
    (255, 160, 40),   # left_hip - sky blue
    (255, 100, 200),  # right_hip - magenta
    (255, 120, 120),  # tail_base - lavender
]
KEYPOINT_COLORS_HEX = [
    f"#{r:02x}{g:02x}{b:02x}" for (b, g, r) in KEYPOINT_COLORS_BGR
]

DEFAULT_DATASET_DIR = os.path.join(REPO_DIR, "YOLO_Pose_Dataset", "hotpad_v1")
DEFAULT_OUT_MODEL = os.path.join(REPO_DIR, "assets", hpe.DEFAULT_HOTPAD_YOLO_MODEL)


def _load_annotations(dataset_dir: str) -> dict[str, Any]:
    ann_path = os.path.join(dataset_dir, "annotations.json")
    if not os.path.isfile(ann_path):
        raise FileNotFoundError(f"Nem található az annotations.json: {ann_path}")
    with open(ann_path, encoding="utf-8") as fh:
        data = json.load(fh)
    if "records" not in data:
        raise ValueError(f"Hibás annotations.json formátum: {ann_path}")
    return data


def _save_annotations(dataset_dir: str, data: dict[str, Any]) -> str:
    os.makedirs(dataset_dir, exist_ok=True)
    ann_path = os.path.join(dataset_dir, "annotations.json")
    tmp_path = ann_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
    os.replace(tmp_path, ann_path)
    return ann_path


def _bbox_from_xywh_clipped(bbox_xywh: Any, w: int, h: int, pad: int = 8) -> list[float]:
    if not bbox_xywh or len(bbox_xywh) < 4:
        return [float(w) * 0.25, float(h) * 0.25, float(w) * 0.75, float(h) * 0.75]
    bx, by, bw, bh = [float(v) for v in bbox_xywh[:4]]
    x1 = max(0.0, bx - pad)
    y1 = max(0.0, by - pad)
    x2 = min(float(w), bx + bw + pad)
    y2 = min(float(h), by + bh + pad)
    if x2 <= x1 + 4.0:
        x2 = min(float(w), x1 + 40.0)
    if y2 <= y1 + 4.0:
        y2 = min(float(h), y1 + 40.0)
    return [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]


def _expand_bbox_around_kps(bbox_xyxy: list[float], kps: list[list[float]], w: int, h: int, pad: float = 10.0) -> list[float]:
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy[:4]]
    vis_pts = [(float(k[0]), float(k[1])) for k in kps if len(k) >= 3 and float(k[2]) > 0]
    if vis_pts:
        kx1 = min(p[0] for p in vis_pts) - pad
        ky1 = min(p[1] for p in vis_pts) - pad
        kx2 = max(p[0] for p in vis_pts) + pad
        ky2 = max(p[1] for p in vis_pts) + pad
        x1 = min(x1, kx1)
        y1 = min(y1, ky1)
        x2 = max(x2, kx2)
        y2 = max(y2, ky2)
    x1 = max(0.0, min(float(w - 4), x1))
    y1 = max(0.0, min(float(h - 4), y1))
    x2 = max(x1 + 4.0, min(float(w), x2))
    y2 = max(y1 + 4.0, min(float(h), y2))
    return [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]


def select_balanced_videos(items: list[dict[str, str]], max_videos: int = 12) -> list[dict[str, str]]:
    """Selects a diverse cohort across folders, camera orientations (IMG_* vs named), and subjects."""
    if max_videos <= 0 or len(items) <= max_videos:
        return list(items)

    # Optional must-include videos (name fragments), e.g. from earlier calibration checks.
    anchors_0nap: tuple[str, ...] = tuple(a for a in os.environ.get("HOTPAD_ANCHORS_FIRST", "").split(",") if a)
    anchors_mid: tuple[str, ...] = tuple(a for a in os.environ.get("HOTPAD_ANCHORS_OTHER", "").split(",") if a)

    # First time point = the alphabetically first parent folder of the recordings
    parents = sorted({os.path.dirname(it["path"]) for it in items})
    day0 = [it for it in items if parents and os.path.dirname(it["path"]) == parents[0]]
    other = [it for it in items if it not in day0]
    mid_img = [it for it in other if it["name"].upper().startswith("IMG_")]
    mid_named = [it for it in other if it not in mid_img]

    chosen: list[dict[str, str]] = []
    used_paths: set[str] = set()

    def _add(it: dict[str, str]) -> bool:
        if len(chosen) >= max_videos or it["path"] in used_paths:
            return False
        chosen.append(it)
        used_paths.add(it["path"])
        return True

    # Prioritized anchors from previous calibration & diagnostic checks
    for a in anchors_0nap:
        for it in day0:
            if a.lower() in it["name"].lower():
                _add(it)
                break
    for a in anchors_mid:
        for it in other:
            if a.lower() in it["name"].lower():
                _add(it)
                break

    # Distribute remaining budget evenly across subgroups
    def _sample_even(pool: list[dict[str, str]], quota: int) -> None:
        avail = [it for it in pool if it["path"] not in used_paths]
        if not avail or quota <= 0:
            return
        idxs = np.linspace(0, len(avail) - 1, min(quota, len(avail)), dtype=int)
        for idx in idxs:
            _add(avail[int(idx)])

    rem = max_videos - len(chosen)
    if rem > 0:
        _sample_even(day0, max(1, rem // 4))
    rem = max_videos - len(chosen)
    if rem > 0:
        _sample_even(mid_named, max(1, rem // 2))
    rem = max_videos - len(chosen)
    if rem > 0:
        _sample_even(mid_img, rem)
    if len(chosen) < max_videos:
        _sample_even(items, max_videos - len(chosen))
    return chosen[:max_videos]


def select_diverse_active_frames(
    records: list[dict[str, Any]],
    t0_sec: float,
    t_end_sec: float,
    per_video: int = 4,
    min_sep_s: float = 0.80,
) -> list[tuple[dict[str, Any], str]]:
    """
    Picks temporally separated, biomechanically distinct active frames from one video:
      1. walk    (most elongated torso_aspect)
      2. wall    (highest wall/tube climb or closest to perimeter)
      3. compact (shortest torso_major / brightest upright head -> lick/rear)
      4. mid+    (fills temporal gaps evenly across the trial)
    """
    cands = [
        r for r in records
        if (t0_sec - 0.1) <= float(r["sec"]) <= (t_end_sec + 0.1)
        and r.get("bbox") is not None
        and not r.get("hand_present")
    ]
    if not cands:
        cands = [r for r in records if r.get("bbox") is not None]
    if not cands:
        return []

    tms = [float(r.get("torso_major") or 100.0) for r in cands if (r.get("torso_major") or 0) > 10.0]
    med_tm = float(np.median(tms)) if tms else 120.0

    picked: list[tuple[dict[str, Any], str]] = []
    picked_secs: list[float] = []

    def _far_enough(rec: dict[str, Any]) -> bool:
        s = float(rec["sec"])
        return all(abs(s - ps) >= min_sep_s for ps in picked_secs)

    def _pick_best(key_fn: Callable[[dict[str, Any]], float], tag: str) -> None:
        if len(picked) >= per_video:
            return
        pool = [r for r in cands if _far_enough(r)] or [
            r for r in cands if r["frame_idx"] not in {p[0]["frame_idx"] for p in picked}
        ]
        if not pool:
            return
        best = max(pool, key=key_fn)
        picked.append((best, tag))
        picked_secs.append(float(best["sec"]))

    _pick_best(lambda r: float(r.get("torso_aspect") or 1.0), "walk")
    _pick_best(
        lambda r: float(r.get("over_wall_frac") or 0.0) * 100.0 - 0.02 * float(r.get("wall_dist_px") or 999.0),
        "wall",
    )
    _pick_best(
        lambda r: (1.0 - float(r.get("torso_major") or med_tm) / max(10.0, med_tm))
        + 0.45 * max(0.0, float(r.get("bright_head_frac") or 0.0) - 0.05),
        "compact",
    )
    while len(picked) < per_video:
        before = len(picked)
        _pick_best(
            lambda r: min((abs(float(r["sec"]) - ps) for ps in picked_secs), default=1.0),
            f"mid_{len(picked)}",
        )
        if len(picked) == before:
            break

    picked.sort(key=lambda item: float(item[0]["sec"]))
    return picked[:per_video]


def _draw_pose_on_crop(
    img: np.ndarray,
    bbox_xyxy: list[float],
    kps: list[list[float]],
    title: str,
    tile_w: int = 320,
    tile_h: int = 320,
) -> np.ndarray:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy[:4]]
    bw, bh = max(40.0, x2 - x1), max(40.0, y2 - y1)
    side = max(bw, bh) * 2.1
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    rx1 = max(0, int(round(cx - 0.5 * side)))
    ry1 = max(0, int(round(cy - 0.5 * side)))
    rx2 = min(w, int(round(rx1 + side)))
    ry2 = min(h, int(round(ry1 + side)))
    if rx2 - rx1 < side and rx2 == w:
        rx1 = max(0, int(round(w - side)))
    if ry2 - ry1 < side and ry2 == h:
        ry1 = max(0, int(round(h - side)))

    crop = img[ry1:ry2, rx1:rx2].copy()
    ch, cw = crop.shape[:2]
    scale = min(tile_w / float(max(1, cw)), (tile_h - 28) / float(max(1, ch)))
    nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    resized = cv2.resize(crop, (nw, nh))

    canvas = np.full((tile_h, tile_w, 3), 24, dtype=np.uint8)
    ox = (tile_w - nw) // 2
    oy = 28 + (tile_h - 28 - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized

    def _to_tile(px: float, py: float) -> tuple[int, int]:
        return (int(round(ox + (px - rx1) * scale)), int(round(oy + (py - ry1) * scale)))

    p1, p2 = _to_tile(x1, y1), _to_tile(x2, y2)
    cv2.rectangle(canvas, p1, p2, (16, 185, 129), 1)

    pts: dict[int, tuple[int, int]] = {}
    for idx, k in enumerate(kps):
        if len(k) >= 3 and float(k[2]) > 0:
            pts[idx] = _to_tile(float(k[0]), float(k[1]))
    for a, b in KEYPOINT_EDGES:
        if a in pts and b in pts:
            cv2.line(canvas, pts[a], pts[b], (0, 235, 255), 2, cv2.LINE_AA)
    for idx, pt in pts.items():
        cv2.circle(canvas, pt, 4, KEYPOINT_COLORS_BGR[idx], -1)

    cv2.rectangle(canvas, (0, 0), (tile_w, 28), (15, 23, 42), -1)
    safe_title = title.encode("ascii", "replace").decode("ascii")[:38]
    cv2.putText(canvas, safe_title, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (235, 240, 245), 1, cv2.LINE_AA)
    return canvas


def _render_dataset_preview(dataset_dir: str, data: dict[str, Any], out_name: str = "dataset_preview.jpg") -> Optional[str]:
    records = data.get("records") or []
    if not records:
        return None
    n_show = min(16, len(records))
    idxs = np.linspace(0, len(records) - 1, n_show, dtype=int)
    tiles = []
    for idx in idxs:
        rec = records[int(idx)]
        img_path = os.path.join(dataset_dir, rec["image"])
        img = cv2.imread(img_path)
        if img is None:
            continue
        title = f"{rec.get('animal_id', '')} | {rec.get('tag', '')} ({rec.get('sec', 0):.1f}s)"
        tiles.append(_draw_pose_on_crop(img, rec["bbox"], rec["keypoints"], title))
    if not tiles:
        return None
    cols = 4
    rows = int(math.ceil(len(tiles) / cols))
    tw, th = tiles[0].shape[1], tiles[0].shape[0]
    blank = np.full((th, tw, 3), 18, dtype=np.uint8)
    grid_rows = []
    for r in range(rows):
        row_tiles = [tiles[r * cols + c] if (r * cols + c) < len(tiles) else blank for c in range(cols)]
        grid_rows.append(np.hstack(row_tiles))
    out_path = os.path.join(dataset_dir, out_name)
    hpe.save_image_unicode(out_path, np.vstack(grid_rows), quality=92)
    return out_path


def extract_dataset(
    videos_root: str,
    dataset_dir: str,
    per_video: int = 4,
    max_videos: int = 12,
    use_sam: bool = True,
    use_dlc: bool = True,
    log_cb: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Extracts balanced keyframes across hotpad videos and generates initial 8-kp pre-labels."""
    items = discover_hotpad_videos(videos_root)
    if not items:
        raise RuntimeError(f"Nem található videó itt: {videos_root}")
    selected = select_balanced_videos(items, max_videos=max_videos)
    log_cb(f"Kiválasztva {len(selected)}/{len(items)} videó (cél: {per_video} képkocka/videó).")

    img_dir = os.path.join(dataset_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    records_out: list[dict[str, Any]] = []
    idx_map = [hpe.BP_IDX[nm] for nm in KEYPOINT_NAMES]

    for v_i, it in enumerate(selected, start=1):
        vpath = it["path"]
        log_cb(f"[{v_i}/{len(selected)}] {it['name']} ({it['id']})...")
        cap = cv2.VideoCapture(vpath)
        if not cap.isOpened():
            log_cb(f"  ⚠️ Megnyitási hiba: {vpath}")
            continue
        try:
            bg_bgr = hpe.compute_clean_hotpad_bg(cap)
            if bg_bgr is None:
                continue
            plate_info = hpe.detect_hotpad_plate_roi(bg_bgr)
            presence = hpe.scan_video_presence(cap, bg_bgr, plate_info, stride=6)
            picked = select_diverse_active_frames(
                presence["records"],
                t0_sec=presence["t0_sec"],
                t_end_sec=presence["t_end_sec"],
                per_video=per_video,
            )
            if not picked:
                log_cb("  ⚠️ Nincs aktív képkocka.")
                continue

            sel_frames: list[np.ndarray] = []
            sel_recs: list[dict[str, Any]] = []
            sel_tags: list[str] = []
            for rec, tag in picked:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(rec["frame_idx"]))
                ok, fr = cap.read()
                if ok and fr is not None:
                    sel_frames.append(fr)
                    sel_recs.append(dict(rec))
                    sel_tags.append(tag)
        finally:
            cap.release()

        if not sel_frames:
            continue

        if use_sam:
            sel_recs = hpe.refine_records_with_sam(sel_frames, sel_recs, plate_info, log_cb=log_cb)

        h, w = sel_frames[0].shape[:2]
        bboxes_xywh = [r.get("dlc_bbox") or r.get("bbox") or (w // 4, h // 4, w // 2, h // 2) for r in sel_recs]
        kps27 = None
        if use_dlc:
            kps27, _, _ = hpe.run_dlc_topview_on_frames(
                sel_frames,
                bboxes_xywh,
                contour_pts_list=[r.get("contour_pts") for r in sel_recs],
                log_cb=None,
            )

        safe_id = "".join(c for c in str(it["id"]) if c.isalnum() or c in ("-", "_")) or f"v{v_i}"
        for k_i, (fr, rec, tag) in enumerate(zip(sel_frames, sel_recs, sel_tags, strict=False)):
            fh, fw = fr.shape[:2]
            fname = f"{safe_id}_f{int(rec['frame_idx']):05d}_{tag}.jpg"
            rel_img = os.path.join("images", fname)
            hpe.save_image_unicode(os.path.join(dataset_dir, rel_img), fr, quality=95)

            kps8: list[list[float]] = []
            if kps27 is not None and k_i < len(kps27):
                row = kps27[k_i]
                for bp_i in idx_map:
                    kx, ky, kc = float(row[bp_i, 0]), float(row[bp_i, 1]), float(row[bp_i, 2])
                    if kc >= 0.25 and 0.0 <= kx < fw and 0.0 <= ky < fh:
                        kps8.append([round(kx, 1), round(ky, 1), 2])
                    else:
                        kps8.append([0.0, 0.0, 0])
            else:
                kps8 = [[0.0, 0.0, 0] for _ in KEYPOINT_NAMES]

            bbox_xyxy = _bbox_from_xywh_clipped(rec.get("bbox"), fw, fh, pad=8)
            records_out.append({
                "id": len(records_out) + 1,
                "image": rel_img,
                "width": int(fw),
                "height": int(fh),
                "video": it["name"],
                "video_path": vpath,
                "animal_id": it["id"],
                "frame_idx": int(rec["frame_idx"]),
                "sec": round(float(rec["sec"]), 2),
                "tag": tag,
                "bbox": bbox_xyxy,
                "keypoints": kps8,
                "status": "prelabeled",
            })

    data = {
        "keypoints_names": KEYPOINT_NAMES,
        "flip_idx": FLIP_IDX,
        "records": records_out,
    }
    _save_annotations(dataset_dir, data)
    prev_path = _render_dataset_preview(dataset_dir, data)
    log_cb(f"✅ Előállítva {len(records_out)} képkocka -> {os.path.join(dataset_dir, 'annotations.json')}")
    if prev_path:
        log_cb(f"🖼️ Előnézet: {prev_path}")
    return data


def _rotate_crop_90_cw(
    img: np.ndarray,
    bbox_xyxy: list[float],
    kps: list[list[float]],
    steps: int,
) -> tuple[np.ndarray, list[float], list[list[float]]]:
    """Exact discrete 90-degree CW rotation preserving image, tight bbox, and left/right labels."""
    k = int(steps) % 4
    cur_img = img
    cur_box = [float(v) for v in bbox_xyxy[:4]]
    cur_kps = [[float(kp[0]), float(kp[1]), float(kp[2])] for kp in kps]
    for _ in range(k):
        s = float(cur_img.shape[0])
        cur_img = cv2.rotate(cur_img, cv2.ROTATE_90_CLOCKWISE)
        x1, y1, x2, y2 = cur_box
        corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        rc = [(s - 1.0 - cy, cx) for cx, cy in corners]
        cur_box = [
            min(p[0] for p in rc),
            min(p[1] for p in rc),
            max(p[0] for p in rc),
            max(p[1] for p in rc),
        ]
        next_kps = []
        for kx, ky, kv in cur_kps:
            if kv > 0:
                next_kps.append([s - 1.0 - ky, kx, kv])
            else:
                next_kps.append([0.0, 0.0, 0])
        cur_kps = next_kps
    return cur_img, cur_box, cur_kps


def export_yolo_pose_dataset(
    dataset_dir: str,
    export_dir: Optional[str] = None,
    allow_prelabeled: bool = False,
    seed: int = 42,
    crop_mode: bool = True,
) -> tuple[str, dict[str, int]]:
    """
    Exports verified (or optionally prelabeled) annotations to Ultralytics YOLO-Pose format
    using mouse-centered square crops and 4-way 90-deg train rotation expansion, plus data.yaml.
    """
    data = _load_annotations(dataset_dir)
    records = data.get("records") or []
    allowed_statuses = {"verified", "prelabeled"} if allow_prelabeled else {"verified"}
    usable = [
        r for r in records
        if r.get("status") in allowed_statuses
        and os.path.isfile(os.path.join(dataset_dir, r["image"]))
        and sum(1 for k in (r.get("keypoints") or []) if len(k) >= 3 and float(k[2]) > 0) >= 4
    ]
    if len(usable) < 12:
        n_ver = sum(1 for r in records if r.get("status") == "verified")
        raise ValueError(
            f"Legalább 12 ellenőrzött ('verified') képkocka kell a tanításhoz (jelenleg: {n_ver} ellenőrzött / {len(usable)} használható). "
            "Nyisd meg a jelölőt: python3 scripts/hotpad_pose_trainer.py label --dataset YOLO_Pose_Dataset/hotpad_v1"
        )

    out_dir = export_dir or os.path.join(dataset_dir, "yolo_export")
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)

    shuffled = list(usable)
    random.Random(seed).shuffle(shuffled)
    n_val = max(4, min(len(shuffled) // 3, int(round(len(shuffled) * 0.15))))
    if len(shuffled) - n_val < 8:
        n_val = max(1, len(shuffled) - 8)
    val_recs = shuffled[:n_val]
    train_recs = shuffled[n_val:]

    def _write_one_sample(
        img_arr: np.ndarray,
        bbox_xyxy: list[float],
        kps_list: list[list[float]],
        split_name: str,
        out_stem: str,
    ) -> None:
        fh, fw = img_arr.shape[:2]
        w = max(1.0, float(fw))
        h = max(1.0, float(fh))
        x1, y1, x2, y2 = _expand_bbox_around_kps(bbox_xyxy, kps_list, int(fw), int(fh), pad=10.0)
        cx = ((x1 + x2) * 0.5) / w
        cy = ((y1 + y2) * 0.5) / h
        bw = max(1e-4, (x2 - x1) / w)
        bh = max(1e-4, (y2 - y1) / h)

        parts = [f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"]
        for idx in range(len(KEYPOINT_NAMES)):
            k = kps_list[idx] if idx < len(kps_list) else [0.0, 0.0, 0]
            kv = int(round(float(k[2]))) if len(k) >= 3 else 0
            if kv > 0:
                kx = float(np.clip(float(k[0]) / w, 0.0, 1.0))
                ky = float(np.clip(float(k[1]) / h, 0.0, 1.0))
                parts.append(f"{kx:.6f} {ky:.6f} 2")
            else:
                parts.append("0.000000 0.000000 0")

        dst_img = os.path.join(out_dir, "images", split_name, out_stem + ".jpg")
        dst_lbl = os.path.join(out_dir, "labels", split_name, out_stem + ".txt")
        hpe.save_image_unicode(dst_img, img_arr, quality=95)
        with open(dst_lbl, "w", encoding="utf-8") as lf:
            lf.write(" ".join(parts) + "\n")

    def _write_split(split_recs: list[dict[str, Any]], split_name: str) -> int:
        written = 0
        for rec in split_recs:
            src_img = os.path.join(dataset_dir, rec["image"])
            stem = os.path.splitext(os.path.basename(rec["image"]))[0]
            raw_w = max(1.0, float(rec["width"]))
            raw_h = max(1.0, float(rec["height"]))
            raw_kps = [list(k) for k in rec["keypoints"]]
            raw_box = _expand_bbox_around_kps(rec["bbox"], raw_kps, int(raw_w), int(raw_h), pad=10.0)

            img = cv2.imread(src_img)
            if img is None:
                continue

            if crop_mode:
                bx1, by1, bx2, by2 = raw_box
                crop_img, (ox, oy) = hpe.compute_hotpad_pose_crop(
                    img, (bx1, by1, bx2 - bx1, by2 - by1), pad_scale=2.2, min_side=240
                )
                ch, cw = crop_img.shape[:2]
                loc_box = [
                    float(np.clip(bx1 - ox, 0.0, float(cw))),
                    float(np.clip(by1 - oy, 0.0, float(ch))),
                    float(np.clip(bx2 - ox, 0.0, float(cw))),
                    float(np.clip(by2 - oy, 0.0, float(ch))),
                ]
                loc_kps = [
                    [float(k[0]) - ox, float(k[1]) - oy, float(k[2])] if len(k) >= 3 and float(k[2]) > 0 else [0.0, 0.0, 0]
                    for k in raw_kps
                ]
                rot_steps = (0, 1, 2, 3) if split_name == "train" else (0,)
                for rot_k in rot_steps:
                    r_img, r_box, r_kps = _rotate_crop_90_cw(crop_img, loc_box, loc_kps, rot_k)
                    suffix = f"_r{rot_k * 90}" if split_name == "train" else ""
                    _write_one_sample(r_img, r_box, r_kps, split_name, stem + suffix)
                    written += 1
            else:
                _write_one_sample(img, raw_box, raw_kps, split_name, stem)
                written += 1
        return written

    n_train_exp = _write_split(train_recs, "train")
    n_val_exp = _write_split(val_recs, "val")

    yaml_path = os.path.join(out_dir, "data.yaml")
    out_posix = out_dir.replace("\\", "/")
    yaml_text = (
        f"path: {out_posix}\n"
        "train: images/train\n"
        "val: images/val\n"
        f"kpt_shape: [{len(KEYPOINT_NAMES)}, 3]\n"
        f"flip_idx: {FLIP_IDX}\n"
        "names:\n"
        "  0: mouse\n"
    )
    with open(yaml_path, "w", encoding="utf-8") as yf:
        yf.write(yaml_text)

    stats = {
        "total": len(usable),
        "train": len(train_recs),
        "val": len(val_recs),
        "train_exported": n_train_exp,
        "val_exported": n_val_exp,
    }
    return yaml_path, stats


def _read_yolo_pose_label(lbl_path: str, w: int, h: int) -> tuple[list[float], list[list[float]]]:
    with open(lbl_path, encoding="utf-8") as lf:
        cols = [float(x) for x in lf.read().strip().split()]
    cx, cy, bw, bh = cols[1], cols[2], cols[3], cols[4]
    bbox = [
        (cx - 0.5 * bw) * w,
        (cy - 0.5 * bh) * h,
        (cx + 0.5 * bw) * w,
        (cy + 0.5 * bh) * h,
    ]
    kps = []
    for j in range(len(KEYPOINT_NAMES)):
        base = 5 + j * 3
        if base + 2 < len(cols) and cols[base + 2] > 0:
            kps.append([cols[base] * w, cols[base + 1] * h, 2])
        else:
            kps.append([0.0, 0.0, 0])
    return bbox, kps


def train_yolo_pose(
    dataset_dir: str,
    base_model: str = "yolo11s-pose.pt",
    epochs: int = 150,
    imgsz: int = 320,
    batch: int = 16,
    out_model: str = DEFAULT_OUT_MODEL,
    allow_prelabeled: bool = False,
    log_cb: Callable[[str], None] = print,
) -> str:
    """Exports verified mouse crops, trains stabilized Ultralytics YOLO-Pose, and previews validation."""
    import torch
    from ultralytics import YOLO

    yaml_path, stats = export_yolo_pose_dataset(
        dataset_dir,
        allow_prelabeled=allow_prelabeled,
        crop_mode=True,
    )
    dev = "mps" if torch.backends.mps.is_available() else ("cuda:0" if torch.cuda.is_available() else "cpu")
    log_cb(
        f"🚀 Hotpad YOLO-Pose tanítás indul: train={stats['train_exported']} ({stats['train']} alap kép x4), "
        f"val={stats['val_exported']}, base={base_model}, epochs={epochs}, imgsz={imgsz}, device={dev}"
    )

    runs_dir = os.path.join(dataset_dir, "runs")
    model = YOLO(base_model)
    results = model.train(
        data=yaml_path,
        epochs=epochs,
        patience=60,
        imgsz=imgsz,
        batch=batch,
        device=dev,
        amp=False,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        cos_lr=True,
        warmup_epochs=5.0,
        project=runs_dir,
        name="hotpad_pose",
        exist_ok=True,
        degrees=25.0,
        fliplr=0.5,
        flipud=0.0,
        scale=0.30,
        translate=0.12,
        hsv_h=0.015,
        hsv_s=0.30,
        hsv_v=0.30,
        mosaic=0.0,
        erasing=0.0,
        auto_augment=None,
        pose=15.0,
        workers=0,
    )
    save_dir = str(getattr(results, "save_dir", os.path.join(runs_dir, "hotpad_pose")))
    best_pt = os.path.join(save_dir, "weights", "best.pt")
    if not os.path.isfile(best_pt):
        best_pt = os.path.join(save_dir, "weights", "last.pt")
    if not os.path.isfile(best_pt):
        raise RuntimeError(f"Nem készült el a best.pt súlyfájl: {save_dir}")

    os.makedirs(os.path.dirname(os.path.abspath(out_model)), exist_ok=True)
    shutil.copy2(best_pt, out_model)
    cache_pt = os.path.expanduser(os.path.join("~", ".cache", "mouseanalyzer", hpe.DEFAULT_HOTPAD_YOLO_MODEL))
    os.makedirs(os.path.dirname(cache_pt), exist_ok=True)
    if os.path.abspath(out_model) != os.path.abspath(cache_pt):
        shutil.copy2(best_pt, cache_pt)

    # Validation metrics & visual preview directly on exported val crops
    trained = YOLO(out_model)
    val_metrics = trained.val(data=yaml_path, imgsz=imgsz, device=dev, verbose=False)
    box_map50 = float(getattr(getattr(val_metrics, "box", None), "map50", 0.0) or 0.0)
    pose_map50 = float(getattr(getattr(val_metrics, "pose", None), "map50", 0.0) or 0.0)
    log_cb(f"✅ Modell mentve: {out_model} (és {cache_pt})")
    log_cb(f"📊 Val mAP50: Box={box_map50:.3f} | Pose={pose_map50:.3f}")

    val_imgs_dir = os.path.join(dataset_dir, "yolo_export", "images", "val")
    val_lbls_dir = os.path.join(dataset_dir, "yolo_export", "labels", "val")
    val_names = sorted(f for f in os.listdir(val_imgs_dir) if f.lower().endswith((".jpg", ".jpeg", ".png")))[:8]
    pairs = []
    for vn in val_names:
        vimg = cv2.imread(os.path.join(val_imgs_dir, vn))
        lbl_p = os.path.join(val_lbls_dir, os.path.splitext(vn)[0] + ".txt")
        if vimg is None or not os.path.isfile(lbl_p):
            continue
        vh, vw = vimg.shape[:2]
        gt_box, gt_kps = _read_yolo_pose_label(lbl_p, vw, vh)
        preds = trained.predict([vimg], imgsz=imgsz, conf=0.10, verbose=False, device=dev)
        pkps = [[0.0, 0.0, 0] for _ in KEYPOINT_NAMES]
        pbbox = gt_box
        if preds and getattr(preds[0], "keypoints", None) is not None and preds[0].keypoints.data is not None:
            kd = preds[0].keypoints.data
            if hasattr(kd, "detach"):
                kd = kd.detach().cpu().numpy()
            if kd.ndim == 3 and kd.shape[0] > 0:
                pkps = [[float(kd[0, j, 0]), float(kd[0, j, 1]), 2 if float(kd[0, j, 2]) >= 0.25 else 0] for j in range(len(KEYPOINT_NAMES))]
            boxes = getattr(preds[0], "boxes", None)
            if boxes is not None and getattr(boxes, "xyxy", None) is not None and len(boxes.xyxy) > 0:
                b0 = boxes.xyxy[0]
                if hasattr(b0, "detach"):
                    b0 = b0.detach().cpu().numpy()
                pbbox = [float(b0[0]), float(b0[1]), float(b0[2]), float(b0[3])]
        short_id = os.path.splitext(vn)[0].split("_")[0]
        gt_tile = _draw_pose_on_crop(vimg, gt_box, gt_kps, f"GT: {short_id}")
        pr_tile = _draw_pose_on_crop(vimg, pbbox, pkps, f"PRED: {short_id}")
        pairs.append(np.hstack([gt_tile, pr_tile]))
    if pairs:
        prev_out = os.path.join(dataset_dir, "val_preview.jpg")
        hpe.save_image_unicode(prev_out, np.vstack(pairs), quality=92)
        log_cb(f"🖼️ Validációs előnézet: {prev_out}")

    return out_model


def score_pose_uncertainty(
    kps_row: Optional[np.ndarray],
    rec: dict[str, Any],
) -> tuple[float, str]:
    """
    Scores how hard/uncertain one frame is for Active Learning hard-frame mining.
    Combines missing/low-confidence YOLO keypoints, nose-neck anatomical flips,
    and extreme rearing/curled postures.
    """
    if kps_row is None or getattr(kps_row, "ndim", 0) != 2:
        return 3.0, "missed"

    confs = []
    pts: dict[str, tuple[float, float, float]] = {}
    for nm in KEYPOINT_NAMES:
        idx = hpe.BP_IDX[nm]
        if idx < kps_row.shape[0]:
            x, y, c = float(kps_row[idx, 0]), float(kps_row[idx, 1]), float(kps_row[idx, 2])
            pts[nm] = (x, y, c)
            if c >= 0.15:
                confs.append(c)

    if len(confs) < 4:
        return 2.9, "missed"

    mean_c = float(np.mean(confs))
    min_c = float(np.min(confs))
    score = max(0.0, 0.85 - mean_c) * 2.2 + max(0.0, 0.60 - min_c) * 1.4
    reason = "low_conf"

    nose = pts.get("nose", (0.0, 0.0, 0.0))
    neck = pts.get("neck", (0.0, 0.0, 0.0))
    tb = pts.get("tail_base", (0.0, 0.0, 0.0))
    if nose[2] >= 0.25 and neck[2] >= 0.25 and tb[2] >= 0.25:
        vx, vy = neck[0] - tb[0], neck[1] - tb[1]
        vn2 = vx * vx + vy * vy
        if vn2 > 100.0:
            dx, dy = nose[0] - neck[0], nose[1] - neck[1]
            if (dx * vx + dy * vy) < -0.25 * vn2:
                score += 1.25
                reason = "anat_flip"

    le = pts.get("left_ear", (0.0, 0.0, 0.0))
    re = pts.get("right_ear", (0.0, 0.0, 0.0))
    if le[2] >= 0.25 and re[2] >= 0.25 and neck[2] >= 0.25 and tb[2] >= 0.25:
        ed = math.hypot(le[0] - re[0], le[1] - re[1])
        nt = math.hypot(neck[0] - tb[0], neck[1] - tb[1])
        if nt > 20.0 and ed > 0.75 * nt:
            score += 0.60
            if reason == "low_conf":
                reason = "anat_flip"

    over_wall = float(rec.get("over_wall_frac") or 0.0)
    t_asp = float(rec.get("torso_aspect") or 1.6)
    if over_wall >= 0.08 or t_asp <= 1.32:
        score += 0.45
        if reason == "low_conf" and mean_c > 0.72:
            reason = "extreme_pose"

    return round(float(score), 4), reason


def mine_hard_frames(
    videos_root: str,
    dataset_dir: str,
    model_path: Optional[str] = None,
    top_k: int = 20,
    max_videos: int = 16,
    use_sam: bool = True,
    log_cb: Callable[[str], None] = print,
) -> list[dict[str, Any]]:
    """
    Active Learning miner: runs fast detection + custom YOLO-Pose on videos,
    selects top-K most uncertain/extreme unseen frames, refines bboxes with SAM2.1,
    and appends them to annotations.json with status='active_learning'.
    """
    yolo_path = hpe.find_hotpad_yolo_model(model_path)
    if not yolo_path:
        raise RuntimeError("Nincs betanított hotpad_pose_ai.pt a bányászáshoz!")

    ann_path = os.path.join(dataset_dir, "annotations.json")
    if os.path.isfile(ann_path):
        data = _load_annotations(dataset_dir)
    else:
        data = {"keypoints_names": KEYPOINT_NAMES, "flip_idx": FLIP_IDX, "records": []}

    existing_keys = {(str(r.get("video", "")), int(r.get("frame_idx", -1))) for r in data["records"]}
    seen_videos = {str(r.get("video", "")).lower() for r in data["records"]}

    all_items = discover_hotpad_videos(videos_root)
    unseen = [it for it in all_items if it["name"].lower() not in seen_videos]
    seen_pool = [it for it in all_items if it["name"].lower() in seen_videos]
    scan_list = (unseen + seen_pool)[:max_videos]
    log_cb(f"⛏️ Active Learning bányászat indul: {len(scan_list)} videó ({len(unseen)} még nem látott), cél={top_k} képkocka.")

    pooled_cands: list[dict[str, Any]] = []
    idx_map = [hpe.BP_IDX[nm] for nm in KEYPOINT_NAMES]

    for v_i, it in enumerate(scan_list, start=1):
        cap = cv2.VideoCapture(it["path"])
        if not cap.isOpened():
            continue
        try:
            bg_bgr = hpe.compute_clean_hotpad_bg(cap)
            if bg_bgr is None:
                continue
            plate_info = hpe.detect_hotpad_plate_roi(bg_bgr)
            presence = hpe.scan_video_presence(cap, bg_bgr, plate_info, stride=10)
            active_recs = [
                r for r in presence["records"]
                if (presence["t0_sec"] - 0.1) <= r["sec"] <= (presence["t_end_sec"] + 0.1)
                and r.get("bbox") is not None
                and not r.get("hand_present")
                and (it["name"], int(r["frame_idx"])) not in existing_keys
            ]
            if not active_recs:
                continue
            if len(active_recs) > 40:
                sub_idxs = np.linspace(0, len(active_recs) - 1, 40, dtype=int)
                active_recs = [active_recs[int(idx)] for idx in sub_idxs]

            frames: list[np.ndarray] = []
            valid_recs: list[dict[str, Any]] = []
            for rec in active_recs:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(rec["frame_idx"]))
                ok, fr = cap.read()
                if ok and fr is not None:
                    frames.append(fr)
                    valid_recs.append(dict(rec))
        finally:
            cap.release()

        if not frames:
            continue
        bboxes = [r.get("dlc_bbox") or r["bbox"] for r in valid_recs]
        kps27, _, _ = hpe.run_yolo_hotpad_pose_on_frames(
            frames, bboxes=bboxes, plate_bbox=plate_info["bbox"], model_path=yolo_path, log_cb=None
        )
        scored = []
        for idx_f, (fr, rec) in enumerate(zip(frames, valid_recs, strict=False)):
            kr = kps27[idx_f] if (kps27 is not None and idx_f < len(kps27)) else None
            sc, reason = score_pose_uncertainty(kr, rec)
            scored.append((sc, reason, idx_f, fr, rec, kr))
        scored.sort(key=lambda t: t[0], reverse=True)

        picked_secs: list[float] = []
        per_vid_kept = 0
        for sc, reason, _idx_f, fr, rec, kr in scored:
            if per_vid_kept >= 3:
                break
            if any(abs(float(rec["sec"]) - ps) < 1.5 for ps in picked_secs):
                continue
            picked_secs.append(float(rec["sec"]))
            per_vid_kept += 1
            pooled_cands.append({
                "score": sc,
                "reason": reason,
                "item": it,
                "frame": fr,
                "rec": rec,
                "plate_info": plate_info,
                "kps_row": kr,
            })
        log_cb(f"  [{v_i}/{len(scan_list)}] {it['name']}: max nehézség={scored[0][0]:.2f} ({scored[0][1]})")

    pooled_cands.sort(key=lambda c: c["score"], reverse=True)
    chosen = pooled_cands[: max(1, int(top_k))]
    if not chosen:
        log_cb("ℹ️ Nem találtam új, nehezen jósolható képkockát.")
        return []

    if use_sam:
        for cand in chosen:
            ref_list = hpe.refine_records_with_sam([cand["frame"]], [cand["rec"]], cand["plate_info"], log_cb=None)
            if ref_list:
                cand["rec"] = ref_list[0]

    os.makedirs(os.path.join(dataset_dir, "images"), exist_ok=True)
    next_id = max((int(r.get("id", 0)) for r in data["records"]), default=0) + 1
    added: list[dict[str, Any]] = []
    for cand in chosen:
        it = cand["item"]
        fr = cand["frame"]
        rec = cand["rec"]
        fh, fw = fr.shape[:2]
        safe_id = "".join(c for c in str(it["id"]) if c.isalnum() or c in ("-", "_")) or "v"
        fname = f"{safe_id}_f{int(rec['frame_idx']):05d}_al_{cand['reason']}.jpg"
        rel_img = os.path.join("images", fname)
        hpe.save_image_unicode(os.path.join(dataset_dir, rel_img), fr, quality=95)

        kr = cand["kps_row"]
        kps8: list[list[float]] = []
        if kr is not None:
            for bp_i in idx_map:
                kx, ky, kc = float(kr[bp_i, 0]), float(kr[bp_i, 1]), float(kr[bp_i, 2])
                if kc >= 0.25 and 0.0 <= kx < fw and 0.0 <= ky < fh:
                    kps8.append([round(kx, 1), round(ky, 1), 2])
                else:
                    kps8.append([0.0, 0.0, 0])
        else:
            kps8 = [[0.0, 0.0, 0] for _ in KEYPOINT_NAMES]

        new_rec = {
            "id": next_id,
            "image": rel_img,
            "width": int(fw),
            "height": int(fh),
            "video": it["name"],
            "video_path": it["path"],
            "animal_id": it["id"],
            "frame_idx": int(rec["frame_idx"]),
            "sec": round(float(rec["sec"]), 2),
            "tag": f"al_{cand['reason']}",
            "uncertainty": cand["score"],
            "bbox": _bbox_from_xywh_clipped(rec.get("bbox"), fw, fh, pad=8),
            "keypoints": kps8,
            "status": "active_learning",
        }
        next_id += 1
        data["records"].append(new_rec)
        added.append(new_rec)

    _save_annotations(dataset_dir, data)
    prev_path = _render_dataset_preview(dataset_dir, {"records": added}, out_name="active_learning_preview.jpg")
    log_cb(f"✅ Active Learning kész: +{len(added)} nehéz képkocka hozzáadva -> {ann_path}")
    if prev_path:
        log_cb(f"🖼️ Előnézet: {prev_path}")
    return added


class HotpadPoseLabeler:
    """Interactive Tkinter + PIL keypoint annotation & verification studio for 8 Hotpad keypoints."""

    def __init__(self, dataset_dir: str) -> None:
        import tkinter as tk
        from tkinter import messagebox
        from PIL import Image, ImageTk

        self.tk = tk
        self.messagebox = messagebox
        self.Image = Image
        self.ImageTk = ImageTk

        self.dataset_dir = dataset_dir
        self.data = _load_annotations(dataset_dir)
        self.records: list[dict[str, Any]] = self.data["records"]
        if not self.records:
            raise ValueError("Az annotations.json nem tartalmaz képkockákat.")

        # Jump to first active-learning or unverified frame automatically
        self.idx = next(
            (i for i, r in enumerate(self.records) if r.get("status") in ("active_learning", "prelabeled")),
            0,
        )
        self.active_kp = 0
        self.zoom_mode = True
        self.canvas_w = 680
        self.canvas_h = 680
        self._dragging_kp: Optional[int] = None
        self._view_tf = (0, 0, 1.0, 0, 0)  # rx1, ry1, scale, ox, oy
        self._tk_main = None
        self._tk_thumb = None
        self._img_cache: dict[str, Any] = {}

        self.root = tk.Tk()
        self.root.title("Hotpad Pose Jelölő — 8 kulcspont (Orr -> Faroktő)")
        self.root.configure(bg="#0f172a")

        main_fr = tk.Frame(self.root, bg="#0f172a")
        main_fr.pack(fill="both", expand=True, padx=10, pady=10)

        self.canvas = tk.Canvas(main_fr, width=self.canvas_w, height=self.canvas_h, bg="#020617", highlightthickness=1, highlightbackground="#334155")
        self.canvas.pack(side="left", fill="both", expand=False)
        self.canvas.bind("<Button-1>", self._on_left_down)
        self.canvas.bind("<B1-Motion>", self._on_left_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_left_up)
        self.canvas.bind("<Button-3>", self._on_right_click)
        self.canvas.bind("<Button-2>", self._on_right_click)

        side = tk.Frame(main_fr, width=320, bg="#1e293b", padx=12, pady=10)
        side.pack(side="right", fill="y", padx=(10, 0))

        self.lbl_progress = tk.Label(side, text="", fg="#38bdf8", bg="#1e293b", font=("Helvetica", 12, "bold"), anchor="w", justify="left")
        self.lbl_progress.pack(fill="x")
        self.lbl_meta = tk.Label(side, text="", fg="#e2e8f0", bg="#1e293b", font=("Helvetica", 10), anchor="w", justify="left")
        self.lbl_meta.pack(fill="x", pady=(2, 8))

        self.thumb_lbl = tk.Label(side, bg="#020617")
        self.thumb_lbl.pack(pady=(0, 8))

        tk.Label(side, text="Aktív kulcspont (1–8):", fg="#cbd5e1", bg="#1e293b", font=("Helvetica", 10, "bold"), anchor="w").pack(fill="x")
        self.kp_buttons: list[Any] = []
        for k_i, label in enumerate(KEYPOINT_LABELS_HU):
            btn = tk.Button(
                side,
                text=label,
                anchor="w",
                font=("Helvetica", 10),
                relief="flat",
                padx=8,
                pady=2,
                command=lambda j=k_i: self._select_kp(j),
            )
            btn.pack(fill="x", pady=1)
            self.kp_buttons.append(btn)

        ctrl_fr = tk.Frame(side, bg="#1e293b")
        ctrl_fr.pack(fill="x", pady=(10, 6))
        tk.Button(ctrl_fr, text="Előző (←)", command=self._prev_frame, width=13).grid(row=0, column=0, padx=2, pady=2)
        tk.Button(ctrl_fr, text="Kész + Tovább (Space)", bg="#10b981", command=self._verify_next, width=18).grid(row=0, column=1, padx=2, pady=2)
        tk.Button(ctrl_fr, text="Takart (Jobb klikk)", command=self._hide_active_kp, width=13).grid(row=1, column=0, padx=2, pady=2)
        tk.Button(ctrl_fr, text="Zoom (Z)", command=self._toggle_zoom, width=18).grid(row=1, column=1, padx=2, pady=2)
        tk.Button(ctrl_fr, text="Összes törlése (D)", command=self._clear_all_kps, width=13).grid(row=2, column=0, padx=2, pady=2)
        tk.Button(ctrl_fr, text="Kihagy (X)", bg="#f59e0b", command=self._skip_frame, width=18).grid(row=2, column=1, padx=2, pady=2)

        help_txt = (
            "Vezérlés:\n"
            "• Bal klikk / húzás: pont áthúzás vagy lerakás\n"
            "• Jobb klikk / V / 0: aktív pont takart (v=0)\n"
            "• 1–8: pont választás | D: mind töröl (újrakezd)\n"
            "• B: bbox igazítás | Z: zoom/teljes kép\n"
            "• Space / Enter / →: Ellenőrzött + Köv.\n"
            "• Q / Esc: Mentés és kilépés"
        )
        tk.Label(side, text=help_txt, fg="#94a3b8", bg="#1e293b", font=("Helvetica", 9), justify="left", anchor="w").pack(fill="x", pady=(8, 0))

        self.root.bind("<Left>", lambda e: self._prev_frame())
        self.root.bind("<Right>", lambda e: self._verify_next())
        self.root.bind("<space>", lambda e: self._verify_next())
        self.root.bind("<Return>", lambda e: self._verify_next())
        self.root.bind("x", lambda e: self._skip_frame())
        self.root.bind("X", lambda e: self._skip_frame())
        self.root.bind("z", lambda e: self._toggle_zoom())
        self.root.bind("Z", lambda e: self._toggle_zoom())
        self.root.bind("d", lambda e: self._clear_all_kps())
        self.root.bind("D", lambda e: self._clear_all_kps())
        self.root.bind("v", lambda e: self._hide_active_kp())
        self.root.bind("V", lambda e: self._hide_active_kp())
        self.root.bind("0", lambda e: self._hide_active_kp())
        self.root.bind("b", lambda e: self._fit_bbox())
        self.root.bind("B", lambda e: self._fit_bbox())
        for num in range(1, 9):
            self.root.bind(str(num), lambda e, j=num - 1: self._select_kp(j))
        self.root.bind("q", lambda e: self._quit())
        self.root.bind("<Escape>", lambda e: self._quit())
        self.root.protocol("WM_DELETE_WINDOW", self._quit)

        self._render()

    def _cur(self) -> dict[str, Any]:
        return self.records[self.idx]

    def _save(self) -> None:
        _save_annotations(self.dataset_dir, self.data)

    def _load_pil(self, rel_img: str) -> Any:
        if rel_img not in self._img_cache:
            path = os.path.join(self.dataset_dir, rel_img)
            self._img_cache[rel_img] = self.Image.open(path).convert("RGB")
        return self._img_cache[rel_img]

    def _select_kp(self, j: int) -> None:
        self.active_kp = int(j) % len(KEYPOINT_NAMES)
        self._render_overlay()

    def _clear_all_kps(self) -> None:
        self._cur()["keypoints"] = [[0.0, 0.0, 0] for _ in KEYPOINT_NAMES]
        self.active_kp = 0
        self._save()
        self._render_overlay()

    def _hide_active_kp(self) -> None:
        self._cur()["keypoints"][self.active_kp] = [0.0, 0.0, 0]
        self.active_kp = (self.active_kp + 1) % len(KEYPOINT_NAMES)
        self._save()
        self._render_overlay()

    def _fit_bbox(self) -> None:
        rec = self._cur()
        vis = [k for k in rec["keypoints"] if float(k[2]) > 0]
        if len(vis) >= 2:
            xs = [float(k[0]) for k in vis]
            ys = [float(k[1]) for k in vis]
            pad = max(24.0, 0.25 * max(max(xs) - min(xs), max(ys) - min(ys)))
            w, h = float(rec["width"]), float(rec["height"])
            rec["bbox"] = [
                round(max(0.0, min(xs) - pad), 1),
                round(max(0.0, min(ys) - pad), 1),
                round(min(w, max(xs) + pad), 1),
                round(min(h, max(ys) + pad), 1),
            ]
            self._save()
            self._render()

    def _toggle_zoom(self) -> None:
        self.zoom_mode = not self.zoom_mode
        self._render()

    def _prev_frame(self) -> None:
        self._save()
        self.idx = (self.idx - 1) % len(self.records)
        self.active_kp = 0
        self._render()

    def _verify_next(self) -> None:
        rec = self._cur()
        n_vis = sum(1 for k in rec["keypoints"] if float(k[2]) > 0)
        if n_vis < 4:
            self.messagebox.showwarning("Kevés pont", "Legalább 4 látható kulcspontot adj meg, vagy használd a Kihagy (X) gombot!")
            return
        rec["bbox"] = _expand_bbox_around_kps(rec["bbox"], rec["keypoints"], int(rec["width"]), int(rec["height"]), pad=10.0)
        rec["status"] = "verified"
        self._save()
        if self.idx + 1 < len(self.records):
            self.idx += 1
            self.active_kp = 0
            self._render()
        else:
            n_ver = sum(1 for r in self.records if r.get("status") == "verified")
            self.messagebox.showinfo("Kész", f"Végére értél! Ellenőrzött képek: {n_ver}/{len(self.records)}. Most bezárhatod és indíthatod a train parancsot.")
            self._render()

    def _skip_frame(self) -> None:
        self._cur()["status"] = "skipped"
        self._save()
        if self.idx + 1 < len(self.records):
            self.idx += 1
            self.active_kp = 0
        self._render()

    def _canvas_to_img(self, cx: float, cy: float) -> tuple[float, float]:
        rx1, ry1, scale, ox, oy = self._view_tf
        rec = self._cur()
        ix = float(np.clip(rx1 + (cx - ox) / max(1e-6, scale), 0.0, float(rec["width"] - 1)))
        iy = float(np.clip(ry1 + (cy - oy) / max(1e-6, scale), 0.0, float(rec["height"] - 1)))
        return ix, iy

    def _img_to_canvas(self, ix: float, iy: float) -> tuple[float, float]:
        rx1, ry1, scale, ox, oy = self._view_tf
        return (ox + (ix - rx1) * scale, oy + (iy - ry1) * scale)

    def _on_left_down(self, event: Any) -> None:
        rec = self._cur()
        best_j = None
        best_d = 16.0
        for j, k in enumerate(rec["keypoints"]):
            if float(k[2]) <= 0:
                continue
            kx, ky = self._img_to_canvas(float(k[0]), float(k[1]))
            d = math.hypot(event.x - kx, event.y - ky)
            if d < best_d:
                best_d = d
                best_j = j
        if best_j is not None:
            self._dragging_kp = best_j
            self.active_kp = best_j
        else:
            ix, iy = self._canvas_to_img(event.x, event.y)
            rec["keypoints"][self.active_kp] = [round(ix, 1), round(iy, 1), 2]
            self._dragging_kp = None
            self.active_kp = (self.active_kp + 1) % len(KEYPOINT_NAMES)
        self._render_overlay()

    def _on_left_drag(self, event: Any) -> None:
        if self._dragging_kp is None:
            return
        ix, iy = self._canvas_to_img(event.x, event.y)
        self._cur()["keypoints"][self._dragging_kp] = [round(ix, 1), round(iy, 1), 2]
        self._render_overlay()

    def _on_left_up(self, _event: Any) -> None:
        if self._dragging_kp is not None:
            self._dragging_kp = None
            self._save()

    def _on_right_click(self, _event: Any) -> None:
        self._hide_active_kp()

    def _quit(self) -> None:
        self._save()
        self.root.destroy()

    def _render(self) -> None:
        rec = self._cur()
        pil = self._load_pil(rec["image"])
        w, h = pil.size
        x1, y1, x2, y2 = [float(v) for v in rec["bbox"][:4]]
        if self.zoom_mode:
            side = max(220.0, max(x2 - x1, y2 - y1) * 2.25)
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            rx1 = max(0, int(round(cx - 0.5 * side)))
            ry1 = max(0, int(round(cy - 0.5 * side)))
            rx2 = min(w, int(round(rx1 + side)))
            ry2 = min(h, int(round(ry1 + side)))
            if rx2 == w:
                rx1 = max(0, int(round(w - side)))
            if ry2 == h:
                ry1 = max(0, int(round(h - side)))
        else:
            rx1, ry1, rx2, ry2 = 0, 0, w, h

        crop = pil.crop((rx1, ry1, rx2, ry2))
        cw, ch = crop.size
        scale = min(self.canvas_w / float(max(1, cw)), self.canvas_h / float(max(1, ch)))
        nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
        ox = (self.canvas_w - nw) // 2
        oy = (self.canvas_h - nh) // 2
        self._view_tf = (rx1, ry1, scale, ox, oy)

        disp = crop.resize((nw, nh), self.Image.Resampling.BILINEAR)
        self._tk_main = self.ImageTk.PhotoImage(disp)

        # Full-frame orientation thumbnail
        from PIL import ImageDraw

        tw = 135
        th = max(120, int(round(tw * h / float(max(1, w)))))
        thumb = pil.resize((tw, th), self.Image.Resampling.BILINEAR)
        draw = ImageDraw.Draw(thumb)
        s_th = tw / float(max(1, w))
        draw.rectangle([rx1 * s_th, ry1 * s_th, rx2 * s_th, ry2 * s_th], outline="#facc15", width=2)
        self._tk_thumb = self.ImageTk.PhotoImage(thumb)
        self.thumb_lbl.configure(image=self._tk_thumb)

        self._render_overlay()

    def _render_overlay(self) -> None:
        rec = self._cur()
        n_ver = sum(1 for r in self.records if r.get("status") == "verified")
        n_skip = sum(1 for r in self.records if r.get("status") == "skipped")
        status = rec.get("status", "prelabeled")
        self.lbl_progress.configure(text=f"Kép {self.idx + 1}/{len(self.records)}  |  Kész: {n_ver}  |  Kihagyva: {n_skip}")
        self.lbl_meta.configure(text=f"{rec['video']}  ({rec.get('sec', 0):.2f}s, {rec.get('tag', '')})\nÁllapot: {status.upper()}")

        self.canvas.delete("all")
        if self._tk_main is not None:
            _, _, _, ox, oy = self._view_tf
            self.canvas.create_image(ox, oy, anchor="nw", image=self._tk_main)

        x1, y1, x2, y2 = [float(v) for v in rec["bbox"][:4]]
        bx1, by1 = self._img_to_canvas(x1, y1)
        bx2, by2 = self._img_to_canvas(x2, y2)
        self.canvas.create_rectangle(bx1, by1, bx2, by2, outline="#10b981", width=2, dash=(4, 3))

        pts: dict[int, tuple[float, float]] = {}
        kps = rec["keypoints"]
        for j, k in enumerate(kps):
            vis = float(k[2]) > 0
            btn_fg = "#f8fafc" if vis else "#64748b"
            btn_bg = "#2563eb" if j == self.active_kp else ("#0f172a" if vis else "#334155")
            tag_sym = "●" if vis else "○"
            self.kp_buttons[j].configure(text=f"{tag_sym} {KEYPOINT_LABELS_HU[j]}", bg=btn_bg, fg=btn_fg)
            if vis:
                pts[j] = self._img_to_canvas(float(k[0]), float(k[1]))

        for a, b in KEYPOINT_EDGES:
            if a in pts and b in pts:
                self.canvas.create_line(pts[a][0], pts[a][1], pts[b][0], pts[b][1], fill="#facc15", width=2)

        for j, (px, py) in pts.items():
            col = KEYPOINT_COLORS_HEX[j]
            r = 8 if j == self.active_kp else 6
            outline = "#ffffff" if j == self.active_kp else "#020617"
            self.canvas.create_oval(px - r, py - r, px + r, py + r, fill=col, outline=outline, width=2)
            self.canvas.create_text(px + 10, py - 10, text=str(j + 1), fill="#ffffff", font=("Helvetica", 11, "bold"))

    def run(self) -> None:
        self.root.mainloop()


def main() -> int:
    parser = argparse.ArgumentParser(description="Hotpad 8-keypoint YOLO-Pose trainer")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ext = sub.add_parser("extract", help="Extract balanced active frames and pre-label with SAM + DLC")
    p_ext.add_argument("--videos", required=True, help="Directory with hotpad videos")
    p_ext.add_argument("--dataset", default=DEFAULT_DATASET_DIR, help="Output dataset directory")
    p_ext.add_argument("--per-video", type=int, default=4, help="Keyframes per video (default 4)")
    p_ext.add_argument("--max-videos", type=int, default=12, help="Maximum videos to sample (default 12)")
    p_ext.add_argument("--sam", dest="use_sam", action="store_true", default=True, help="Refine bboxes with SAM2.1 (default)")
    p_ext.add_argument("--no-sam", dest="use_sam", action="store_false", help="Skip SAM refinement")
    p_ext.add_argument("--dlc", dest="use_dlc", action="store_true", default=True, help="Pre-label keypoints with DLC (default)")
    p_ext.add_argument("--no-dlc", dest="use_dlc", action="store_false", help="Skip DLC pre-labeling")

    p_lbl = sub.add_parser("label", help="Launch interactive Tkinter keypoint verification/labeling UI")
    p_lbl.add_argument("--dataset", default=DEFAULT_DATASET_DIR, help="Dataset directory")

    p_trn = sub.add_parser("train", help="Export YOLO-Pose dataset and train yolo11s-pose")
    p_trn.add_argument("--dataset", default=DEFAULT_DATASET_DIR, help="Dataset directory")
    p_trn.add_argument("--base-model", default="yolo11s-pose.pt", help="Base Ultralytics pose weights")
    p_trn.add_argument("--epochs", type=int, default=150, help="Training epochs (default 150)")
    p_trn.add_argument("--imgsz", type=int, default=320, help="Input crop size (default 320)")
    p_trn.add_argument("--batch", type=int, default=16, help="Batch size (default 16)")
    p_trn.add_argument("--out", default=DEFAULT_OUT_MODEL, help="Output weight path (default assets/hotpad_pose_ai.pt)")
    p_trn.add_argument("--allow-prelabeled", action="store_true", help="Allow training on unverified pre-labels (testing only)")

    p_mine = sub.add_parser("mine", help="Mine hardest uncertain frames (Active Learning) into dataset")
    p_mine.add_argument("--videos", required=True, help="Directory with hotpad videos")
    p_mine.add_argument("--dataset", default=DEFAULT_DATASET_DIR, help="Dataset directory")
    p_mine.add_argument("--yolo-pose", default=None, help="Optional YOLO-Pose .pt path")
    p_mine.add_argument("--top-k", type=int, default=20, help="Number of hard frames to add (default 20)")
    p_mine.add_argument("--max-videos", type=int, default=16, help="Maximum videos to scan (default 16)")
    p_mine.add_argument("--sam", dest="use_sam", action="store_true", default=True, help="Refine mined bboxes with SAM2.1 (default)")
    p_mine.add_argument("--no-sam", dest="use_sam", action="store_false", help="Skip SAM refinement")

    args = parser.parse_args()
    if args.cmd == "extract":
        extract_dataset(
            args.videos,
            args.dataset,
            per_video=args.per_video,
            max_videos=args.max_videos,
            use_sam=args.use_sam,
            use_dlc=args.use_dlc,
        )
        return 0
    if args.cmd == "label":
        HotpadPoseLabeler(args.dataset).run()
        return 0
    if args.cmd == "train":
        train_yolo_pose(
            args.dataset,
            base_model=args.base_model,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            out_model=args.out,
            allow_prelabeled=args.allow_prelabeled,
        )
        return 0
    if args.cmd == "mine":
        mine_hard_frames(
            args.videos,
            args.dataset,
            model_path=args.yolo_pose,
            top_k=args.top_k,
            max_videos=args.max_videos,
            use_sam=args.use_sam,
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
