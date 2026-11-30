"""
Hotpad (Hotplate) top-view behavioral analysis engine for MouseAnalyzer PRO.

Detects timer start (t0: experimenter hand/tail-hold removed, all 4 paws on plate),
cutoff/removal end (t_end: min(t0 + 30s, hand re-entry, EOF)), and all behavioral
anomaly events (Rearing, Paw Licking, Jump/Flinch) with relative & video timestamps
using DeepLabCut 3.x SuperAnimal-TopViewMouse + OpenCV multi-channel fusion.
"""

from __future__ import annotations

import csv
import math
import os
import threading
from typing import Any, Callable, Optional

import cv2
import numpy as np

DEFAULT_CUTOFF_SEC = 30.0
DEFAULT_DLC_MODEL = "hrnet_w32"

EVENT_REARING = "REARING"
EVENT_PAW_LICKING = "PAW_LICKING"
EVENT_JUMP_FLINCH = "JUMP_FLINCH"

EVENT_LABELS_HU = {
    EVENT_REARING: "Ágaskodás",
    EVENT_PAW_LICKING: "Lábnyalogatás",
    EVENT_JUMP_FLINCH: "Ugrás / Rángás",
}

EVENT_LABELS_EN = {
    EVENT_REARING: "Rearing",
    EVENT_PAW_LICKING: "Paw licking",
    EVENT_JUMP_FLINCH: "Jump / Flinch",
}

EVENT_COLORS_BGR = {
    EVENT_REARING: (0, 165, 255),      # Amber / Orange
    EVENT_PAW_LICKING: (255, 100, 220), # Magenta
    EVENT_JUMP_FLINCH: (0, 60, 255),    # Red
}

HOTPAD_BODYPARTS = [
    "nose", "left_ear", "right_ear", "left_ear_tip", "right_ear_tip",
    "left_eye", "right_eye", "neck", "mid_back", "mouse_center",
    "mid_backend", "mid_backend2", "mid_backend3", "tail_base",
    "tail1", "tail2", "tail3", "tail4", "tail5",
    "left_shoulder", "left_midside", "left_hip",
    "right_shoulder", "right_midside", "right_hip",
    "tail_end", "head_midpoint",
]
BP_IDX = {name: i for i, name in enumerate(HOTPAD_BODYPARTS)}

SKELETON_EDGES = [
    ("nose", "head_midpoint"),
    ("head_midpoint", "neck"),
    ("left_ear", "head_midpoint"),
    ("right_ear", "head_midpoint"),
    ("neck", "mid_back"),
    ("mid_back", "mouse_center"),
    ("mouse_center", "mid_backend"),
    ("mid_backend", "mid_backend2"),
    ("mid_backend2", "tail_base"),
    ("neck", "left_shoulder"),
    ("left_shoulder", "left_midside"),
    ("left_midside", "left_hip"),
    ("left_hip", "tail_base"),
    ("neck", "right_shoulder"),
    ("right_shoulder", "right_midside"),
    ("right_midside", "right_hip"),
    ("right_hip", "tail_base"),
    ("tail_base", "tail1"),
    ("tail1", "tail2"),
    ("tail2", "tail3"),
]

_DLC_LOCK = threading.Lock()
_DLC_RUNNER_CACHE: dict[tuple[str, str], tuple[Any, list[str]]] = {}


def _sanitize_csv_cell(val: Any) -> Any:
    if not isinstance(val, str) or not val:
        return val
    if val[0] in ("=", "+", "-", "@", "\t", "\r", "\n") or val.lstrip().startswith(("=", "+", "-", "@")):
        if val[0] == "-":
            body = val[1:].replace(",", ".", 1)
            if body and body.replace(".", "", 1).isdigit():
                return val
        return f"'{val}"
    return val


def _fmt_num(val: float, fmt_str: str = "{:.2f}", use_comma: bool = False) -> str:
    s = fmt_str.format(float(val))
    return s.replace(".", ",") if use_comma else s


def encode_frame_jpg(frame: np.ndarray, quality: int = 86) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return buf.tobytes() if ok else b""


def decode_frame_jpg(buf: Optional[bytes]) -> Optional[np.ndarray]:
    if not buf:
        return None
    arr = np.frombuffer(buf, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def save_image_unicode(path: str, img: np.ndarray, quality: int = 92) -> bool:
    """Saves an image safely even when the target path contains accented/non-ASCII characters."""
    if img is None:
        return False
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    ext = os.path.splitext(path)[1].lower() or ".jpg"
    params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        return False
    with open(path, "wb") as fh:
        fh.write(buf.tobytes())
    return True


def compute_clean_hotpad_bg(cap: cv2.VideoCapture, num_samples: int = 30) -> Optional[np.ndarray]:
    """
    Computes a clean empty-plate BGR background image.
    Prefers static empty early frames when available; falls back to temporal median
    across the full recording if the mouse is already present on frame 0.
    """
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total_frames <= 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, fr = cap.read()
        return fr if ok else None

    idxs = np.linspace(0, max(0, total_frames - 2), min(num_samples, total_frames), dtype=int)
    samples = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, fr = cap.read()
        if ok and fr is not None:
            samples.append(fr)
    if not samples:
        return None

    median_bg = np.median(np.stack(samples, axis=0), axis=0).astype(np.uint8)

    # Check if early frames (first ~1.5s or first 5 frames) are empty relative to median_bg
    early_frames = []
    for fi in range(0, min(total_frames, 36), 6):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        if ok and fr is not None:
            diff_pct = float(np.mean(np.max(cv2.absdiff(fr, median_bg), axis=2) > 26))
            if diff_pct < 0.015:
                early_frames.append(fr)

    if len(early_frames) >= 2:
        return np.median(np.stack(early_frames, axis=0), axis=0).astype(np.uint8)
    return median_bg


def detect_hotpad_plate_roi(bg_bgr: np.ndarray) -> dict[str, Any]:
    """
    Segments the black hotpad surface from surrounding cardboard walls and top tubes.
    Fills specular glare holes inside the plate contour and computes wall distance transform.
    """
    h, w = bg_bgr.shape[:2]
    hsv = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2GRAY)

    # Black/dark-gray hotpad has low saturation and darker intensity than tan cardboard,
    # while center specular glare has low saturation (S < 55) even when gray is bright.
    sat = hsv[:, :, 1]
    b_ch = bg_bgr[:, :, 0].astype(np.int16)
    r_ch = bg_bgr[:, :, 2].astype(np.int16)
    warm_tan = (r_ch - b_ch) > 18

    raw_plate = ((sat < 68) & (~warm_tan) & (gray < 175)) | ((sat < 38) & (~warm_tan) & (gray < 235))
    mask = raw_plate.astype(np.uint8) * 255

    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 21))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)

    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    plate_mask = np.zeros((h, w), dtype=np.uint8)

    if cnts:
        best_c = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(best_c) >= 0.08 * (h * w):
            # Fill interior holes (specular highlight / debris) cleanly
            cv2.drawContours(plate_mask, [best_c], -1, 255, thickness=-1)
        else:
            cnts = []

    if not cnts:
        # Safe fallback central box if plate segmentation fails on an unusual synthetic frame
        px1, py1 = int(w * 0.14), int(h * 0.03)
        px2, py2 = int(w * 0.86), int(h * 0.93)
        cv2.rectangle(plate_mask, (px1, py1), (px2, py2), 255, -1)

    # Slight inward erosion (4 px) so wall edge reflections do not count as foreground
    plate_mask = cv2.erode(plate_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)), iterations=1)
    ys, xs = np.where(plate_mask > 0)
    if xs.size == 0:
        px, py, pw, ph = 0, 0, w, h
        plate_mask.fill(255)
    else:
        px = int(xs.min())
        py = int(ys.min())
        pw = int(xs.max() - px + 1)
        ph = int(ys.max() - py + 1)

    wall_dist_map = cv2.distanceTransform(plate_mask, cv2.DIST_L2, 5)
    return {
        "bbox": (px, py, pw, ph),
        "plate_mask": plate_mask,
        "wall_dist_map": wall_dist_map,
        "plate_area": int(np.count_nonzero(plate_mask)),
    }


def _detect_hand_and_mouse(
    frame_bgr: np.ndarray,
    bg_bgr: np.ndarray,
    plate_info: dict[str, Any],
) -> dict[str, Any]:
    """
    Detects experimenter hand/glove intrusion and the dark mouse silhouette on the hotpad.
    Returns dict with hand_present, mouse_present, bbox, area, centroid, touching_top,
    top_y, aspect, and pink_paw_score.
    """
    h, w = frame_bgr.shape[:2]
    plate_mask = plate_info["plate_mask"]
    plate_area = max(1, plate_info["plate_area"])
    px, py, pw, ph = plate_info["bbox"]

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    diff_bgr = cv2.absdiff(frame_bgr, bg_bgr)
    max_diff = np.max(diff_bgr, axis=2)

    # 1. Blue nitrile glove / sleeve / large bright hand intrusion (must differ from static bg!)
    b_ch = frame_bgr[:, :, 0].astype(np.int16)
    g_ch = frame_bgr[:, :, 1].astype(np.int16)
    r_ch = frame_bgr[:, :, 2].astype(np.int16)

    blue_glove = (max_diff > 24) & (
        ((hsv[:, :, 0] >= 88) & (hsv[:, :, 0] <= 134) & (hsv[:, :, 1] >= 65) & (hsv[:, :, 2] >= 75))
        | ((b_ch - r_ch >= 24) & (b_ch > g_ch) & (gray >= 85))
    )

    # Bright skin / white glove / large foreign occluder inside plate
    bright_intrusion = (max_diff > 32) & (gray > 155) & (plate_mask > 0)
    blue_area_frac = float(np.count_nonzero(blue_glove)) / float(h * w)
    bright_plate_frac = float(np.count_nonzero(bright_intrusion)) / float(plate_area)

    hand_mask = blue_glove | ((bright_plate_frac > 0.08) & bright_intrusion)
    hand_present = (blue_area_frac > 0.008) or (bright_plate_frac > 0.085)

    # Top entry drop-in strip (hand/arm lowering mouse by tail from top edge)
    top_strip_h = max(36, int(round(0.06 * h)))
    top_fg_frac = float(np.count_nonzero(max_diff[:top_strip_h, :] > 26)) / float(max(1, top_strip_h * w))

    # 2. Mouse foreground detection inside plate (dark fur + pink ears/nose/paws/tail)
    lab_fr = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    lab_bg = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2LAB)
    lab_diff = np.max(cv2.absdiff(lab_fr, lab_bg), axis=2)

    # Pink skin chromaticity boosts nose/ears/paws over dark plate
    pink_score = np.maximum(0, r_ch - g_ch) + np.maximum(0, r_ch - b_ch)
    fg = ((max_diff > 22) | (lab_diff > 17) | ((pink_score > 26) & (max_diff > 12))) & (plate_mask > 0) & (~hand_mask)

    fg_u8 = fg.astype(np.uint8) * 255
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))

    cnts, _ = cv2.findContours(fg_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_mouse_area = max(180.0, 0.0014 * plate_area)
    max_mouse_area = 0.22 * plate_area

    best_cnt = None
    best_area = 0.0
    for c in cnts:
        area = float(cv2.contourArea(c))
        if area < min_mouse_area:
            continue
        if area > max_mouse_area:
            # Giant blob covering >22% of plate is an arm/hand/shadow intrusion
            hand_present = True
            continue
        if area > best_area:
            best_area = area
            best_cnt = c

    if best_cnt is None:
        return {
            "hand_present": hand_present,
            "mouse_present": False,
            "bbox": None,
            "area": 0.0,
            "centroid": None,
            "touching_top": False,
            "top_y": None,
            "aspect": 1.0,
            "torso_major": 0.0,
            "torso_aspect": 1.0,
            "pink_paw_score": 0.0,
        }

    bx, by, bw, bh = cv2.boundingRect(best_cnt)
    m_mom = cv2.moments(best_cnt)
    cx = float(m_mom["m10"] / m_mom["m00"]) if m_mom["m00"] > 0 else float(bx + 0.5 * bw)
    cy = float(m_mom["m01"] / m_mom["m00"]) if m_mom["m00"] > 0 else float(by + 0.5 * bh)

    # Check if the experimenter is still lowering the mouse by the tail from the top edge
    touching_top = (top_fg_frac > 0.08) or (by <= 6)

    aspect = float(max(bw, bh)) / float(max(1, min(bw, bh)))
    if len(best_cnt) >= 5:
        _center, (ew, eh), _ang = cv2.fitEllipse(best_cnt)
        if min(ew, eh) > 1.0:
            aspect = float(max(ew, eh) / min(ew, eh))

    # Strip thin tail & paws via morphological OPEN to measure compact core torso geometry
    c_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(c_mask, [best_cnt], -1, 255, thickness=-1)
    k_sz = max(7, int(round(0.024 * min(h, w))) | 1)
    torso_mask = cv2.morphologyEx(c_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz)))
    t_cnts, _ = cv2.findContours(torso_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    torso_major = float(max(bw, bh))
    torso_aspect = aspect
    if t_cnts:
        t_best = max(t_cnts, key=cv2.contourArea)
        if cv2.contourArea(t_best) > 0.15 * best_area:
            if len(t_best) >= 5:
                _, (tew, teh), _ = cv2.fitEllipse(t_best)
                if min(tew, teh) > 1.0:
                    torso_major = float(max(tew, teh))
                    torso_aspect = float(max(tew, teh) / min(tew, teh))
            else:
                _, _, tbw, tbh = cv2.boundingRect(t_best)
                torso_major = float(max(tbw, tbh))
                torso_aspect = float(max(tbw, tbh)) / float(max(1, min(tbw, tbh)))

    # Pink chromaticity around contour periphery (indicator of splayed paws/nose/ears)
    pink_vals = pink_score[(c_mask > 0) & (pink_score > 16)]
    pink_paw_score = float(len(pink_vals)) / max(1.0, best_area)

    return {
        "hand_present": hand_present,
        "mouse_present": True,
        "bbox": (int(bx), int(by), int(bw), int(bh)),
        "area": best_area,
        "centroid": (cx, cy),
        "touching_top": touching_top,
        "top_y": int(by),
        "aspect": aspect,
        "torso_major": torso_major,
        "torso_aspect": torso_aspect,
        "pink_paw_score": pink_paw_score,
    }


def scan_video_presence(
    cap: cv2.VideoCapture,
    bg_bgr: np.ndarray,
    plate_info: dict[str, Any],
    cutoff_sec: float = DEFAULT_CUTOFF_SEC,
    stride: int = 1,
    stop_check: Optional[Callable[[], bool]] = None,
) -> dict[str, Any]:
    """
    Scans the recording to determine:
    - t0: first stable frame after hand/tail-hold clears and mouse settles on plate
    - t_end: min(t0 + cutoff_sec, hand re-entry or disappearance, EOF)
    - per-frame OpenCV bounding boxes & presence telemetry
    """
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 1.0 or not np.isfinite(fps):
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    stride = max(1, int(stride))

    records: list[dict[str, Any]] = []
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    fidx = 0
    while True:
        if stop_check and stop_check():
            break
        if stride > 1 and (fidx % stride != 0):
            if not cap.grab():
                break
            fidx += 1
            continue
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        det = _detect_hand_and_mouse(fr, bg_bgr, plate_info)
        det["frame_idx"] = fidx
        det["sec"] = fidx / fps
        records.append(det)
        fidx += 1

    if not records:
        return {
            "fps": fps,
            "total_frames": total_frames,
            "duration_s": 0.0,
            "t0_frame": 0,
            "t0_sec": 0.0,
            "t_end_frame": 0,
            "t_end_sec": 0.0,
            "cutoff_reached": False,
            "records": [],
        }

    duration_s = records[-1]["sec"] + (stride / fps)
    step_dt = stride / fps
    settled_need = max(3, int(round(0.30 / step_dt)))

    # 1. Locate t0: first sustained run where mouse is present, no hand, and not hanging from top border
    first_mouse_i = next((i for i, r in enumerate(records) if r["mouse_present"]), None)
    t0_rec_i = 0
    if first_mouse_i is not None:
        # Compute median mouse area after initial 1.5s settling for drop-in stability check
        post_areas = [
            r["area"] for r in records[first_mouse_i:]
            if r["mouse_present"] and not r["hand_present"] and not r["touching_top"]
        ]
        ref_area = float(np.median(post_areas)) if post_areas else float(records[first_mouse_i]["area"])

        consec = 0
        found = False
        for i in range(first_mouse_i, len(records)):
            r = records[i]
            # Wait if hand is visible, mouse is still touching top drop-in border, or area is abnormally small/clipped
            settled_here = (
                r["mouse_present"]
                and (not r["hand_present"])
                and (not r["touching_top"])
                and (r["area"] >= 0.45 * ref_area)
            )
            if settled_here:
                consec += 1
                if consec >= settled_need:
                    t0_rec_i = i - settled_need + 1
                    found = True
                    break
            else:
                consec = 0

        if not found:
            t0_rec_i = first_mouse_i

        # If just before t0_rec_i the mouse was suspended/touching top, nudge forward by ~0.15s
        # past the tail-release drop transient so all 4 paws are flat on the plate.
        nudge_steps = int(round(0.15 / step_dt))
        if t0_rec_i > first_mouse_i and t0_rec_i + nudge_steps < len(records):
            if any(records[j]["touching_top"] or records[j]["hand_present"] for j in range(max(0, t0_rec_i - 4), t0_rec_i)):
                t0_rec_i += nudge_steps

    t0_frame = int(records[t0_rec_i]["frame_idx"])
    t0_sec = float(records[t0_rec_i]["sec"])

    # 2. Locate t_end: hand re-entry or prolonged mouse absence after t0 + 1.0s, capped at t0 + cutoff_sec
    min_active_i = t0_rec_i + max(1, int(round(1.0 / step_dt)))
    missing_need = max(3, int(round(0.45 / step_dt)))
    hand_need = max(2, int(round(0.10 / step_dt)))

    removal_sec = None
    hand_consec = 0
    miss_consec = 0
    for i in range(min(len(records), min_active_i), len(records)):
        r = records[i]
        if r["sec"] > t0_sec + cutoff_sec + 0.5:
            break
        if r["hand_present"]:
            hand_consec += 1
            if hand_consec >= hand_need:
                removal_sec = records[i - hand_need + 1]["sec"]
                break
        else:
            hand_consec = 0

        if not r["mouse_present"]:
            miss_consec += 1
            if miss_consec >= missing_need:
                removal_sec = records[i - missing_need + 1]["sec"]
                break
        else:
            miss_consec = 0

    target_cutoff_sec = t0_sec + float(cutoff_sec)
    if removal_sec is not None and removal_sec < target_cutoff_sec:
        t_end_sec = float(removal_sec)
        cutoff_reached = False
    elif duration_s >= target_cutoff_sec - 0.15:
        t_end_sec = min(duration_s, target_cutoff_sec)
        cutoff_reached = True
    else:
        t_end_sec = duration_s
        cutoff_reached = False

    t_end_frame = int(round(t_end_sec * fps))
    return {
        "fps": fps,
        "total_frames": total_frames,
        "duration_s": duration_s,
        "t0_frame": t0_frame,
        "t0_sec": t0_sec,
        "t_end_frame": t_end_frame,
        "t_end_sec": t_end_sec,
        "cutoff_reached": cutoff_reached,
        "records": records,
    }


def _get_dlc_topview_runner(model_name: str = DEFAULT_DLC_MODEL):
    """Lazily initializes and caches the DeepLabCut 3.x SuperAnimal-TopViewMouse pose runner."""
    key = ("superanimal_topviewmouse", str(model_name))
    if key in _DLC_RUNNER_CACHE:
        return _DLC_RUNNER_CACHE[key]

    from deeplabcut.pose_estimation_pytorch.apis.utils import get_pose_inference_runner
    from deeplabcut.pose_estimation_pytorch.config import PoseConfig
    from deeplabcut.pose_estimation_pytorch.modelzoo.utils import get_super_animal_snapshot_path

    cfg = PoseConfig.build_for_superanimal_inference(
        super_animal="superanimal_topviewmouse",
        model_name=model_name,
        detector_name="fasterrcnn_resnet50_fpn_v2",
        max_individuals=1,
        device="auto",
    )
    snap_path = get_super_animal_snapshot_path(
        dataset="superanimal_topviewmouse",
        model_name=model_name,
    )
    runner = get_pose_inference_runner(
        cfg,
        snapshot_path=snap_path,
        batch_size=16,
        max_individuals=1,
    )
    bodyparts = list(cfg["metadata"]["bodyparts"])
    _DLC_RUNNER_CACHE[key] = (runner, bodyparts)
    return runner, bodyparts


def run_dlc_topview_on_frames(
    frames_bgr: list[np.ndarray],
    bboxes_xywh: list[tuple[int, int, int, int]],
    model_name: str = DEFAULT_DLC_MODEL,
    log_cb: Optional[Callable[[str], None]] = None,
) -> tuple[Optional[np.ndarray], list[str], str]:
    """
    Runs DeepLabCut SuperAnimal-TopViewMouse pose estimation on RGB frames paired with
    OpenCV-detected mouse bounding boxes (avoiding detector misses on black-on-black).

    Returns:
        keypoints: float32 array of shape (N, 27, 3) with (x, y, likelihood), or None on fallback
        bodyparts: list of bodypart names
        pose_engine: human-readable engine tag
    """
    if not frames_bgr:
        return np.zeros((0, len(HOTPAD_BODYPARTS), 3), dtype=np.float32), list(HOTPAD_BODYPARTS), "Empty"

    try:
        with _DLC_LOCK:
            runner, bodyparts = _get_dlc_topview_runner(model_name=model_name)
            fh, fw = frames_bgr[0].shape[:2]
            inputs = []
            for fr, (bx, by, bw, bh) in zip(frames_bgr, bboxes_xywh, strict=False):
                pad = max(24, int(round(0.22 * max(bw, bh))))
                x1 = max(0, bx - pad)
                y1 = max(0, by - pad)
                w_box = min(fw - x1, bw + 2 * pad)
                h_box = min(fh - y1, bh + 2 * pad)
                rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
                inputs.append((rgb, {"bboxes": np.array([[x1, y1, w_box, h_box]], dtype=np.float32)}))
            preds = runner.inference(images=inputs)
    except Exception as exc:
        if log_cb:
            log_cb(f"⚠ [Hotpad DLC] SuperAnimal-TopViewMouse fallback to OpenCV ({exc})")
        return None, list(HOTPAD_BODYPARTS), "OpenCV Fallback"

    n = len(frames_bgr)
    n_bp = len(bodyparts)
    kps = np.full((n, n_bp, 3), -1.0, dtype=np.float32)
    for i, p in enumerate(preds[:n]):
        bp_arr = p.get("bodyparts")
        if bp_arr is not None and bp_arr.ndim == 3 and bp_arr.shape[0] > 0:
            kps[i, : min(n_bp, bp_arr.shape[1]), :] = bp_arr[0, : min(n_bp, bp_arr.shape[1]), :3]

    return kps, bodyparts, f"DLC SuperAnimal TopView ({model_name})"


def _rolling_mean_1d(arr: np.ndarray, win: int = 5) -> np.ndarray:
    if len(arr) < 3 or win <= 1:
        return arr.copy()
    k = np.ones(win, dtype=np.float64) / float(win)
    pad = win // 2
    padded = np.pad(arr.astype(np.float64), (pad, win - 1 - pad), mode="edge")
    return np.convolve(padded, k, mode="valid")


def _rolling_median_1d(arr: np.ndarray, win: int = 5) -> np.ndarray:
    if len(arr) < 3 or win <= 1:
        return arr.copy()
    half = win // 2
    out = arr.copy()
    for i in range(len(arr)):
        lo = max(0, i - half)
        hi = min(len(arr), i + half + 1)
        seg = arr[lo:hi]
        valid = seg[np.isfinite(seg)]
        if valid.size > 0:
            out[i] = float(np.median(valid))
    return out


def _interp_nan_1d(arr: np.ndarray) -> np.ndarray:
    out = arr.astype(np.float64).copy()
    good = np.isfinite(out)
    if not np.any(good):
        return np.zeros_like(out)
    if np.all(good):
        return out
    xs = np.arange(len(out))
    out[~good] = np.interp(xs[~good], xs[good], out[good])
    return out


def _kp_pt(kps_row: Optional[np.ndarray], name: str, min_conf: float = 0.25) -> Optional[np.ndarray]:
    if kps_row is None:
        return None
    idx = BP_IDX.get(name)
    if idx is None or idx >= kps_row.shape[0]:
        return None
    x, y, conf = float(kps_row[idx, 0]), float(kps_row[idx, 1]), float(kps_row[idx, 2])
    if conf < min_conf or x < 0 or y < 0:
        return None
    return np.array([x, y], dtype=np.float64)


def _best_kp_pt(
    kps_row: Optional[np.ndarray],
    names: tuple[str, ...],
    min_conf: float = 0.25,
) -> Optional[np.ndarray]:
    for nm in names:
        pt = _kp_pt(kps_row, nm, min_conf=min_conf)
        if pt is not None:
            return pt
    return None


def extract_hotpad_features(
    records: list[dict[str, Any]],
    kps: Optional[np.ndarray],
    plate_info: dict[str, Any],
    fps: float,
    stride: int = 1,
) -> dict[str, np.ndarray]:
    """
    Extracts smoothed per-frame biomechanical & spatial posture features from
    DeepLabCut top-view keypoints + OpenCV contour metrics + wall distance map.
    """
    n = len(records)
    dt = max(1e-3, float(stride) / max(1.0, float(fps)))
    wall_dist_map = plate_info["wall_dist_map"]
    mh, mw = wall_dist_map.shape[:2]

    body_len = np.full(n, np.nan, dtype=np.float64)
    ear_dist = np.full(n, np.nan, dtype=np.float64)
    nose_hip_dist = np.full(n, np.nan, dtype=np.float64)
    spine_bend_deg = np.full(n, np.nan, dtype=np.float64)
    wall_dist = np.full(n, 999.0, dtype=np.float64)
    ocv_cx = np.full(n, np.nan, dtype=np.float64)
    ocv_cy = np.full(n, np.nan, dtype=np.float64)
    hx_arr = np.full(n, np.nan, dtype=np.float64)
    hy_arr = np.full(n, np.nan, dtype=np.float64)
    head_outward_cos = np.full(n, 0.0, dtype=np.float64)
    area_arr = np.array([float(r.get("area") or 0.0) for r in records], dtype=np.float64)
    aspect_arr = np.array([float(r.get("aspect") or 1.0) for r in records], dtype=np.float64)
    torso_major_arr = np.array([float(r.get("torso_major") or 0.0) for r in records], dtype=np.float64)
    torso_aspect_arr = np.array([float(r.get("torso_aspect") or r.get("aspect") or 1.0) for r in records], dtype=np.float64)
    pink_arr = np.array([float(r.get("pink_paw_score") or 0.0) for r in records], dtype=np.float64)
    secs = np.array([float(r["sec"]) for r in records], dtype=np.float64)

    for i, r in enumerate(records):
        kr = kps[i] if (kps is not None and i < len(kps)) else None
        head_pt = _best_kp_pt(kr, ("nose", "head_midpoint"), min_conf=0.35)
        neck_pt = _best_kp_pt(kr, ("neck", "head_midpoint"), min_conf=0.25)
        mid_pt = _best_kp_pt(kr, ("mouse_center", "mid_back", "mid_backend"), min_conf=0.25)
        tail_pt = _best_kp_pt(kr, ("tail_base", "mid_backend3"), min_conf=0.35)
        le = _kp_pt(kr, "left_ear", min_conf=0.30)
        re = _kp_pt(kr, "right_ear", min_conf=0.30)
        lh = _kp_pt(kr, "left_hip", min_conf=0.25)
        rh = _kp_pt(kr, "right_hip", min_conf=0.25)
        mb2 = _kp_pt(kr, "mid_backend2", min_conf=0.25)

        # OpenCV contour centroid for stable, jitter-free translation speed/acceleration
        cent = r.get("centroid")
        if cent is not None:
            ocv_cx[i], ocv_cy[i] = float(cent[0]), float(cent[1])
        elif mid_pt is not None:
            ocv_cx[i], ocv_cy[i] = mid_pt[0], mid_pt[1]

        if head_pt is not None:
            hx_arr[i], hy_arr[i] = head_pt[0], head_pt[1]
        elif cent is not None:
            hx_arr[i], hy_arr[i] = float(cent[0]), float(cent[1])

        ear_mid = 0.5 * (le + re) if (le is not None and re is not None) else None
        if head_pt is not None and tail_pt is not None:
            body_len[i] = float(np.linalg.norm(head_pt - tail_pt))
        elif ear_mid is not None and mb2 is not None:
            body_len[i] = float(np.linalg.norm(ear_mid - mb2)) * 1.25
        elif torso_major_arr[i] > 20.0:
            body_len[i] = torso_major_arr[i]
        elif r.get("bbox") is not None:
            _, _, bw, bh = r["bbox"]
            body_len[i] = float(max(bw, bh)) * 0.85

        if le is not None and re is not None:
            ear_dist[i] = float(np.linalg.norm(le - re))

        # Distance from nose/head to closest hip or mid-backend (small when curled/paw-licking)
        ref_pts = [pt for pt in (lh, rh, mb2, tail_pt) if pt is not None]
        if head_pt is not None and ref_pts:
            nose_hip_dist[i] = float(min(np.linalg.norm(head_pt - p) for p in ref_pts))

        # Spine bend angle: angle between (tail_base -> mid_back) and (mid_back -> head)
        if head_pt is not None and mid_pt is not None and tail_pt is not None:
            v1 = mid_pt - tail_pt
            v2 = head_pt - mid_pt
            n1 = float(np.linalg.norm(v1))
            n2 = float(np.linalg.norm(v2))
            if n1 > 4.0 and n2 > 4.0:
                cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
                spine_bend_deg[i] = float(np.degrees(np.arccos(cos_a)))

        # Minimum distance of head/ears/bbox to plate border (walls or top tubes)
        probe_pts = [pt for pt in (head_pt, neck_pt, le, re) if pt is not None]
        if not probe_pts and r.get("bbox") is not None:
            bx, by, bw, bh = r["bbox"]
            probe_pts = [
                np.array([bx, by]),
                np.array([bx + bw, by]),
                np.array([bx, by + bh]),
                np.array([bx + bw, by + bh]),
            ]
        if probe_pts:
            dists = []
            for pt in probe_pts:
                px_i = int(np.clip(round(pt[0]), 0, mw - 1))
                py_i = int(np.clip(round(pt[1]), 0, mh - 1))
                dists.append(float(wall_dist_map[py_i, px_i]))
            wall_dist[i] = min(dists)

        # Is head pointing toward nearest wall (+1) or curled back toward body (-1)?
        if head_pt is not None and mid_pt is not None:
            hx_i = int(np.clip(round(head_pt[0]), 1, mw - 2))
            hy_i = int(np.clip(round(head_pt[1]), 1, mh - 2))
            gx = float(wall_dist_map[hy_i, hx_i + 1] - wall_dist_map[hy_i, hx_i - 1])
            gy = float(wall_dist_map[hy_i + 1, hx_i] - wall_dist_map[hy_i - 1, hx_i])
            # Gradient of wall_dist_map points INWARD; outward wall dir is (-gx, -gy)
            out_v = np.array([-gx, -gy], dtype=np.float64)
            head_v = head_pt - mid_pt
            no, nh = float(np.linalg.norm(out_v)), float(np.linalg.norm(head_v))
            if no > 1e-4 and nh > 4.0:
                head_outward_cos[i] = float(np.dot(out_v, head_v) / (no * nh))

    body_len_s = _rolling_median_1d(_interp_nan_1d(body_len), win=5)
    ear_dist_s = _rolling_median_1d(_interp_nan_1d(ear_dist), win=5)
    nose_hip_s = _rolling_median_1d(_interp_nan_1d(nose_hip_dist), win=5)
    spine_bend_s = _rolling_median_1d(_interp_nan_1d(spine_bend_deg), win=5)
    wall_dist_s = _rolling_median_1d(wall_dist, win=3)
    torso_major_valid = np.where(torso_major_arr > 10.0, torso_major_arr, np.nan)
    torso_major_s = _rolling_median_1d(_interp_nan_1d(torso_major_valid), win=5)

    # Self-calibrated baseline from elongated, non-wall-rearing frames
    valid_bl = body_len_s[body_len_s > 20.0]
    if valid_bl.size > 0:
        elong_mask = (body_len_s >= np.percentile(valid_bl, 55)) & (torso_aspect_arr >= 1.35)
        baseline_bl = float(np.percentile(body_len_s[elong_mask], 75)) if np.any(elong_mask) else float(np.percentile(valid_bl, 75))
    else:
        baseline_bl = 160.0
    baseline_bl = max(40.0, baseline_bl)

    valid_tm = torso_major_s[torso_major_s > 20.0]
    if valid_tm.size > 0:
        tm_elong = (torso_major_s >= np.percentile(valid_tm, 55)) & (torso_aspect_arr >= 1.35)
        baseline_tm = float(np.percentile(torso_major_s[tm_elong], 75)) if np.any(tm_elong) else float(np.percentile(valid_tm, 75))
    else:
        baseline_tm = baseline_bl
    baseline_tm = max(35.0, baseline_tm)

    valid_ed = ear_dist_s[ear_dist_s > 6.0]
    baseline_ed = float(np.median(valid_ed)) if valid_ed.size > 0 else 42.0
    baseline_ed = max(8.0, baseline_ed)

    valid_area = area_arr[area_arr > 100.0]
    baseline_area = float(np.percentile(valid_area, 65)) if valid_area.size > 0 else 20000.0
    baseline_area = max(500.0, baseline_area)

    cx_s = _rolling_mean_1d(_rolling_median_1d(_interp_nan_1d(ocv_cx), win=5), win=3)
    cy_s = _rolling_mean_1d(_rolling_median_1d(_interp_nan_1d(ocv_cy), win=5), win=3)
    hx_s = _rolling_median_1d(_interp_nan_1d(hx_arr), win=3)
    hy_s = _rolling_median_1d(_interp_nan_1d(hy_arr), win=3)

    # Central difference over +/-2 frames for clean velocity & acceleration
    if n >= 5:
        vx = np.gradient(cx_s, dt)
        vy = np.gradient(cy_s, dt)
        vx[2:-2] = (cx_s[4:] - cx_s[:-4]) / (4.0 * dt)
        vy[2:-2] = (cy_s[4:] - cy_s[:-4]) / (4.0 * dt)
    elif n >= 2:
        vx = np.gradient(cx_s, dt)
        vy = np.gradient(cy_s, dt)
    else:
        vx = np.zeros(n)
        vy = np.zeros(n)
    center_speed_bl = np.hypot(vx, vy) / baseline_bl

    h_rel_x = hx_s - cx_s
    h_rel_y = hy_s - cy_s
    hvx = np.gradient(h_rel_x, dt) if n >= 2 else np.zeros(n)
    hvy = np.gradient(h_rel_y, dt) if n >= 2 else np.zeros(n)
    head_rel_speed_bl = np.hypot(hvx, hvy) / baseline_bl

    body_accel_bl = np.abs(np.gradient(center_speed_bl, dt)) if n >= 3 else np.zeros(n)

    # 0.20s net displacement in body-length units
    lag_02 = max(1, int(round(0.20 / dt)))
    disp_02s_bl = np.zeros(n, dtype=np.float64)
    if n > lag_02:
        d_xy = np.hypot(cx_s[lag_02:] - cx_s[:-lag_02], cy_s[lag_02:] - cy_s[:-lag_02]) / baseline_bl
        disp_02s_bl[lag_02:] = d_xy

    return {
        "secs": secs,
        "baseline_bl": np.array([baseline_bl], dtype=np.float64),
        "body_len_ratio": body_len_s / baseline_bl,
        "torso_major_ratio": torso_major_s / baseline_tm,
        "torso_aspect": torso_aspect_arr,
        "ear_dist_ratio": ear_dist_s / baseline_ed,
        "nose_hip_ratio": nose_hip_s / baseline_bl,
        "spine_bend_deg": spine_bend_s,
        "wall_dist_px": wall_dist_s,
        "wall_dist_bl": wall_dist_s / baseline_bl,
        "area_ratio": area_arr / baseline_area,
        "aspect": aspect_arr,
        "pink_score": pink_arr,
        "center_speed_bl": center_speed_bl,
        "head_rel_speed_bl": head_rel_speed_bl,
        "body_accel_bl": body_accel_bl,
        "disp_02s_bl": disp_02s_bl,
        "head_outward_cos": head_outward_cos,
        "cx": cx_s,
        "cy": cy_s,
        "hx": hx_s,
        "hy": hy_s,
    }


def _merge_intervals(
    mask: np.ndarray,
    scores: np.ndarray,
    secs: np.ndarray,
    min_dur_s: float,
    merge_gap_s: float,
) -> list[tuple[int, int, int, float]]:
    """
    Merges boolean frame intervals separated by <= merge_gap_s and filters those shorter
    than min_dur_s. Returns list of (start_i, end_i, peak_i, confidence).
    """
    n = len(mask)
    if n == 0 or not np.any(mask):
        return []

    raw_runs: list[list[int]] = []
    in_run = False
    s_i = 0
    for i in range(n):
        if mask[i] and not in_run:
            s_i = i
            in_run = True
        elif not mask[i] and in_run:
            raw_runs.append([s_i, i - 1])
            in_run = False
    if in_run:
        raw_runs.append([s_i, n - 1])

    merged: list[list[int]] = []
    for r in raw_runs:
        if merged and (secs[r[0]] - secs[merged[-1][1]]) <= merge_gap_s:
            merged[-1][1] = r[1]
        else:
            merged.append(r)

    out = []
    for a, b in merged:
        dur = float(secs[b] - secs[a]) + (float(secs[1] - secs[0]) if n > 1 else 0.033)
        if dur < min_dur_s:
            continue
        seg_scores = scores[a : b + 1]
        p_rel = int(np.argmax(seg_scores))
        peak_i = a + p_rel
        conf = float(np.clip(np.percentile(seg_scores, 80), 0.1, 1.0))
        out.append((a, b, peak_i, conf))
    return out


def detect_hotpad_events(
    features: dict[str, np.ndarray],
    records: list[dict[str, Any]],
    t0_sec: float,
    t_end_sec: float,
    kps: Optional[np.ndarray] = None,
    frames_bgr: Optional[list[np.ndarray]] = None,
    sensitivity: float = 1.0,
    merge_gap_s: float = 0.65,
) -> list[dict[str, Any]]:
    """
    Detects all behavioral anomalies inside [t0_sec, t_end_sec]:
      - REARING (against wall/tube or upright free-standing)
      - PAW_LICKING (stationary curled/hunched licking posture)
      - JUMP_FLINCH (sudden kinematic spike / flinch)
    Returns chronological list of event dicts with relative and video timestamps.
    """
    secs = features["secs"]
    n = len(secs)
    if n == 0:
        return []

    active = (secs >= t0_sec - 1e-6) & (secs <= t_end_sec + 1e-6)
    sens = float(np.clip(sensitivity, 0.5, 1.6))

    bl_r = features["body_len_ratio"]
    tm_r = features.get("torso_major_ratio", bl_r)
    t_asp = features.get("torso_aspect", features["aspect"])
    ed_r = features["ear_dist_ratio"]
    nh_r = features["nose_hip_ratio"]
    bend = features["spine_bend_deg"]
    w_bl = features["wall_dist_bl"]
    spd = features["center_speed_bl"]
    h_spd = features["head_rel_speed_bl"]
    acc = features["body_accel_bl"]
    disp_02 = features.get("disp_02s_bl", np.zeros_like(spd))
    out_cos = features["head_outward_cos"]

    # Require geometric posture shortening/compacting before flagging rearing or paw licking
    compact_geom = (
        (bl_r <= (0.74 + 0.04 * (sens - 1.0)))
        | (tm_r <= (0.82 + 0.04 * (sens - 1.0)))
        | (t_asp <= 1.42)
    )

    # 1. REARING: compact posture near wall/tube (head facing wall) OR upright free-standing
    near_wall = w_bl <= (0.25 + 0.04 * (sens - 1.0))
    rear_wall_climb = near_wall & compact_geom & (spd <= 1.30) & (out_cos >= -0.10)
    rear_head_up = near_wall & (ed_r >= 1.12) & (bl_r <= 0.78) & (spd <= 1.10)
    rear_free = (bl_r <= 0.65) & (tm_r <= 0.78) & (ed_r >= 1.12) & (spd <= 0.80)
    rear_raw = active & (rear_wall_climb | rear_head_up | rear_free)

    rear_score_raw = np.clip(
        0.40 * np.clip((0.86 - bl_r) / 0.30, 0.0, 1.0)
        + 0.25 * np.clip((0.92 - tm_r) / 0.28, 0.0, 1.0)
        + 0.20 * np.clip((0.32 - w_bl) / 0.32, 0.0, 1.0)
        + 0.15 * np.clip((ed_r - 0.96) / 0.24, 0.0, 1.0),
        0.0,
        1.0,
    )

    # 2. PAW_LICKING: stationary + strongly curled/hunched posture (head tucked toward hip/paws)
    stationary = spd <= (0.75 + 0.15 * (sens - 1.0))
    curled_pose = (
        ((nh_r <= (0.48 + 0.04 * (sens - 1.0))) & (bl_r <= 0.78))
        | ((bend >= 58.0) & (bl_r <= 0.80))
        | ((bl_r <= 0.68) & (tm_r <= 0.82) & (w_bl > 0.22))
    )
    not_wall_rear = (~rear_wall_climb) | (out_cos < -0.15) | (bend >= 68.0)
    lick_raw = active & stationary & compact_geom & curled_pose & not_wall_rear

    lick_score_raw = np.clip(
        0.38 * np.clip((0.62 - nh_r) / 0.30, 0.0, 1.0)
        + 0.28 * np.clip((bend - 25.0) / 70.0, 0.0, 1.0)
        + 0.22 * np.clip((0.82 - bl_r) / 0.28, 0.0, 1.0)
        + 0.12 * np.clip(h_spd / 1.5, 0.0, 1.0),
        0.0,
        1.0,
    )

    dt_est = float(secs[1] - secs[0]) if n > 1 else 0.033
    sm_win = max(3, int(round(0.35 / max(1e-3, dt_est))) | 1)
    rear_score = _rolling_mean_1d(np.where(rear_raw, rear_score_raw, 0.0), win=sm_win)
    lick_score = _rolling_mean_1d(np.where(lick_raw, lick_score_raw, 0.0), win=sm_win)

    score_thresh = max(0.34, 0.48 - 0.08 * (sens - 1.0))
    rear_mask = active & (rear_raw | (rear_score >= score_thresh)) & (rear_score >= score_thresh * 0.85)
    lick_mask = active & (lick_raw | (lick_score >= score_thresh)) & (lick_score >= score_thresh * 0.85)

    # 3. JUMP_FLINCH: abrupt physical displacement & acceleration spike from smoothed OpenCV centroid
    post_settle = secs >= (t0_sec + 0.50)
    jump_mask = active & post_settle & (
        ((spd >= (4.5 / sens)) & (disp_02 >= (0.45 / sens)))
        | ((spd >= (2.8 / sens)) & (acc >= (35.0 / sens)) & (disp_02 >= (0.35 / sens)))
    )
    jump_score = np.clip(0.45 * (spd / 5.5) + 0.35 * (acc / 45.0) + 0.20 * (disp_02 / 0.70), 0.0, 1.0)

    # Disambiguate overlapping rearing vs paw-licking frames by stronger score
    both_rl = rear_mask & lick_mask
    if np.any(both_rl):
        prefer_rear = both_rl & (rear_score >= lick_score)
        lick_mask[prefer_rear] = False
        rear_mask[both_rl & (~prefer_rear)] = False

    candidates = []
    for code, mask, sc_arr, min_dur in [
        (EVENT_REARING, rear_mask, rear_score, 0.35),
        (EVENT_PAW_LICKING, lick_mask, lick_score, 0.45),
        (EVENT_JUMP_FLINCH, jump_mask, jump_score, 0.10),
    ]:
        for s_i, e_i, p_i, conf in _merge_intervals(mask, sc_arr, secs, min_dur_s=min_dur, merge_gap_s=merge_gap_s):
            st_v = float(secs[s_i])
            en_v = float(secs[e_i])
            pk_v = float(secs[p_i])
            frame_buf = encode_frame_jpg(frames_bgr[p_i]) if (frames_bgr is not None and p_i < len(frames_bgr)) else b""
            pk_kp = kps[p_i].tolist() if (kps is not None and p_i < len(kps)) else None
            candidates.append({
                "type_code": code,
                "type_label_hu": EVENT_LABELS_HU[code],
                "type_label_en": EVENT_LABELS_EN[code],
                "start_rec_idx": int(s_i),
                "end_rec_idx": int(e_i),
                "peak_rec_idx": int(p_i),
                "start_frame": int(records[s_i]["frame_idx"]),
                "end_frame": int(records[e_i]["frame_idx"]),
                "peak_frame": int(records[p_i]["frame_idx"]),
                "start_video_s": st_v,
                "end_video_s": en_v,
                "peak_video_s": pk_v,
                "start_rel_s": max(0.0, st_v - t0_sec),
                "end_rel_s": max(0.0, en_v - t0_sec),
                "peak_rel_s": max(0.0, pk_v - t0_sec),
                "duration_s": max(0.0, en_v - st_v),
                "confidence": round(conf, 3),
                "valid": True,
                "x": float(features["cx"][p_i]),
                "y": float(features["cy"][p_i]),
                "frame_buf": frame_buf,
                "keypoints": pk_kp,
                "metrics": {
                    "body_len_ratio": round(float(bl_r[p_i]), 3),
                    "nose_hip_ratio": round(float(nh_r[p_i]), 3),
                    "spine_bend_deg": round(float(bend[p_i]), 1),
                    "wall_dist_px": round(float(features["wall_dist_px"][p_i]), 1),
                    "speed_bl_s": round(float(spd[p_i]), 2),
                },
            })

    candidates.sort(key=lambda ev: (ev["start_video_s"], ev["end_video_s"]))
    for idx, ev in enumerate(candidates, start=1):
        ev["event_id"] = idx
    return candidates


def draw_topview_skeleton(
    frame: np.ndarray,
    kps_row: Optional[Any],
    min_conf: float = 0.25,
) -> None:
    """Draws the 27-keypoint SuperAnimal-TopViewMouse skeleton onto frame in-place."""
    if kps_row is None:
        return
    arr = np.asarray(kps_row, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 3:
        return

    pts: dict[str, tuple[int, int]] = {}
    for name, idx in BP_IDX.items():
        if idx < arr.shape[0]:
            x, y, conf = float(arr[idx, 0]), float(arr[idx, 1]), float(arr[idx, 2])
            if conf >= min_conf and x >= 0 and y >= 0:
                pts[name] = (int(round(x)), int(round(y)))

    for a, b in SKELETON_EDGES:
        if a in pts and b in pts:
            cv2.line(frame, pts[a], pts[b], (0, 235, 255), 2, cv2.LINE_AA)

    for name, pt in pts.items():
        if name == "nose":
            col = (0, 0, 255)
            rad = 5
        elif "ear" in name or "eye" in name:
            col = (255, 220, 0)
            rad = 3
        elif "tail" in name:
            col = (255, 120, 120)
            rad = 3
        else:
            col = (0, 255, 140)
            rad = 4
        cv2.circle(frame, pt, rad, col, -1)


def recompute_hotpad_timings(res: dict[str, Any], new_t0_sec: Optional[float] = None) -> dict[str, Any]:
    """
    Recomputes relative timestamps and summary latencies after a manual t0 adjustment
    or event validity/type edits in the Review window.
    """
    if new_t0_sec is not None:
        t0 = float(np.clip(new_t0_sec, 0.0, max(0.0, res.get("duration_s", new_t0_sec) - 0.1)))
        res["t0_sec"] = t0
        cutoff = float(res.get("cutoff_sec", DEFAULT_CUTOFF_SEC))
        raw_removal = res.get("removal_sec")
        dur = float(res.get("duration_s", t0 + cutoff))
        if raw_removal is not None and raw_removal > t0 + 0.5 and raw_removal < t0 + cutoff:
            res["t_end_sec"] = float(raw_removal)
            res["cutoff_reached"] = False
        elif dur >= t0 + cutoff - 0.15:
            res["t_end_sec"] = min(dur, t0 + cutoff)
            res["cutoff_reached"] = True
        else:
            res["t_end_sec"] = dur
            res["cutoff_reached"] = False

    t0 = float(res["t0_sec"])
    t_end = float(res["t_end_sec"])
    res["measured_duration_s"] = max(0.0, t_end - t0)

    for ev in res.get("events", []):
        st_v = float(ev["start_video_s"])
        en_v = float(ev["end_video_s"])
        pk_v = float(ev["peak_video_s"])
        ev["start_rel_s"] = max(0.0, st_v - t0)
        ev["end_rel_s"] = max(0.0, en_v - t0)
        ev["peak_rel_s"] = max(0.0, pk_v - t0)
        ev["duration_s"] = max(0.0, en_v - st_v)
        code = ev["type_code"]
        ev["type_label_hu"] = EVENT_LABELS_HU.get(code, code)
        ev["type_label_en"] = EVENT_LABELS_EN.get(code, code)

    valid_events = [
        ev for ev in res.get("events", [])
        if ev.get("valid", True) and (ev["start_video_s"] >= t0 - 0.05) and (ev["start_video_s"] <= t_end + 0.05)
    ]
    valid_events.sort(key=lambda e: e["start_rel_s"])

    first_any = valid_events[0] if valid_events else None
    first_rear = next((e for e in valid_events if e["type_code"] == EVENT_REARING), None)
    first_lick = next((e for e in valid_events if e["type_code"] == EVENT_PAW_LICKING), None)
    first_jump = next((e for e in valid_events if e["type_code"] == EVENT_JUMP_FLINCH), None)

    res["summary"] = {
        "first_anomaly_rel_s": first_any["start_rel_s"] if first_any else None,
        "first_anomaly_video_s": first_any["start_video_s"] if first_any else None,
        "first_anomaly_type": first_any["type_label_hu"] if first_any else "Nincs (Cutoff)" if res["cutoff_reached"] else "Nincs",
        "first_rearing_rel_s": first_rear["start_rel_s"] if first_rear else None,
        "first_paw_licking_rel_s": first_lick["start_rel_s"] if first_lick else None,
        "first_jump_flinch_rel_s": first_jump["start_rel_s"] if first_jump else None,
        "total_events": len(valid_events),
        "rearing_count": sum(1 for e in valid_events if e["type_code"] == EVENT_REARING),
        "paw_licking_count": sum(1 for e in valid_events if e["type_code"] == EVENT_PAW_LICKING),
        "jump_flinch_count": sum(1 for e in valid_events if e["type_code"] == EVENT_JUMP_FLINCH),
    }
    return res


def analyze_hotpad_video(
    video_path: str,
    animal_id: str,
    output_dir: str,
    cutoff_sec: float = DEFAULT_CUTOFF_SEC,
    use_dlc: bool = True,
    dlc_model: str = DEFAULT_DLC_MODEL,
    sensitivity: float = 1.0,
    stride: int = 1,
    uid: Optional[str] = None,
    log_cb: Optional[Callable[[str], None]] = None,
    status_cb: Optional[Callable[[str], None]] = None,
    stop_check: Optional[Callable[[], bool]] = None,
) -> Optional[dict[str, Any]]:
    """
    Full hotpad analysis pipeline for a single video:
      1. Compute empty-plate background & plate ROI + wall distance map
      2. Scan video for hand/glove & mouse presence -> t0 & t_end
      3. Run DLC SuperAnimal-TopViewMouse pose on [t0-1s, t_end+0.5s] frames
      4. Extract biomechanical posture features & detect all behavioral events
    """
    if status_cb:
        status_cb("Hotpad: Háttér...")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        if log_cb:
            log_cb(f"❌ [Hotpad] Nem nyitható meg: {video_path}")
        return None

    try:
        bg_bgr = compute_clean_hotpad_bg(cap)
        if bg_bgr is None:
            return None
        plate_info = detect_hotpad_plate_roi(bg_bgr)

        if status_cb:
            status_cb("Hotpad: Kéz/Egér szkennelés...")
        presence = scan_video_presence(
            cap, bg_bgr, plate_info,
            cutoff_sec=cutoff_sec,
            stride=stride,
            stop_check=stop_check,
        )
        if stop_check and stop_check():
            return None

        fps = presence["fps"]
        t0_sec = presence["t0_sec"]
        t_end_sec = presence["t_end_sec"]
        records = presence["records"]

        # Select window [t0 - 1.0s, t_end + 0.5s] for DLC inference & event snapshots
        win_start = max(0.0, t0_sec - 1.0)
        win_end = min(presence["duration_s"], t_end_sec + 0.5)
        win_indices = [i for i, r in enumerate(records) if win_start <= r["sec"] <= win_end]
        if not win_indices:
            win_indices = list(range(len(records)))

        win_records = [records[i] for i in win_indices]
        win_frames: list[np.ndarray] = []
        win_bboxes: list[tuple[int, int, int, int]] = []
        px, py, pw, ph = plate_info["bbox"]
        default_box = (px + pw // 4, py + ph // 4, max(40, pw // 2), max(40, ph // 2))

        wanted_fidxs = {r["frame_idx"] for r in win_records}
        frame_map: dict[int, np.ndarray] = {}
        if wanted_fidxs:
            lo_f = min(wanted_fidxs)
            hi_f = max(wanted_fidxs)
            cap.set(cv2.CAP_PROP_POS_FRAMES, lo_f)
            cur_f = lo_f
            while cur_f <= hi_f:
                ok, fr = cap.read()
                if not ok or fr is None:
                    break
                if cur_f in wanted_fidxs:
                    frame_map[cur_f] = fr
                cur_f += 1

        last_box = default_box
        valid_win_records = []
        for r in win_records:
            fr = frame_map.get(r["frame_idx"])
            if fr is None:
                continue
            valid_win_records.append(r)
            win_frames.append(fr)
            box = r["bbox"] if r.get("bbox") is not None else last_box
            last_box = box
            win_bboxes.append(box)
    finally:
        cap.release()

    if not valid_win_records:
        return None

    pose_engine = "OpenCV Fallback"
    kps = None
    bodyparts = list(HOTPAD_BODYPARTS)
    if use_dlc:
        if status_cb:
            status_cb(f"Hotpad: DLC ({dlc_model})...")
        kps, bodyparts, pose_engine = run_dlc_topview_on_frames(
            win_frames, win_bboxes, model_name=dlc_model, log_cb=log_cb
        )

    if status_cb:
        status_cb("Hotpad: Esemény detektálás...")

    features = extract_hotpad_features(
        valid_win_records, kps, plate_info, fps=fps, stride=stride
    )
    events = detect_hotpad_events(
        features,
        valid_win_records,
        t0_sec=t0_sec,
        t_end_sec=t_end_sec,
        kps=kps,
        frames_bgr=win_frames,
        sensitivity=sensitivity,
    )

    # Capture t0 start snapshot
    t0_win_i = min(range(len(valid_win_records)), key=lambda i: abs(valid_win_records[i]["sec"] - t0_sec))
    t0_frame_buf = encode_frame_jpg(win_frames[t0_win_i])
    t0_kps = kps[t0_win_i].tolist() if (kps is not None and t0_win_i < len(kps)) else None

    safe_id = "".join(c for c in str(animal_id) if c.isalnum() or c in ("-", "_")) or "1"
    removal_sec = None if presence["cutoff_reached"] else t_end_sec

    res: dict[str, Any] = {
        "mode": "hotpad",
        "uid": uid or "",
        "video_path": video_path,
        "video_name": os.path.basename(video_path),
        "animal_id": str(animal_id),
        "safe_id": safe_id,
        "output_dir": output_dir,
        "fps": fps,
        "stride": stride,
        "duration_s": presence["duration_s"],
        "cutoff_sec": float(cutoff_sec),
        "t0_sec": t0_sec,
        "t_end_sec": t_end_sec,
        "removal_sec": removal_sec,
        "cutoff_reached": bool(presence["cutoff_reached"]),
        "pose_engine": pose_engine,
        "bodyparts": bodyparts,
        "plate_bbox": plate_info["bbox"],
        "t0_frame_buf": t0_frame_buf,
        "t0_keypoints": t0_kps,
        "events": events,
        "timeline": {
            "secs": features["secs"].tolist(),
            "rel_secs": (features["secs"] - t0_sec).tolist(),
            "body_len_ratio": features["body_len_ratio"].tolist(),
            "nose_hip_ratio": features["nose_hip_ratio"].tolist(),
            "spine_bend_deg": features["spine_bend_deg"].tolist(),
            "wall_dist_px": features["wall_dist_px"].tolist(),
            "speed_bl_s": features["center_speed_bl"].tolist(),
            "frame_idxs": [int(r["frame_idx"]) for r in valid_win_records],
            "kps": kps.tolist() if kps is not None else None,
        },
    }
    recompute_hotpad_timings(res)
    if log_cb:
        sm = res["summary"]
        fa = f"{sm['first_anomaly_rel_s']:.2f}s ({sm['first_anomaly_type']})" if sm["first_anomaly_rel_s"] is not None else "Nincs (Cutoff)"
        log_cb(
            f"🔥 [Hotpad] #{animal_id} ({res['video_name']}): t0={t0_sec:.2f}s, "
            f"t_end={t_end_sec:.2f}s, mért={res['measured_duration_s']:.2f}s | "
            f"Első anomália: {fa} | Összes esemény: {sm['total_events']}"
        )
    return res


def _render_timeline_plot(res: dict[str, Any], width: int = 960, height: int = 240) -> np.ndarray:
    """Renders a clean OpenCV diagnostic timeline chart of body_len_ratio, wall_dist, and event spans."""
    img = np.full((height, width, 3), 24, dtype=np.uint8)
    tl = res.get("timeline") or {}
    secs = np.asarray(tl.get("secs") or [], dtype=np.float64)
    if secs.size < 2:
        return img

    t0 = float(res["t0_sec"])
    t_end = float(res["t_end_sec"])
    rel = secs - t0
    dur = max(1.0, float(res.get("cutoff_sec", DEFAULT_CUTOFF_SEC)), t_end - t0)

    pad_l, pad_r, pad_t, pad_b = 58, 24, 34, 34
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    def x_of(t_rel: float) -> int:
        frac = np.clip(t_rel / dur, 0.0, 1.0)
        return int(round(pad_l + frac * pw))

    def y_of(val: float, vmax: float = 1.4) -> int:
        frac = np.clip(val / vmax, 0.0, 1.0)
        return int(round(pad_t + ph * (1.0 - frac)))

    # Shaded event spans
    for ev in res.get("events", []):
        if not ev.get("valid", True):
            continue
        x1 = x_of(ev["start_rel_s"])
        x2 = max(x1 + 3, x_of(ev["end_rel_s"]))
        col = EVENT_COLORS_BGR.get(ev["type_code"], (0, 200, 255))
        overlay = img.copy()
        cv2.rectangle(overlay, (x1, pad_t), (x2, pad_t + ph), col, -1)
        img = cv2.addWeighted(overlay, 0.28, img, 0.72, 0.0)
        cv2.line(img, (x1, pad_t), (x1, pad_t + ph), col, 2)

    # Grid & axes
    cv2.rectangle(img, (pad_l, pad_t), (pad_l + pw, pad_t + ph), (80, 95, 115), 1)
    for t_tick in range(0, int(math.ceil(dur)) + 1, 5):
        xt = x_of(float(t_tick))
        cv2.line(img, (xt, pad_t), (xt, pad_t + ph), (45, 55, 70), 1)
        cv2.putText(img, f"{t_tick}s", (xt - 10, height - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 200, 215), 1)

    # Active mask
    active = (rel >= -0.05) & (rel <= (t_end - t0) + 0.05)
    bl = np.asarray(tl.get("body_len_ratio") or [], dtype=np.float64)
    nh = np.asarray(tl.get("nose_hip_ratio") or [], dtype=np.float64)
    for arr, col in [(bl, (0, 255, 160)), (nh, (255, 180, 50))]:
        if arr.size == rel.size:
            pts = [
                [x_of(float(rel[i])), y_of(float(arr[i]))]
                for i in range(rel.size) if active[i]
            ]
            if len(pts) >= 2:
                cv2.polylines(img, [np.array(pts, dtype=np.int32)], False, col, 2, cv2.LINE_AA)

    cv2.putText(
        img,
        "Zold: Testhossz arany | Kek: Orr-Csipo arany | Savok: Anomaliak",
        (pad_l, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 240, 245), 1,
    )
    return img


def _render_hotpad_contact_sheet(res: dict[str, Any], out_path: str) -> None:
    tiles = []
    # Tile 0: t0 start
    t0_img = decode_frame_jpg(res.get("t0_frame_buf"))
    if t0_img is not None:
        vis = t0_img.copy()
        draw_topview_skeleton(vis, res.get("t0_keypoints"))
        bx, by, bw, bh = res.get("plate_bbox", (0, 0, vis.shape[1], vis.shape[0]))
        cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (16, 185, 129), 2)
        tile = cv2.resize(vis, (270, 480))
        cv2.rectangle(tile, (0, 0), (270, 34), (15, 23, 42), -1)
        cv2.putText(tile, f"t0 START ({res['t0_sec']:.2f}s -> 0.00s)", (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (16, 255, 160), 1)
        tiles.append(tile)

    for ev in res.get("events", []):
        if not ev.get("valid", True):
            continue
        snap = decode_frame_jpg(ev.get("frame_buf"))
        if snap is None:
            continue
        vis = snap.copy()
        draw_topview_skeleton(vis, ev.get("keypoints"))
        col = EVENT_COLORS_BGR.get(ev["type_code"], (0, 200, 255))
        tile = cv2.resize(vis, (270, 480))
        cv2.rectangle(tile, (0, 0), (270, 48), (15, 23, 42), -1)
        cv2.putText(
            tile,
            f"#{ev['event_id']} {ev['type_code']} ({ev['start_rel_s']:.2f}s)",
            (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1,
        )
        cv2.putText(
            tile,
            f"dur={ev['duration_s']:.2f}s conf={ev['confidence']:.2f}",
            (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 230, 240), 1,
        )
        tiles.append(tile)

    if not tiles:
        return

    cols = min(5, len(tiles))
    rows = math.ceil(len(tiles) / cols)
    grid_w = max(960, cols * 270)
    grid_h = rows * 480
    timeline_img = _render_timeline_plot(res, width=grid_w, height=220)

    canvas = np.full((grid_h + timeline_img.shape[0] + 64, grid_w, 3), 18, dtype=np.uint8)
    sm = res.get("summary", {})
    fa_str = f"{sm['first_anomaly_rel_s']:.2f}s ({sm['first_anomaly_type']})" if sm.get("first_anomaly_rel_s") is not None else "Nincs (Cutoff)"
    cv2.putText(
        canvas,
        f"ID #{res['animal_id']} ({res['video_name']}) | t0={res['t0_sec']:.2f}s | Meres={res['measured_duration_s']:.2f}s | Elso: {fa_str}",
        (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2,
    )
    cv2.putText(
        canvas,
        f"Motor: {res.get('pose_engine', '')} | Agaskodas={sm.get('rearing_count', 0)} | Labnyalogatas={sm.get('paw_licking_count', 0)} | Ugras/Rangas={sm.get('jump_flinch_count', 0)}",
        (16, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 210, 240), 1,
    )

    for idx, tile in enumerate(tiles):
        r_i, c_i = divmod(idx, cols)
        y0 = 64 + r_i * 480
        x0 = c_i * 270
        canvas[y0 : y0 + 480, x0 : x0 + 270] = tile

    canvas[64 + grid_h :, :] = timeline_img
    save_image_unicode(out_path, canvas)


def _render_hotpad_audit_video(res: dict[str, Any], out_mp4: str) -> None:
    """Renders an annotated audit video with live timer, DLC skeleton, and active anomaly banners."""
    cap = cv2.VideoCapture(res["video_path"])
    if not cap.isOpened():
        return
    try:
        fps = float(res["fps"])
        t0 = float(res["t0_sec"])
        t_end = float(res["t_end_sec"])
        cutoff = float(res["cutoff_sec"])
        bx, by, bw, bh = res.get("plate_bbox", (0, 0, 1080, 1920))

        tl = res.get("timeline") or {}
        tl_frames = tl.get("frame_idxs") or []
        tl_kps = tl.get("kps")
        kp_by_frame = {}
        if tl_kps is not None:
            for fi, kp_row in zip(tl_frames, tl_kps, strict=False):
                kp_by_frame[int(fi)] = kp_row

        valid_events = [e for e in res.get("events", []) if e.get("valid", True)]

        start_f = max(0, int(round(max(0.0, t0 - 2.0) * fps)))
        end_f = int(round((t_end + 1.5) * fps))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

        out_w, out_h = 540, 960
        writer = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))
        if not writer.isOpened():
            return

        try:
            fidx = start_f
            while fidx <= end_f:
                ok, fr = cap.read()
                if not ok or fr is None:
                    break
                fh, fw = fr.shape[:2]
                sx, sy = out_w / float(fw), out_h / float(fh)

                vis = fr.copy()
                cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (16, 185, 129), 2)
                if fidx in kp_by_frame:
                    draw_topview_skeleton(vis, kp_by_frame[fidx])

                vis_s = cv2.resize(vis, (out_w, out_h))
                sec = fidx / fps
                if sec < t0:
                    state = "WAIT (HAND/DROP-IN)"
                    st_col = (180, 180, 180)
                    timer_txt = f"TIMER: 0.00s / {cutoff:.1f}s"
                elif sec <= t_end:
                    state = "ACTIVE"
                    st_col = (16, 255, 160)
                    timer_txt = f"TIMER: {sec - t0:.2f}s / {cutoff:.1f}s"
                else:
                    state = "CUTOFF" if res["cutoff_reached"] else "REMOVED"
                    st_col = (0, 200, 255)
                    timer_txt = f"END: {t_end - t0:.2f}s"

                active_evs = [e for e in valid_events if e["start_video_s"] <= sec <= e["end_video_s"]]
                cv2.rectangle(vis_s, (0, 0), (out_w, 90), (15, 23, 42), -1)
                cv2.putText(vis_s, f"ID #{res['animal_id']} | {state}", (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.60, st_col, 2)
                cv2.putText(vis_s, f"{timer_txt}  (vid {sec:.2f}s)", (14, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1)
                if active_evs:
                    ev = active_evs[0]
                    ec = EVENT_COLORS_BGR.get(ev["type_code"], (0, 200, 255))
                    cv2.putText(
                        vis_s,
                        f"ANOMALIA: {ev['type_code']} ({ev['start_rel_s']:.2f}s)",
                        (14, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.58, ec, 2,
                    )
                else:
                    cv2.putText(
                        vis_s,
                        f"Scaled {int(round(sx*100))}%x{int(round(sy*100))}% | {res.get('pose_engine', '')}",
                        (14, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 175, 195), 1,
                    )
                writer.write(vis_s)
                fidx += 1
        finally:
            writer.release()
    finally:
        cap.release()


def export_hotpad_results(
    results: list[dict[str, Any]],
    output_base_dir: str,
    use_comma: bool = False,
    save_audit_video: bool = True,
    log_cb: Optional[Callable[[str], None]] = None,
) -> tuple[str, str]:
    """
    Exports Hotpad_Osszesito.csv, Hotpad_Osszes_Esemeny.csv, per-subject folders with
    snapshots, contact sheets, and optional audit MP4 videos.
    """
    os.makedirs(output_base_dir, exist_ok=True)
    summary_csv = os.path.join(output_base_dir, "Hotpad_Osszesito.csv")
    events_csv = os.path.join(output_base_dir, "Hotpad_Osszes_Esemeny.csv")

    summary_headers = [
        "Egyed_ID", "Video_Fajl", "Video_Hossz_mp",
        "Kezdes_t0_mp", "Veg_t_end_mp", "Meresi_Idotartam_mp", "Cutoff_Elerve",
        "Elso_Anomalia_Rel_mp", "Elso_Anomalia_Video_mp", "Elso_Anomalia_Tipus",
        "Elso_Agaskodas_Rel_mp", "Elso_Labnyalogatas_Rel_mp", "Elso_Ugras_Rangas_Rel_mp",
        "Osszes_Esemeny_Db", "Agaskodas_Db", "Labnyalogatas_Db", "Ugras_Rangas_Db",
        "Esemenyek_Idopontjai_Rel_mp", "Pose_Motor",
    ]
    events_headers = [
        "Egyed_ID", "Video_Fajl", "Esemeny_Sorszam", "Tipus", "Tipus_Kod",
        "Kezdet_Rel_mp", "Veg_Rel_mp", "Idotartam_mp", "Csucs_Rel_mp",
        "Kezdet_Video_mp", "Veg_Video_mp", "Megbizhatosag", "Ervenyes",
    ]

    summary_rows = []
    all_event_rows = []

    for res in results:
        recompute_hotpad_timings(res)
        sid = str(res["animal_id"])
        safe_id = res["safe_id"]
        vname = res["video_name"]
        subj_dir = os.path.join(output_base_dir, f"Egyed_{safe_id}_hotpad")
        os.makedirs(subj_dir, exist_ok=True)
        for old_f in os.listdir(subj_dir):
            if old_f.startswith(f"egyed_{safe_id}_esemeny_") and old_f.endswith(".jpg"):
                try:
                    os.remove(os.path.join(subj_dir, old_f))
                except OSError:
                    pass

        t0 = float(res["t0_sec"])
        t_end = float(res["t_end_sec"])
        sm = res["summary"]

        valid_events = [
            e for e in res.get("events", [])
            if e.get("valid", True) and (e["start_video_s"] >= t0 - 0.05) and (e["start_video_s"] <= t_end + 0.05)
        ]
        valid_events.sort(key=lambda e: e["start_rel_s"])

        # Save t0 frame
        t0_img = decode_frame_jpg(res.get("t0_frame_buf"))
        if t0_img is not None:
            vis0 = t0_img.copy()
            draw_topview_skeleton(vis0, res.get("t0_keypoints"))
            cv2.putText(vis0, f"ID #{sid} | t0={t0:.2f}s (Timer 0.00s)", (24, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (16, 255, 160), 2)
            save_image_unicode(os.path.join(subj_dir, f"egyed_{safe_id}_t0_start.jpg"), vis0)

        subj_event_rows = []
        ev_str_parts = []
        for idx, ev in enumerate(res.get("events", []), start=1):
            ev_valid = bool(ev.get("valid", True))
            if ev_valid and (ev["start_video_s"] >= t0 - 0.05) and (ev["start_video_s"] <= t_end + 0.05):
                ev_str_parts.append(f"{ev['start_rel_s']:.2f}s[{ev['type_code']}]")
                snap = decode_frame_jpg(ev.get("frame_buf"))
                if snap is not None:
                    vis_e = snap.copy()
                    draw_topview_skeleton(vis_e, ev.get("keypoints"))
                    col = EVENT_COLORS_BGR.get(ev["type_code"], (0, 200, 255))
                    cv2.putText(
                        vis_e,
                        f"ID #{sid} | #{idx} {ev['type_label_hu']} | {ev['start_rel_s']:.2f}s - {ev['end_rel_s']:.2f}s",
                        (24, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.85, col, 2,
                    )
                    save_image_unicode(
                        os.path.join(subj_dir, f"egyed_{safe_id}_esemeny_{idx}_{ev['type_code'].lower()}_{ev['start_rel_s']:.2f}s.jpg"),
                        vis_e,
                    )

            row_ev = [
                _sanitize_csv_cell(sid),
                _sanitize_csv_cell(vname),
                idx,
                _sanitize_csv_cell(ev["type_label_hu"]),
                _sanitize_csv_cell(ev["type_code"]),
                _fmt_num(ev["start_rel_s"], "{:.2f}", use_comma),
                _fmt_num(ev["end_rel_s"], "{:.2f}", use_comma),
                _fmt_num(ev["duration_s"], "{:.2f}", use_comma),
                _fmt_num(ev["peak_rel_s"], "{:.2f}", use_comma),
                _fmt_num(ev["start_video_s"], "{:.2f}", use_comma),
                _fmt_num(ev["end_video_s"], "{:.2f}", use_comma),
                _fmt_num(ev["confidence"], "{:.3f}", use_comma),
                "Igen" if ev_valid else "Nem",
            ]
            subj_event_rows.append(row_ev)
            all_event_rows.append(row_ev)

        ev_list_str = ", ".join(ev_str_parts) if ev_str_parts else "Nincs"
        fmt_opt = lambda v: _fmt_num(v, "{:.2f}", use_comma) if v is not None else ""
        s_row = [
            _sanitize_csv_cell(sid),
            _sanitize_csv_cell(vname),
            _fmt_num(res["duration_s"], "{:.2f}", use_comma),
            _fmt_num(t0, "{:.2f}", use_comma),
            _fmt_num(t_end, "{:.2f}", use_comma),
            _fmt_num(res["measured_duration_s"], "{:.2f}", use_comma),
            "Igen" if res["cutoff_reached"] else "Nem",
            fmt_opt(sm["first_anomaly_rel_s"]),
            fmt_opt(sm["first_anomaly_video_s"]),
            _sanitize_csv_cell(str(sm["first_anomaly_type"])),
            fmt_opt(sm["first_rearing_rel_s"]),
            fmt_opt(sm["first_paw_licking_rel_s"]),
            fmt_opt(sm["first_jump_flinch_rel_s"]),
            sm["total_events"],
            sm["rearing_count"],
            sm["paw_licking_count"],
            sm["jump_flinch_count"],
            _sanitize_csv_cell(ev_list_str),
            _sanitize_csv_cell(str(res.get("pose_engine", ""))),
        ]
        summary_rows.append(s_row)

        # Individual CSVs
        with open(os.path.join(subj_dir, f"egyed_{safe_id}_hotpad_osszesito.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(summary_headers)
            w.writerow(s_row)
        with open(os.path.join(subj_dir, f"egyed_{safe_id}_hotpad_esemenyek.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(events_headers)
            w.writerows(subj_event_rows)

        _render_hotpad_contact_sheet(res, os.path.join(subj_dir, f"egyed_{safe_id}_esemenyek_attekinto.jpg"))
        if save_audit_video:
            _render_hotpad_audit_video(res, os.path.join(subj_dir, f"egyed_{safe_id}_hotpad_audit.mp4"))

        if log_cb:
            log_cb(f"✔ [Hotpad Export] #{sid} -> {subj_dir}")

    with open(summary_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(summary_headers)
        w.writerows(summary_rows)

    with open(events_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(events_headers)
        w.writerows(all_event_rows)

    return summary_csv, events_csv
