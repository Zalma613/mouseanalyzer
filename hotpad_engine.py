"""
Hotpad (Hotplate) top-view behavioral analysis engine for MouseAnalyzer PRO.

Detects timer start (t0: experimenter hand/tail-hold removed, all 4 paws on plate),
cutoff/removal end (t_end: min(t0 + 30s, hand re-entry, EOF)), and all behavioral
anomaly events (Rearing, Paw Licking, Jump/Flinch) with relative & video timestamps
using DeepLabCut 3.x SuperAnimal-TopViewMouse + OpenCV multi-channel fusion.
"""

from __future__ import annotations

import csv
import logging
import math
import os
import sys
import threading
from typing import Any, Callable, Optional

import cv2
import numpy as np

DEFAULT_CUTOFF_SEC = 30.0  # max time the animal may stay on the plate

# Reported "animal time" (latency): removal by the assistant, or the reaction just before it
LATENCY_MODE_REMOVAL = "removal"
LATENCY_MODE_REACTION = "reaction"
LATENCY_MODE_FIRST_NOCI = "first_nociceptive"
LATENCY_MODES = (LATENCY_MODE_FIRST_NOCI, LATENCY_MODE_REMOVAL, LATENCY_MODE_REACTION)
DEFAULT_LATENCY_MODE = LATENCY_MODE_FIRST_NOCI
# First nociceptive reaction further than this before the removal is flagged for review.
REACTION_REMOVAL_GAP_WARN_S = 3.0
logger = logging.getLogger("MouseTracker.Hotpad")
FPS_SOURCE_CONTAINER = "container"
FPS_SOURCE_DEFAULT = "default_30"  # the container gave no usable frame rate
LATENCY_SOURCE_REMOVAL_NO_REACTION = "Kivétel (reakció nem detektálva)"
DEFAULT_SCORE_CAP_SEC = 20.0  # reported animal time is capped here (protocol: > 20 s is scored as 20 s)
DEFAULT_REACTION_WINDOW_S = 3.0  # a reaction counts as "pre-removal" within this many s of t_end
DEFAULT_DLC_MODEL = "hrnet_w32"
DEFAULT_SAM_MODEL = "sam2.1_t.pt"
DEFAULT_HOTPAD_YOLO_MODEL = "hotpad_pose_ai.pt"
DEFAULT_HOTPAD_BEHAVIOR_NPZ = "hotpad_behavior_clf.npz"
DEFAULT_HOTPAD_BEHAVIOR_MODEL = "hotpad_behavior_clf.joblib"

HOTPAD_YOLO_KEYPOINTS = (
    "nose", "left_ear", "right_ear", "neck",
    "mid_back", "left_hip", "right_hip", "tail_base",
)

BEHAVIOR_FEATURE_NAMES = (
    "body_len_ratio",
    "torso_major_ratio",
    "torso_aspect",
    "area_ratio",
    "ear_dist_ratio",
    "head_tri_ratio",
    "head_scale_ratio",
    "head_sil_ratio",
    "nose_protrusion_ratio",
    "bright_head_ratio",
    "nose_hip_ratio",
    "spine_bend_norm",
    "head_missing_flag",
    "over_wall_frac",
    "wall_dist_bl",
    "head_outward_cos",
    "center_speed_bl",
    "head_rel_speed_bl",
    "body_accel_bl",
    "disp_02s_bl",
    "roll_mean_bl_ratio",
    "roll_mean_head_scale",
    "roll_std_head_spd",
    "roll_min_nose_hip",
)

EVENT_REARING = "REARING"
EVENT_PAW_LICKING = "PAW_LICKING"
EVENT_JUMP_FLINCH = "JUMP_FLINCH"
# Only these end a hot-plate latency (rearing is exploratory).
NOCICEPTIVE_EVENT_CODES = (EVENT_PAW_LICKING, EVENT_JUMP_FLINCH)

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
_SAM_LOCK = threading.Lock()
_SAM_MODEL_CACHE: dict[str, tuple[Any, str]] = {}
_YOLO_POSE_LOCK = threading.Lock()
_YOLO_POSE_CACHE: dict[str, tuple[Any, str]] = {}
_BEHAVIOR_CLF_LOCK = threading.Lock()
_BEHAVIOR_CLF_CACHE: dict[str, dict[str, Any]] = {}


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


class _JpegFrameList:
    """
    Memory-light read-only frame sequence: frames are kept as high-quality JPEG bytes and
    decoded on access (small LRU cache). A 30 s 1080x1920 window is ~6 GB as raw BGR arrays
    (the analysis process was OOM-killed); as JPEG it is ~150-250 MB.
    Supports len(), int indexing (incl. negative), slicing (-> list of arrays) and iteration.
    """

    def __init__(self, quality: int = 95, cache_size: int = 6) -> None:
        self._bufs: list[bytes] = []
        self._quality = int(quality)
        self._cache: dict[int, np.ndarray] = {}
        self._order: list[int] = []
        self._cache_size = max(1, int(cache_size))

    def append(self, frame: np.ndarray) -> None:
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), self._quality])
        self._bufs.append(buf.tobytes() if ok else b"")

    def __len__(self) -> int:
        return len(self._bufs)

    def __bool__(self) -> bool:
        return len(self._bufs) > 0

    def _get(self, i: int) -> np.ndarray:
        if i < 0:
            i += len(self._bufs)
        if i < 0 or i >= len(self._bufs):
            raise IndexError(i)
        hit = self._cache.get(i)
        if hit is not None:
            return hit
        fr = cv2.imdecode(np.frombuffer(self._bufs[i], dtype=np.uint8), cv2.IMREAD_COLOR)
        self._cache[i] = fr
        self._order.append(i)
        if len(self._order) > self._cache_size:
            self._cache.pop(self._order.pop(0), None)
        return fr

    def __getitem__(self, idx: Any) -> Any:
        if isinstance(idx, slice):
            return [self._get(i) for i in range(*idx.indices(len(self._bufs)))]
        return self._get(int(idx))

    def __iter__(self):
        for i in range(len(self._bufs)):
            yield self._get(i)


class _LazyGrayList:
    """Grayscale view of a frame sequence, converted on demand with a small cache."""

    def __init__(self, frames: Any, cache_size: int = 4) -> None:
        self._frames = frames
        self._cache: dict[int, np.ndarray] = {}
        self._order: list[int] = []
        self._cache_size = max(2, int(cache_size))

    def __len__(self) -> int:
        return len(self._frames)

    def __getitem__(self, i: int) -> np.ndarray:
        hit = self._cache.get(i)
        if hit is not None:
            return hit
        f = self._frames[i]
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if f.ndim == 3 else f
        self._cache[i] = g
        self._order.append(i)
        if len(self._order) > self._cache_size:
            self._cache.pop(self._order.pop(0), None)
        return g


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


def compute_clean_hotpad_bg(cap: cv2.VideoCapture, num_samples: int = 20) -> Optional[np.ndarray]:
    """
    Computes a clean empty-plate BGR background image.
    Skips initial auto-exposure frames, discards luminance outliers (flashes / camera pickup),
    and prefers quiet early empty frames when available.
    """
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total_frames <= 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, fr = cap.read()
        return fr if ok else None

    start_skip = min(20, max(0, total_frames // 15))
    end_idx = max(start_skip, total_frames - 2)
    idxs = np.linspace(start_skip, end_idx, min(num_samples, max(1, end_idx - start_skip + 1)), dtype=int)
    samples = []
    lums = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, fr = cap.read()
        if ok and fr is not None:
            samples.append(fr)
            lums.append(float(np.mean(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))))
    if not samples:
        return None

    med_lum = float(np.median(lums))
    inliers = [s for s, lm in zip(samples, lums, strict=False) if abs(lm - med_lum) <= 18.0]
    if len(inliers) < 3:
        inliers = samples
    median_bg = np.median(np.stack(inliers, axis=0), axis=0).astype(np.uint8)

    # Prefer quiet early empty frames (skipping frame-0 exposure ramp)
    early_frames = []
    early_end = min(total_frames, start_skip + 48)
    for fi in range(start_skip, early_end, 6):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        if ok and fr is not None:
            lum = float(np.mean(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)))
            if abs(lum - med_lum) > 18.0:
                continue
            diff_pct = float(np.mean(np.max(cv2.absdiff(fr, median_bg), axis=2) > 26))
            if diff_pct < 0.018:
                early_frames.append(fr)

    if len(early_frames) >= 2:
        return np.median(np.stack(early_frames, axis=0), axis=0).astype(np.uint8)
    return median_bg


def detect_hotpad_plate_roi(bg_bgr: np.ndarray) -> dict[str, Any]:
    """
    Segments the black hotpad surface from surrounding cardboard walls and tubes.
    Fills specular glare holes inside the plate contour, computes wall distance transform,
    and builds an expanded search_mask so rearing heads over walls/tubes are never clipped.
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

    # Cool-tinted (blue-ish white balance) plates exceed S=68 although they are clearly not
    # cardboard; anything noticeably blue-shifted (R <= B) and not blown-out counts as plate too.
    cool_plate = ((r_ch - b_ch) <= 4) & (gray < 245)
    raw_plate = (
        ((sat < 68) & (~warm_tan) & (gray < 175))
        | ((sat < 38) & (~warm_tan) & (gray < 235))
        | cool_plate
    )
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
            # The plate is a convex quadrilateral: take the convex hull so the central specular
            # glare (which often leaks to the plate edge and leaves a deep "bay" in the raw
            # contour) is counted as plate, then carve back only real warm cardboard (wall
            # flaps / tube notches) that the hull bridged over.
            hull = cv2.convexHull(best_c)
            cv2.drawContours(plate_mask, [hull], -1, 255, thickness=-1)
            tan_u8 = cv2.morphologyEx(
                (warm_tan & (gray > 80)).astype(np.uint8) * 255,
                cv2.MORPH_OPEN,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
            )
            carved = cv2.bitwise_and(plate_mask, cv2.bitwise_not(tan_u8))
            c_cnts, _ = cv2.findContours(carved, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if c_cnts:
                c_best = max(c_cnts, key=cv2.contourArea)
                if cv2.contourArea(c_best) >= 0.6 * cv2.contourArea(hull):
                    plate_mask.fill(0)
                    cv2.drawContours(plate_mask, [c_best], -1, 255, thickness=-1)
        else:
            cnts = []

    if not cnts:
        px1, py1 = int(w * 0.14), int(h * 0.03)
        px2, py2 = int(w * 0.86), int(h * 0.93)
        cv2.rectangle(plate_mask, (px1, py1), (px2, py2), 255, -1)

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

    # Expanded search region (~14% of min dim outward) so rearing heads over walls/tubes stay intact
    k_exp = max(15, int(round(0.28 * min(h, w))) | 1)
    search_mask = cv2.dilate(plate_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_exp, k_exp)))
    margin = min(6, max(2, min(h, w) // 60))
    search_mask[:margin, :] = 0
    search_mask[-margin:, :] = 0
    search_mask[:, :margin] = 0
    search_mask[:, -margin:] = 0

    wall_dist_map = cv2.distanceTransform(plate_mask, cv2.DIST_L2, 5)

    # Precompute downscaled working buffers (~640px max dim -> 8-9x faster per-frame OpenCV scanning)
    work_scale = min(1.0, 640.0 / float(max(1, h, w)))
    if work_scale < 0.99:
        sw = max(32, int(round(w * work_scale)))
        sh = max(32, int(round(h * work_scale)))
        bg_small = cv2.resize(bg_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
        bg_gray_small = cv2.cvtColor(bg_small, cv2.COLOR_BGR2GRAY)
        plate_mask_small = (cv2.resize(plate_mask, (sw, sh), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8) * 255
        search_mask_small = (cv2.resize(search_mask, (sw, sh), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8) * 255
    else:
        work_scale = 1.0
        bg_small = bg_bgr
        bg_gray_small = gray
        plate_mask_small = plate_mask
        search_mask_small = search_mask
    bg_lab_small = cv2.cvtColor(bg_small, cv2.COLOR_BGR2LAB).astype(np.float32)

    return {
        "bbox": (px, py, pw, ph),
        "plate_mask": plate_mask,
        "search_mask": search_mask,
        "wall_dist_map": wall_dist_map,
        "plate_area": int(np.count_nonzero(plate_mask)),
        "bg_gray": gray,
        "work_scale": float(work_scale),
        "bg_small": bg_small,
        "bg_gray_small": bg_gray_small,
        "bg_lab_small": bg_lab_small,
        "plate_mask_small": plate_mask_small,
        "search_mask_small": search_mask_small,
        "plate_area_small": int(np.count_nonzero(plate_mask_small)),
    }


def _extract_mask_geometry(
    frame_bgr: np.ndarray,
    best_cnt: np.ndarray,
    plate_info: dict[str, Any],
    gray: Optional[np.ndarray] = None,
    r_ch: Optional[np.ndarray] = None,
    g_ch: Optional[np.ndarray] = None,
    b_ch: Optional[np.ndarray] = None,
    pink_score: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """
    Computes torso/tail-stripped geometry, DLC crop bbox, over-wall fraction, bright ear/head
    fraction, and geometric tail/head anchors from a single mouse contour.
    """
    h, w = frame_bgr.shape[:2]
    plate_mask = plate_info["plate_mask"]
    plate_area = max(1, plate_info["plate_area"])
    if gray is None:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    if b_ch is None or g_ch is None or r_ch is None:
        b_ch = frame_bgr[:, :, 0].astype(np.int16)
        g_ch = frame_bgr[:, :, 1].astype(np.int16)
        r_ch = frame_bgr[:, :, 2].astype(np.int16)
    if pink_score is None:
        pink_score = np.maximum(0, r_ch - g_ch) + np.maximum(0, r_ch - b_ch)

    best_area = float(cv2.contourArea(best_cnt))
    bx, by, bw, bh = cv2.boundingRect(best_cnt)
    m_mom = cv2.moments(best_cnt)
    cx = float(m_mom["m10"] / m_mom["m00"]) if m_mom["m00"] > 0 else float(bx + 0.5 * bw)
    cy = float(m_mom["m01"] / m_mom["m00"]) if m_mom["m00"] > 0 else float(by + 0.5 * bh)

    aspect = float(max(bw, bh)) / float(max(1, min(bw, bh)))
    if len(best_cnt) >= 5:
        _center, (ew, eh), _ang = cv2.fitEllipse(best_cnt)
        if min(ew, eh) > 1.0:
            aspect = float(max(ew, eh) / min(ew, eh))

    c_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(c_mask, [best_cnt], -1, 255, thickness=-1)
    k_sz = max(9, int(round(0.022 * min(h, w))) | 1)
    torso_mask = cv2.morphologyEx(c_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz)))
    t_cnts, _ = cv2.findContours(torso_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    torso_area = best_area
    torso_major = float(max(bw, bh))
    torso_minor = float(min(bw, bh))
    torso_aspect = aspect
    dlc_bbox = (int(bx), int(by), int(bw), int(bh))
    core_mask = c_mask
    tail_base_ocv = None
    head_tip_ocv = None

    if t_cnts:
        t_best = max(t_cnts, key=cv2.contourArea)
        t_ar = float(cv2.contourArea(t_best))
        if t_ar > 0.15 * max(1.0, best_area):
            torso_area = t_ar
            tm_mom = cv2.moments(t_best)
            if tm_mom["m00"] > 0:
                cx = float(tm_mom["m10"] / tm_mom["m00"])
                cy = float(tm_mom["m01"] / tm_mom["m00"])
            if len(t_best) >= 5:
                _, (tew, teh), _ = cv2.fitEllipse(t_best)
                if min(tew, teh) > 1.0:
                    torso_major = float(max(tew, teh))
                    torso_minor = float(min(tew, teh))
                    torso_aspect = torso_major / torso_minor
            else:
                _, _, tbw, tbh = cv2.boundingRect(t_best)
                torso_major = float(max(tbw, tbh))
                torso_minor = float(min(tbw, tbh))
                torso_aspect = torso_major / max(1.0, torso_minor)

            core_only = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(core_only, [t_best], -1, 255, thickness=-1)
            dil_sz = max(21, int(round(0.45 * torso_major)) | 1)
            # Equivalent to a dil_sz elliptical dilation, but O(N) via the distance transform:
            # a huge elliptical kernel (large blobs during exposure ramps / hand entry) made
            # cv2.dilate take seconds per frame.
            near_torso = (
                cv2.distanceTransform(cv2.bitwise_not(core_only), cv2.DIST_L2, 3) <= (0.5 * dil_sz)
            ).astype(np.uint8) * 255
            head_body_mask = cv2.bitwise_and(c_mask, near_torso)
            hb_ys, hb_xs = np.where(head_body_mask > 0)
            if hb_xs.size > 0:
                hx1, hy1 = int(hb_xs.min()), int(hb_ys.min())
                hx2, hy2 = int(hb_xs.max()), int(hb_ys.max())
                dlc_bbox = (hx1, hy1, hx2 - hx1 + 1, hy2 - hy1 + 1)
            core_mask = core_only

            tail_k = max(5, int(round(11 * max(0.33, min(h, w) / 1080.0))) | 1)
            tail_rem = cv2.subtract(c_mask, cv2.dilate(core_only, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tail_k, tail_k))))
            tail_cnts, _ = cv2.findContours(tail_rem, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if tail_cnts:
                tb_c = max(tail_cnts, key=cv2.contourArea)
                if float(cv2.contourArea(tb_c)) > max(12.0, 0.0003 * plate_area):
                    tpts = tb_c.reshape(-1, 2).astype(np.float64)
                    tdists = np.hypot(tpts[:, 0] - cx, tpts[:, 1] - cy)
                    tb_pt = tpts[int(np.argmin(tdists))]
                    tail_base_ocv = (float(tb_pt[0]), float(tb_pt[1]))
                    bpts = t_best.reshape(-1, 2).astype(np.float64)
                    bdists = np.hypot(bpts[:, 0] - tb_pt[0], bpts[:, 1] - tb_pt[1])
                    ht_pt = bpts[int(np.argmax(bdists))]
                    head_tip_ocv = (float(ht_pt[0]), float(ht_pt[1]))

    over_wall_px = int(np.count_nonzero((core_mask > 0) & (plate_mask == 0)))
    core_px = max(1, int(np.count_nonzero(core_mask)))
    over_wall_frac = float(over_wall_px) / float(core_px)

    pink_vals = pink_score[(c_mask > 0) & (pink_score > 16)]
    pink_paw_score = float(len(pink_vals)) / max(1.0, best_area)

    ear_k = 3 if min(h, w) < 600 else 5
    ear_m = (core_mask > 0) & (gray > 145) & (r_ch >= g_ch - 6) & (r_ch >= b_ch)
    ear_u8 = cv2.morphologyEx(ear_m.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((ear_k, ear_k), np.uint8))
    bright_head_frac = float(np.count_nonzero(ear_u8)) / float(core_px)

    approx_poly = cv2.approxPolyDP(best_cnt, 2.5, True).reshape(-1, 2).astype(np.int16)

    return {
        "bbox": (int(bx), int(by), int(bw), int(bh)),
        "dlc_bbox": dlc_bbox,
        "area": best_area,
        "centroid": (cx, cy),
        "top_y": int(by),
        "aspect": aspect,
        "torso_area": torso_area,
        "torso_major": torso_major,
        "torso_minor": torso_minor,
        "torso_aspect": torso_aspect,
        "over_wall_frac": over_wall_frac,
        "pink_paw_score": pink_paw_score,
        "bright_head_frac": bright_head_frac,
        "contour_pts": approx_poly,
        "tail_base_ocv": tail_base_ocv,
        "head_tip_ocv": head_tip_ocv,
    }


def _scale_box_xywh(box: tuple[int, int, int, int], inv: float, max_w: int, max_h: int) -> tuple[int, int, int, int]:
    bx, by, bw, bh = box
    x1 = max(0, min(max_w - 2, int(round(bx * inv))))
    y1 = max(0, min(max_h - 2, int(round(by * inv))))
    x2 = max(x1 + 2, min(max_w, int(round((bx + bw) * inv))))
    y2 = max(y1 + 2, min(max_h, int(round((by + bh) * inv))))
    return (x1, y1, x2 - x1, y2 - y1)


def _compensate_illumination(
    frame_bgr: np.ndarray, bg_bgr: np.ndarray, search_mask: Optional[np.ndarray] = None
) -> np.ndarray:
    """Per-channel gain correction of the frame toward the empty-plate background.

    A room light switched on/off or an exposure / white-balance jump changes the whole scene; without
    correction more than 42 % of the pixels differ from the background, every frame is flagged as
    "camera moved", and the trial start is found only after the light changes back (in a test
    recording t0 was found ~16 s late, in another one only after the removal).

    The gain is measured on the cardboard walls / surroundings outside the search arena, separately
    in the four image quadrants. A real light change shifts all of them alike; a mouse leaping toward
    the camera or a hand covers only part of them (a test recording: jump at 18.9 s), so when the
    quadrant gains disagree by more than 0.12 the frame is left untouched. The gain is clipped to
    0.7-1.45 and applied only when it differs from 1 by more than 8 %.
    """
    if frame_bgr is None or bg_bgr is None or frame_bgr.shape != bg_bgr.shape:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    if search_mask is not None and search_mask.shape[:2] == (h, w):
        ref = search_mask == 0
        if int(np.count_nonzero(ref)) < 0.08 * ref.size:
            ref = np.ones((h, w), dtype=bool)
    else:
        ref = np.ones((h, w), dtype=bool)
    yy, xx = np.mgrid[0:h, 0:w]
    gains = []
    for qy in (yy < h // 2, yy >= h // 2):
        for qx in (xx < w // 2, xx >= w // 2):
            m = ref & qy & qx
            if int(np.count_nonzero(m)) < 0.01 * ref.size:
                continue
            fr_med = np.median(frame_bgr[m][::3], axis=0).astype(np.float32)
            bg_med = np.median(bg_bgr[m][::3], axis=0).astype(np.float32)
            gains.append(bg_med / np.maximum(fr_med, 1.0))
    if len(gains) < 2:
        return frame_bgr
    g = np.asarray(gains)
    spread = float(np.max(g.mean(axis=1)) - np.min(g.mean(axis=1)))
    if spread > 0.12:
        return frame_bgr
    gain = np.clip(np.median(g, axis=0), 0.7, 1.45)
    if float(np.max(np.abs(gain - 1.0))) <= 0.08:
        return frame_bgr
    return np.clip(frame_bgr.astype(np.float32) * gain[None, None, :], 0, 255).astype(np.uint8)


def _detect_hand_and_mouse(
    frame_bgr: np.ndarray,
    bg_bgr: np.ndarray,
    plate_info: dict[str, Any],
    prev_centroid: Optional[tuple[float, float]] = None,
) -> dict[str, Any]:
    """
    Detects camera pickup, experimenter hand/glove intrusion, border drop-ins (top or bottom),
    and the dark mouse silhouette across the expanded plate+wall search arena.
    Runs internally at ~640px max dimension when plate_info provides precomputed work buffers
    for 5-10x faster scanning, then maps geometry accurately back to full frame coordinates.
    """
    orig_h, orig_w = frame_bgr.shape[:2]
    ws = float(plate_info.get("work_scale", 1.0))
    if ws < 0.99 and "bg_small" in plate_info:
        bg_work = plate_info["bg_small"]
        sh, sw = bg_work.shape[:2]
        fr_work = cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
        plate_mask = plate_info["plate_mask_small"]
        search_mask = plate_info.get("search_mask_small", plate_mask)
        plate_area = max(1, int(plate_info.get("plate_area_small", int(np.count_nonzero(plate_mask)))))
        bg_gray = plate_info["bg_gray_small"]
        bg_lab = plate_info["bg_lab_small"]
        prev_c_work = (prev_centroid[0] * ws, prev_centroid[1] * ws) if prev_centroid is not None else None
        h, w = sh, sw
    else:
        ws = 1.0
        fr_work = frame_bgr
        bg_work = bg_bgr
        plate_mask = plate_info["plate_mask"]
        search_mask = plate_info.get("search_mask", plate_mask)
        plate_area = max(1, plate_info["plate_area"])
        bg_gray = plate_info.get("bg_gray")
        if bg_gray is None:
            bg_gray = cv2.cvtColor(bg_work, cv2.COLOR_BGR2GRAY)
        bg_lab = plate_info.get("bg_lab_small")
        if bg_lab is None:
            bg_lab = cv2.cvtColor(bg_work, cv2.COLOR_BGR2LAB).astype(np.float32)
        prev_c_work = prev_centroid
        h, w = orig_h, orig_w

    fr_work = _compensate_illumination(fr_work, bg_work, search_mask)
    hsv = cv2.cvtColor(fr_work, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(fr_work, cv2.COLOR_BGR2GRAY)
    diff_bgr = cv2.absdiff(fr_work, bg_work)
    max_diff = np.max(diff_bgr, axis=2)

    # 0. Global scene shift / camera pickup detection
    global_shift_frac = float(np.mean(max_diff > 35))
    if global_shift_frac > 0.42:
        return {
            "hand_present": True,
            "camera_moved": True,
            "mouse_present": False,
            "border_entry": False,
            "touching_top": False,
            "bbox": None,
            "dlc_bbox": None,
            "area": 0.0,
            "centroid": None,
            "top_y": None,
            "aspect": 1.0,
            "torso_area": 0.0,
            "torso_major": 0.0,
            "torso_minor": 0.0,
            "torso_aspect": 1.0,
            "over_wall_frac": 0.0,
            "pink_paw_score": 0.0,
            "bright_head_frac": 0.0,
            "contour_pts": None,
            "tail_base_ocv": None,
            "head_tip_ocv": None,
        }

    # 1. Blue nitrile glove / sleeve / large bright hand intrusion (must differ from static bg!)
    b_ch = fr_work[:, :, 0].astype(np.int16)
    g_ch = fr_work[:, :, 1].astype(np.int16)
    r_ch = fr_work[:, :, 2].astype(np.int16)

    k3 = max(3, int(round(5 * ws)) | 1) if ws < 0.99 else 5
    k11 = max(5, int(round(11 * ws)) | 1) if ws < 0.99 else 11
    k13 = max(5, int(round(13 * ws)) | 1) if ws < 0.99 else 13
    k31 = max(7, int(round(31 * ws)) | 1) if ws < 0.99 else 31

    # Nitrile glove is strongly saturated blue (S ~110-180, B-R ~ 80-120). The glossy black fur
    # under the bluish specular glare also turns blue-ish (S ~ 55-70, B-R ~ 40), so the old
    # S>=60 / B-R>=24 limits carved the mouse's back out of the silhouette and raised
    # spurious single-frame "hand" flags that cut the trial short.
    blue_glove = (max_diff > 24) & (
        ((hsv[:, :, 0] >= 88) & (hsv[:, :, 0] <= 134) & (hsv[:, :, 1] >= 92) & (hsv[:, :, 2] >= 75))
        | ((b_ch - r_ch >= 64) & (b_ch > g_ch) & (gray >= 85))
    )
    blue_u8 = cv2.morphologyEx(blue_glove.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((k3, k3), np.uint8))
    blue_clean = blue_u8 > 0

    bright_intrusion = (max_diff > 32) & (gray > 155) & (plate_mask > 0)
    blue_area_frac = float(np.count_nonzero(blue_clean)) / float(h * w)
    bright_plate_frac = float(np.count_nonzero(bright_intrusion)) / float(plate_area)

    hand_mask = blue_clean | ((bright_plate_frac > 0.08) & bright_intrusion)
    hand_present = (blue_area_frac > 0.015) or (bright_plate_frac > 0.085)

    # Orientation-agnostic entry drop-in strips (top 7% AND bottom 7% for 180-deg rotated videos)
    strip_h = max(14, int(round(0.07 * h)))
    top_fg_frac = float(np.count_nonzero(max_diff[:strip_h, :] > 26)) / float(max(1, strip_h * w))
    bot_fg_frac = float(np.count_nonzero(max_diff[h - strip_h :, :] > 26)) / float(max(1, strip_h * w))
    border_entry = max(top_fg_frac, bot_fg_frac) > 0.11

    # 2. Mouse foreground detection inside expanded arena (hysteresis plate + dark fur over walls/tubes)
    lab_fr = cv2.cvtColor(fr_work, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_l2 = np.sqrt(np.sum((lab_fr - bg_lab) ** 2, axis=2))

    pink_score = np.maximum(0, r_ch - g_ch) + np.maximum(0, r_ch - b_ch)
    strong_plate = ((max_diff > 22) | (lab_l2 > 20.0) | ((pink_score > 26) & (max_diff > 12))) & (plate_mask > 0)
    weak_plate = ((max_diff > 14) | (lab_l2 > 13.0)) & (plate_mask > 0)
    fg_wall = ((bg_gray.astype(np.int16) - gray.astype(np.int16)) > 22) & (max_diff > 20) & (search_mask > 0) & (plate_mask == 0)
    fg = (strong_plate | fg_wall) & (~hand_mask)

    fg_u8 = fg.astype(np.uint8) * 255
    # Open first to strip scattered white bedding specks, then moderate close
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_OPEN, np.ones((k3, k3), np.uint8))
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, np.ones((k11, k11), np.uint8))

    cnts, _ = cv2.findContours(fg_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_mouse_area = max(32.0 if ws < 0.99 else 220.0, 0.003 * plate_area)
    max_mouse_area = 0.25 * plate_area

    best_cnt = None
    best_score = -1e9
    dist_scale = 0.30 * float(min(h, w))

    for c in cnts:
        area = float(cv2.contourArea(c))
        if area < min_mouse_area:
            continue
        if area > max_mouse_area:
            hand_present = True
            continue
        score = area
        if prev_c_work is not None:
            m_c = cv2.moments(c)
            if m_c["m00"] > 0:
                ccx = float(m_c["m10"] / m_c["m00"])
                ccy = float(m_c["m01"] / m_c["m00"])
                d_prev = float(math.hypot(ccx - prev_c_work[0], ccy - prev_c_work[1]))
                score = area * math.exp(-d_prev / max(20.0, dist_scale))
        if score > best_score:
            best_score = score
            best_cnt = c

    if best_cnt is None:
        return {
            "hand_present": hand_present,
            "camera_moved": False,
            "mouse_present": False,
            "border_entry": border_entry,
            "touching_top": border_entry,
            "bbox": None,
            "dlc_bbox": None,
            "area": 0.0,
            "centroid": None,
            "top_y": None,
            "aspect": 1.0,
            "torso_area": 0.0,
            "torso_major": 0.0,
            "torso_minor": 0.0,
            "torso_aspect": 1.0,
            "over_wall_frac": 0.0,
            "pink_paw_score": 0.0,
            "bright_head_frac": 0.0,
            "contour_pts": None,
            "tail_base_ocv": None,
            "head_tip_ocv": None,
        }

    # Hysteresis region-growing into connected subtle snout/ears near strong body
    seed_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(seed_mask, [best_cnt], -1, 255, thickness=-1)
    weak_fg = ((weak_plate | fg_wall) & (~hand_mask)).astype(np.uint8) * 255
    weak_fg = cv2.morphologyEx(weak_fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    near_seed = cv2.dilate(seed_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k31, k31)))
    grown = cv2.bitwise_or(seed_mask, cv2.bitwise_and(weak_fg, near_seed))
    grown = cv2.morphologyEx(grown, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k13, k13)))
    g_cnts, _ = cv2.findContours(grown, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if g_cnts:
        grown_best = max(g_cnts, key=cv2.contourArea)
        grown_area = float(cv2.contourArea(grown_best))
        if grown_area <= max_mouse_area:
            best_cnt = grown_best

    bx, by, bw, bh = cv2.boundingRect(best_cnt)
    touching_border = border_entry or ((by <= 4) and (top_fg_frac > 0.03)) or ((by + bh >= h - 4) and (bot_fg_frac > 0.03))

    work_plate = {"plate_mask": plate_mask, "plate_area": plate_area}
    geom = _extract_mask_geometry(
        fr_work, best_cnt, work_plate,
        gray=gray, r_ch=r_ch, g_ch=g_ch, b_ch=b_ch, pink_score=pink_score,
    )
    if ws < 0.99:
        inv = 1.0 / ws
        inv2 = inv * inv
        geom["bbox"] = _scale_box_xywh(geom["bbox"], inv, orig_w, orig_h)
        geom["dlc_bbox"] = _scale_box_xywh(geom["dlc_bbox"], inv, orig_w, orig_h)
        geom["area"] = float(geom["area"]) * inv2
        geom["torso_area"] = float(geom["torso_area"]) * inv2
        geom["torso_major"] = float(geom["torso_major"]) * inv
        geom["torso_minor"] = float(geom["torso_minor"]) * inv
        gcx, gcy = geom["centroid"]
        geom["centroid"] = (float(gcx * inv), float(gcy * inv))
        geom["top_y"] = int(round(geom["top_y"] * inv))
        if geom["contour_pts"] is not None:
            geom["contour_pts"] = np.round(geom["contour_pts"].astype(np.float32) * inv).astype(np.int16)
        if geom["tail_base_ocv"] is not None:
            geom["tail_base_ocv"] = (float(geom["tail_base_ocv"][0] * inv), float(geom["tail_base_ocv"][1] * inv))
        if geom["head_tip_ocv"] is not None:
            geom["head_tip_ocv"] = (float(geom["head_tip_ocv"][0] * inv), float(geom["head_tip_ocv"][1] * inv))

    geom["hand_present"] = hand_present
    geom["camera_moved"] = False
    geom["mouse_present"] = True
    geom["border_entry"] = touching_border
    geom["touching_top"] = touching_border
    return geom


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
    - t0: start of the main settled on-plate trial segment (hand/glove & drop-in cleared)
    - t_end: min(t0 + cutoff_sec, hand re-entry / camera pickup / disappearance, EOF)
    - per-frame OpenCV bounding boxes, core torso bboxes, & presence telemetry
    """
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    fps_source = FPS_SOURCE_CONTAINER
    if fps <= 1.0 or not np.isfinite(fps):
        fps = 30.0
        fps_source = FPS_SOURCE_DEFAULT
        logger.warning("Hotpad: the video's frame rate is unreadable, 30 fps assumed (all times may be off)")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    stride = max(1, int(stride))

    records: list[dict[str, Any]] = []
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    fidx = 0
    prev_centroid = None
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
        det = _detect_hand_and_mouse(fr, bg_bgr, plate_info, prev_centroid=prev_centroid)
        if det["mouse_present"] and (not det["hand_present"]) and (not det["camera_moved"]):
            prev_centroid = det["centroid"]
        elif det["hand_present"] or det["camera_moved"]:
            prev_centroid = None
        det["frame_idx"] = fidx
        det["sec"] = fidx / fps
        records.append(det)
        fidx += 1

    if not records:
        return {
            "fps": fps,
            "fps_source": fps_source,
            "total_frames": total_frames,
            "duration_s": 0.0,
            "t0_frame": 0,
            "t0_sec": 0.0,
            "t_end_frame": 0,
            "t_end_sec": 0.0,
            "cutoff_reached": False,
            "records": [],
        }

    step_dt = stride / fps
    duration_s = records[-1]["sec"] + step_dt

    # Plausibility uses the tail-stripped torso area: a long tail stretched to the frame edge
    # right after release doubled the raw silhouette area and delayed t0 by ~1 s in a test recording.
    def _core_area(rec: dict[str, Any]) -> float:
        ta = float(rec.get("torso_area") or 0.0)
        return ta if ta > 0.0 else float(rec.get("area") or 0.0)

    all_mouse_areas = [
        _core_area(r) for r in records
        if r["mouse_present"] and (not r["hand_present"]) and (not r["camera_moved"])
    ]
    hand_free_areas = [
        _core_area(r) for r in records
        if r["mouse_present"] and (not r["hand_present"]) and (not r["camera_moved"]) and (not r["border_entry"])
    ]
    ref_all = float(np.percentile(all_mouse_areas, 75)) if all_mouse_areas else 0.0
    ref_inner = (
        float(np.median(hand_free_areas))
        if len(hand_free_areas) >= max(5, int(0.15 * len(all_mouse_areas)))
        else 0.0
    )
    ref_area = max(ref_inner, 0.85 * ref_all)
    if ref_area <= 0.0:
        fallback_areas = [_core_area(r) for r in records if r["mouse_present"]]
        ref_area = float(np.median(fallback_areas)) if fallback_areas else 0.0

    n_rec = len(records)

    # Debounced hand flag: a real experimenter hand (placement / pickup) is visible for well
    # over 0.2 s, whereas isolated 1-3 frame "hand" hits are glare/fur false positives. A single
    # spurious frame used to terminate the trial early (a test recording: t_end 15.1 s instead of 23.2 s).
    hand_raw = np.array([bool(r["hand_present"]) for r in records], dtype=bool)
    cam_raw = np.array([bool(r["camera_moved"]) for r in records], dtype=bool)
    min_hand_steps = max(1, int(round(0.20 / step_dt)))
    hand_db = np.zeros(n_rec, dtype=bool)
    k = 0
    while k < n_rec:
        if hand_raw[k] or cam_raw[k]:
            m = k
            while m < n_rec and (hand_raw[m] or cam_raw[m]):
                m += 1
            if (m - k) >= min_hand_steps or np.any(cam_raw[k:m]):
                hand_db[k:m] = True
            k = m
        else:
            k += 1

    clean = np.zeros(n_rec, dtype=bool)
    for i, r in enumerate(records):
        # Exclude drop-in hand+mouse shadows/blobs (>1.85x ref_area) while keeping
        # mid-trial tube climbing (border_entry) inside the active trial.
        clean[i] = (
            r["mouse_present"]
            and (not hand_db[i])
            and (not r["camera_moved"])
            and (0.35 * ref_area <= _core_area(r) <= 1.85 * ref_area)
        )

    # Bridge brief internal mid-trial blips (<= 0.45s) where the mouse silhouette is lost
    # without a (debounced) hand or camera shift.
    max_bridge = max(1, int(round(0.45 / step_dt)))
    i = 0
    while i < n_rec:
        if not clean[i]:
            j = i
            while j < n_rec and (not clean[j]) and (j - i) <= max_bridge:
                if hand_db[j] or records[j]["camera_moved"]:
                    break
                j += 1
            if i > 0 and j < n_rec and clean[i - 1] and clean[j] and (j - i) <= max_bridge:
                clean[i:j] = True
            i = max(i + 1, j)
        else:
            i += 1

    # Bridge longer mid-trial stretches where the mouse stays visible and no hand/camera event
    # happens but its silhouette area is out of the nominal band (rearing against the wall,
    # tail fully extended, stretched posture under the glare). The animal is still on the plate.
    i = 0
    while i < n_rec:
        if not clean[i]:
            j = i
            ok_gap = True
            while j < n_rec and not clean[j]:
                if hand_db[j] or records[j]["camera_moved"] or (not records[j]["mouse_present"]):
                    ok_gap = False
                j += 1
            if ok_gap and i > 0 and j < n_rec and clean[i - 1] and clean[j]:
                clean[i:j] = True
            i = max(i + 1, j)
        else:
            i += 1

    # Find longest contiguous active trial segment
    segments: list[tuple[int, int]] = []
    in_seg = False
    seg_s = 0
    for idx_c in range(n_rec):
        if clean[idx_c] and not in_seg:
            seg_s = idx_c
            in_seg = True
        elif (not clean[idx_c]) and in_seg:
            segments.append((seg_s, idx_c - 1))
            in_seg = False
    if in_seg:
        segments.append((seg_s, n_rec - 1))

    if segments:
        def _seg_score(ab: tuple[int, int]) -> float:
            a, b = ab
            med_ar = float(np.median([_core_area(records[k]) for k in range(a, b + 1)]))
            return float(b - a + 1) * math.sqrt(max(1.0, med_ar))

        substantial = [
            ab for ab in segments
            if float(np.median([_core_area(records[k]) for k in range(ab[0], ab[1] + 1)])) >= 0.35 * ref_area
        ]
        best_seg = max(substantial or segments, key=_seg_score)
        t0_rec_i, end_rec_i = best_seg
    else:
        first_m = next(
            (k for k, r in enumerate(records) if r["mouse_present"] and not r["hand_present"] and _core_area(r) >= 0.35 * ref_area),
            next((k for k, r in enumerate(records) if r["mouse_present"] and not r["hand_present"]), 0),
        )
        t0_rec_i, end_rec_i = first_m, n_rec - 1

    # Trim leading drop-in / border_entry frames at the start of the selected segment
    seg_start_sec = float(records[t0_rec_i]["sec"])
    max_trim_steps = max(1, int(round(0.45 * (end_rec_i - t0_rec_i))))
    trim_end = min(end_rec_i - 1, t0_rec_i + max_trim_steps)
    init_win_end = min(trim_end, t0_rec_i + max(1, int(round(1.50 / step_dt))))
    # Only border hits that look like a real drop-in (hand nearby or an oversized hand+mouse
    # blob) delay t0; a tail tip brushing the frame edge after release must not (a test recording: +0.9 s).
    near_hand_steps = max(1, int(round(0.35 / step_dt)))

    def _dropin_border(k_i: int) -> bool:
        if not records[k_i]["border_entry"]:
            return False
        if _core_area(records[k_i]) > 1.30 * ref_area:
            return True
        lo_h = max(0, k_i - near_hand_steps)
        hi_h = min(n_rec, k_i + near_hand_steps + 1)
        return bool(np.any(hand_db[lo_h:hi_h]))

    last_init_border = -1
    for k in range(t0_rec_i, init_win_end + 1):
        if _dropin_border(k):
            last_init_border = k
    if last_init_border >= t0_rec_i and last_init_border + 1 <= trim_end:
        t0_rec_i = last_init_border + 1
    while t0_rec_i < trim_end and _dropin_border(t0_rec_i) and (float(records[t0_rec_i]["sec"]) - seg_start_sec) <= 3.5:
        t0_rec_i += 1

    # Nudge past immediate drop-in / hand-release transient if preceded by hand/border entry
    nudge_steps = int(round(0.15 / step_dt))
    if t0_rec_i > 0 and t0_rec_i + nudge_steps < end_rec_i:
        if any(records[j]["hand_present"] or records[j]["border_entry"] for j in range(max(0, t0_rec_i - 4), t0_rec_i)):
            t0_rec_i += nudge_steps

    t0_frame = int(records[t0_rec_i]["frame_idx"])
    t0_sec = float(records[t0_rec_i]["sec"])

    seg_end_sec = float(records[end_rec_i]["sec"]) + step_dt
    target_cutoff_sec = t0_sec + float(cutoff_sec)

    if seg_end_sec >= target_cutoff_sec - 0.15 and duration_s >= target_cutoff_sec - 0.15:
        t_end_sec = min(duration_s, target_cutoff_sec)
        cutoff_reached = True
    else:
        t_end_sec = min(duration_s, seg_end_sec)
        cutoff_reached = False

    t_end_frame = int(round(t_end_sec * fps))
    return {
        "fps": fps,
        "fps_source": fps_source,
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


_GAMMA_065_LUT = np.array([min(255, int(round(((i / 255.0) ** 0.65) * 255.0))) for i in range(256)], dtype=np.uint8)
_GAMMA_080_LUT = np.array([min(255, int(round(((i / 255.0) ** 0.80) * 255.0))) for i in range(256)], dtype=np.uint8)


def _enhance_frame_for_dlc(frame_bgr: np.ndarray, clahe: Any) -> np.ndarray:
    """Applies gamma=0.65 + mild LAB CLAHE to reveal dark-on-black mouse features for DLC."""
    gamma_bgr = cv2.LUT(frame_bgr, _GAMMA_065_LUT)
    lab = cv2.cvtColor(gamma_bgr, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    enhanced_bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)


def _composite_mouse_on_light_bg(
    frame_bgr: np.ndarray,
    contour_pts: np.ndarray,
    bg_val: int = 215,
) -> np.ndarray:
    """
    Isolates the OpenCV-segmented mouse silhouette (with gamma=0.80 interior enhancement)
    onto a clean light-gray background so dark plate glare/walls do not confuse DLC TopView.
    """
    h, w = frame_bgr.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    pts = np.asarray(contour_pts, dtype=np.int32)
    cv2.fillPoly(mask, [pts], 255)
    alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (7, 7), 1.5)[:, :, None]
    fr_g = cv2.LUT(frame_bgr, _GAMMA_080_LUT).astype(np.float32)
    comp_bgr = np.clip(fr_g * alpha + float(bg_val) * (1.0 - alpha), 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(comp_bgr, cv2.COLOR_BGR2RGB)


def _sanitize_dlc_keypoints(kps: Optional[np.ndarray], est_bl: float = 220.0) -> Optional[np.ndarray]:
    """
    Removes isolated 1-frame nose<->tail 180-deg flips and applies 3-frame median smoothing
    to confident keypoints so downstream posture metrics stay stable.
    """
    if kps is None or kps.ndim != 3 or len(kps) < 3:
        return kps
    out = kps.copy()
    n = len(out)
    n_idx = BP_IDX["nose"]
    tb_idx = BP_IDX["tail_base"]
    flip_ids = [
        BP_IDX[nm] for nm in ("nose", "head_midpoint", "left_ear", "right_ear", "neck", "tail_base")
        if nm in BP_IDX
    ]

    # Estimate median nose->tail distance from confident frames
    dists = []
    for i in range(n):
        if out[i, n_idx, 2] >= 0.30 and out[i, tb_idx, 2] >= 0.30:
            dists.append(float(math.hypot(out[i, n_idx, 0] - out[i, tb_idx, 0], out[i, n_idx, 1] - out[i, tb_idx, 1])))
    ref_bl = float(np.percentile(dists, 75)) if dists else est_bl
    ref_bl = max(40.0, ref_bl)

    for i in range(1, n - 1):
        if out[i, n_idx, 2] < 0.20 or out[i - 1, n_idx, 2] < 0.30 or out[i - 1, tb_idx, 2] < 0.30:
            continue
        nx, ny = float(out[i, n_idx, 0]), float(out[i, n_idx, 1])
        pnx, pny = float(out[i - 1, n_idx, 0]), float(out[i - 1, n_idx, 1])
        ptx, pty = float(out[i - 1, tb_idx, 0]), float(out[i - 1, tb_idx, 1])
        d_nose = math.hypot(nx - pnx, ny - pny)
        d_prev_tail = math.hypot(nx - ptx, ny - pty)
        if d_nose > 0.65 * ref_bl and d_prev_tail < 0.45 * ref_bl:
            for j in flip_ids:
                if j < out.shape[1]:
                    out[i, j, 2] = 0.0

    # 3-frame rolling median on confident keypoints
    smoothed = out.copy()
    for bp_i in range(out.shape[1]):
        for i in range(1, n - 1):
            if out[i, bp_i, 2] < 0.25:
                continue
            pts = [
                out[k, bp_i, :2]
                for k in (i - 1, i, i + 1)
                if out[k, bp_i, 2] >= 0.25 and out[k, bp_i, 0] >= 0 and out[k, bp_i, 1] >= 0
            ]
            if len(pts) >= 2:
                med = np.median(np.stack(pts, axis=0), axis=0)
                smoothed[i, bp_i, 0] = float(med[0])
                smoothed[i, bp_i, 1] = float(med[1])
    return smoothed


def run_dlc_topview_on_frames(
    frames_bgr: list[np.ndarray],
    bboxes_xywh: list[tuple[int, int, int, int]],
    model_name: str = DEFAULT_DLC_MODEL,
    log_cb: Optional[Callable[[str], None]] = None,
    contour_pts_list: Optional[list[Optional[np.ndarray]]] = None,
) -> tuple[Optional[np.ndarray], list[str], str]:
    """
    Runs DeepLabCut SuperAnimal-TopViewMouse pose estimation on OpenCV-isolated RGB frames
    composited onto a clean light-gray background (or CLAHE fallback) with tail-stripped bboxes.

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
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            inputs = []
            c_pts_seq = contour_pts_list if contour_pts_list is not None else [None] * len(frames_bgr)
            for fr, (bx, by, bw, bh), c_pts in zip(frames_bgr, bboxes_xywh, c_pts_seq, strict=False):
                pad = max(34, int(round(0.32 * max(bw, bh))))
                x1 = max(0, bx - pad)
                y1 = max(0, by - pad)
                w_box = min(fw - x1, bw + 2 * pad)
                h_box = min(fh - y1, bh + 2 * pad)
                if c_pts is not None and len(c_pts) >= 3:
                    rgb = _composite_mouse_on_light_bg(fr, c_pts)
                else:
                    rgb = _enhance_frame_for_dlc(fr, clahe)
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

    kps = _sanitize_dlc_keypoints(kps)
    return kps, bodyparts, f"DLC SuperAnimal TopView ({model_name})"


def _get_sam_model(model_name: str = DEFAULT_SAM_MODEL) -> tuple[Optional[Any], str]:
    """Lazily loads and caches a promptable Ultralytics SAM segmentation model on MPS/CUDA/CPU."""
    key = str(model_name)
    if key in _SAM_MODEL_CACHE:
        return _SAM_MODEL_CACHE[key]
    try:
        import torch
        from ultralytics import SAM

        dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        if "YOLO_CONFIG_DIR" not in os.environ:
            os.environ["YOLO_CONFIG_DIR"] = "/tmp/ultralytics_cfg"
        tmp_w = os.path.join("/tmp/sam_weights", key)
        cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "mouseanalyzer", "sam")
        cache_w = os.path.join(cache_dir, key)
        if os.path.isfile(tmp_w):
            weight_path = tmp_w
        else:
            os.makedirs(cache_dir, exist_ok=True)
            weight_path = cache_w
        model = SAM(weight_path)
        _SAM_MODEL_CACHE[key] = (model, dev)
        return model, dev
    except Exception:
        return None, "cpu"


def refine_records_with_sam(
    frames_bgr: list[np.ndarray],
    records: list[dict[str, Any]],
    plate_info: dict[str, Any],
    model_name: str = DEFAULT_SAM_MODEL,
    log_cb: Optional[Callable[[str], None]] = None,
    _model_override: Optional[tuple[Any, str]] = None,
) -> list[dict[str, Any]]:
    """
    Refines per-frame OpenCV mouse masks using promptable SAM segmentation prompted by
    the OpenCV bounding box and centroid, stripping shadow halos and glare artifacts.
    Falls back cleanly to original records if SAM is unavailable.
    """
    if not frames_bgr or not records:
        return records

    if _model_override is not None:
        model, dev = _model_override
    else:
        with _SAM_LOCK:
            model, dev = _get_sam_model(model_name=model_name)

    if model is None:
        if log_cb:
            log_cb("⚠ [Hotpad SAM] Modell nem elérhető — marad az OpenCV hiszterézis maszk.")
        return records

    refined: list[dict[str, Any]] = []
    n_updated = 0
    for fr, r in zip(frames_bgr, records, strict=False):
        if (not r.get("mouse_present")) or (r.get("bbox") is None) or (r.get("centroid") is None):
            refined.append(r)
            continue
        h, w = fr.shape[:2]
        bx, by, bw, bh = r["bbox"]
        cx, cy = r["centroid"]
        pad = max(64, int(round(0.35 * max(bw, bh))))
        x1, y1 = max(0, int(bx) - pad), max(0, int(by) - pad)
        x2, y2 = min(w, int(bx + bw) + pad), min(h, int(by + bh) + pad)
        crop = fr[y1:y2, x1:x2]
        if crop.size == 0:
            refined.append(r)
            continue

        try:
            res = model.predict(
                crop,
                bboxes=[[bx - x1, by - y1, bx + bw - x1, by + bh - y1]],
                points=[[cx - x1, cy - y1]],
                labels=[1],
                verbose=False,
                device=dev,
            )
        except Exception:
            refined.append(r)
            continue

        if not res or getattr(res[0], "masks", None) is None or res[0].masks is None or len(res[0].masks.data) == 0:
            refined.append(r)
            continue

        m_raw = res[0].masks.data[0]
        if hasattr(m_raw, "detach"):
            m_arr = m_raw.detach().cpu().numpy()
        else:
            m_arr = np.asarray(m_raw)
        ch, cw = crop.shape[:2]
        m_crop = m_arr > 0.5
        if m_crop.shape != (ch, cw):
            m_crop = cv2.resize(m_crop.astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST) > 0

        sam_u8 = m_crop.astype(np.uint8) * 255
        sam_u8 = cv2.morphologyEx(sam_u8, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        cnts, _ = cv2.findContours(sam_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            refined.append(r)
            continue

        best_crop_cnt = max(cnts, key=cv2.contourArea)
        best_full_cnt = best_crop_cnt + np.array([[[x1, y1]]], dtype=best_crop_cnt.dtype)
        sam_area = float(cv2.contourArea(best_full_cnt))
        ocv_area = max(1.0, float(r.get("area") or 1.0))

        if not (0.38 * ocv_area <= sam_area <= 1.35 * ocv_area):
            refined.append(r)
            continue

        # Overlap check against original OpenCV contour inside ROI crop
        sam_mask_crop = np.zeros((ch, cw), dtype=np.uint8)
        cv2.drawContours(sam_mask_crop, [best_crop_cnt], -1, 255, thickness=-1)
        c_pts = r.get("contour_pts")
        if c_pts is not None and len(c_pts) >= 3:
            ocv_mask_crop = np.zeros((ch, cw), dtype=np.uint8)
            shifted_pts = np.asarray(c_pts, dtype=np.int32) - np.array([[x1, y1]], dtype=np.int32)
            cv2.fillPoly(ocv_mask_crop, [shifted_pts], 255)
            inter = float(np.count_nonzero((sam_mask_crop > 0) & (ocv_mask_crop > 0)))
            if inter < 0.50 * min(sam_area, ocv_area):
                refined.append(r)
                continue

        geom = _extract_mask_geometry(fr, best_full_cnt, plate_info)
        new_r = dict(r)
        new_r.update(geom)
        refined.append(new_r)
        n_updated += 1

    if log_cb and n_updated > 0:
        log_cb(f"✂️ [Hotpad SAM] Finomított maszk: {n_updated}/{len(records)} képkocka ({model_name})")
    return refined


_LK_CORE_BODYPARTS = (
    "nose", "head_midpoint", "left_ear", "right_ear", "neck",
    "left_shoulder", "right_shoulder", "mouse_center", "mid_back",
    "left_hip", "right_hip", "mid_backend2", "tail_base",
)


def _step_lk_point(
    prev_gray: np.ndarray,
    next_gray: np.ndarray,
    pt: tuple[float, float],
    max_fb_err: float = 6.0,
) -> Optional[tuple[float, float]]:
    """Tracks one 2D keypoint with forward-backward Lucas-Kanade optical flow gating."""
    lk_kw = {"winSize": (25, 25), "maxLevel": 3, "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03)}
    p0 = np.array([[[float(pt[0]), float(pt[1])]]], dtype=np.float32)
    p1, st1, _ = cv2.calcOpticalFlowPyrLK(prev_gray, next_gray, p0, None, **lk_kw)
    if p1 is None or st1 is None or int(st1[0, 0]) != 1:
        return None
    p0_back, st2, _ = cv2.calcOpticalFlowPyrLK(next_gray, prev_gray, p1, None, **lk_kw)
    if p0_back is None or st2 is None or int(st2[0, 0]) != 1:
        return None
    fb_err = float(math.hypot(float(p0_back[0, 0, 0] - pt[0]), float(p0_back[0, 0, 1] - pt[1])))
    if fb_err > max_fb_err:
        return None
    nx, ny = float(p1[0, 0, 0]), float(p1[0, 0, 1])
    h, w = next_gray.shape[:2]
    if nx < 0 or ny < 0 or nx >= w or ny >= h:
        return None
    return (nx, ny)


def _refine_skeleton_anatomical_flow(
    kps: Optional[np.ndarray],
    frames_bgr: list[np.ndarray],
    records: list[dict[str, Any]],
) -> Optional[np.ndarray]:
    """
    Applies anatomical plausibility filtering (body-box bounds, ear spread, neck-nose order,
    elongated OpenCV axis consistency, stationary spike suppression) followed by bidirectional
    Lucas-Kanade optical flow gap repair and confidence-weighted 3-frame smoothing.
    """
    if kps is None or kps.ndim != 3 or len(kps) == 0:
        return kps
    out = kps.copy()
    n = len(out)
    n_idx = BP_IDX["nose"]
    hm_idx = BP_IDX["head_midpoint"]
    nk_idx = BP_IDX["neck"]
    mb_idx = BP_IDX["mid_back"]
    le_idx = BP_IDX["left_ear"]
    re_idx = BP_IDX["right_ear"]
    tb_idx = BP_IDX["tail_base"]

    # Estimate baseline nose-tail length & inter-ear width
    bls, eds = [], []
    for i in range(n):
        if out[i, n_idx, 2] >= 0.30 and out[i, tb_idx, 2] >= 0.30:
            bls.append(float(math.hypot(out[i, n_idx, 0] - out[i, tb_idx, 0], out[i, n_idx, 1] - out[i, tb_idx, 1])))
        if out[i, le_idx, 2] >= 0.30 and out[i, re_idx, 2] >= 0.30:
            eds.append(float(math.hypot(out[i, le_idx, 0] - out[i, re_idx, 0], out[i, le_idx, 1] - out[i, re_idx, 1])))
    ref_bl = max(50.0, float(np.percentile(bls, 75)) if bls else 180.0)
    ref_ed = max(12.0, float(np.median(eds)) if eds else 36.0)

    core_indices = [BP_IDX[nm] for nm in _LK_CORE_BODYPARTS if nm in BP_IDX and BP_IDX[nm] < out.shape[1]]

    # 1. Anatomical plausibility filtering
    bbox_margin = max(28.0, 0.14 * ref_bl)
    for i in range(n):
        rec = records[i] if i < len(records) else {}
        bb = rec.get("bbox")
        if bb is not None:
            bx, by, bw, bh = bb
            for bp_i in core_indices:
                if out[i, bp_i, 2] >= 0.25:
                    px, py = float(out[i, bp_i, 0]), float(out[i, bp_i, 1])
                    if px < bx - bbox_margin or px > bx + bw + bbox_margin or py < by - bbox_margin or py > by + bh + bbox_margin:
                        out[i, bp_i, 2] = 0.0

        # Outlier ear spread rejection
        if out[i, le_idx, 2] >= 0.25 and out[i, re_idx, 2] >= 0.25:
            ed = math.hypot(float(out[i, le_idx, 0] - out[i, re_idx, 0]), float(out[i, le_idx, 1] - out[i, re_idx, 1]))
            if ed > max(70.0, 2.2 * ref_ed):
                ref_p = None
                for cand in (hm_idx, nk_idx, n_idx, mb_idx):
                    if out[i, cand, 2] >= 0.25:
                        ref_p = out[i, cand, :2]
                        break
                if ref_p is not None:
                    dle = math.hypot(float(out[i, le_idx, 0] - ref_p[0]), float(out[i, le_idx, 1] - ref_p[1]))
                    dre = math.hypot(float(out[i, re_idx, 0] - ref_p[0]), float(out[i, re_idx, 1] - ref_p[1]))
                    out[i, le_idx if dle > dre else re_idx, 2] = 0.0

        # Head inverted behind neck along tail_base -> neck axis
        if out[i, n_idx, 2] >= 0.25 and out[i, nk_idx, 2] >= 0.25 and out[i, tb_idx, 2] >= 0.25:
            vx = float(out[i, nk_idx, 0] - out[i, tb_idx, 0])
            vy = float(out[i, nk_idx, 1] - out[i, tb_idx, 1])
            vn2 = vx * vx + vy * vy
            if vn2 > 400.0:
                dx = float(out[i, n_idx, 0] - out[i, nk_idx, 0])
                dy = float(out[i, n_idx, 1] - out[i, nk_idx, 1])
                if (dx * vx + dy * vy) < -0.25 * vn2:
                    out[i, n_idx, 2] = 0.0

        # Elongated body consistency against OpenCV tail_base_ocv -> head_tip_ocv axis
        t_asp = float(rec.get("torso_aspect") or 1.0)
        tb_ocv = rec.get("tail_base_ocv")
        ht_ocv = rec.get("head_tip_ocv")
        if t_asp >= 1.40 and tb_ocv is not None and ht_ocv is not None:
            ovx, ovy = float(ht_ocv[0] - tb_ocv[0]), float(ht_ocv[1] - tb_ocv[1])
            no = math.hypot(ovx, ovy)
            if no > 0.55 * ref_bl and out[i, n_idx, 2] >= 0.25:
                if out[i, tb_idx, 2] >= 0.25:
                    dvx = float(out[i, n_idx, 0] - out[i, tb_idx, 0])
                    dvy = float(out[i, n_idx, 1] - out[i, tb_idx, 1])
                    nd = math.hypot(dvx, dvy)
                    if nd > 20.0 and ((ovx * dvx + ovy * dvy) / (no * nd)) < -0.35:
                        for j in (n_idx, hm_idx, le_idx, re_idx, nk_idx, tb_idx):
                            out[i, j, 2] = 0.0
                if t_asp >= 1.45 and out[i, n_idx, 2] >= 0.25 and out[i, hm_idx, 2] < 0.25:
                    d_tb = math.hypot(float(out[i, n_idx, 0] - tb_ocv[0]), float(out[i, n_idx, 1] - tb_ocv[1]))
                    d_ht = math.hypot(float(out[i, n_idx, 0] - ht_ocv[0]), float(out[i, n_idx, 1] - ht_ocv[1]))
                    if d_tb < 0.72 * d_ht:
                        out[i, n_idx, 2] = 0.0

    # Isolated 1-step jump suppression when centroid stays steady
    for i in range(1, n - 1):
        c0 = records[i - 1].get("centroid") if i - 1 < len(records) else None
        c1 = records[i].get("centroid") if i < len(records) else None
        c2 = records[i + 1].get("centroid") if i + 1 < len(records) else None
        if c0 is not None and c1 is not None and c2 is not None:
            dc = max(math.hypot(c1[0] - c0[0], c1[1] - c0[1]), math.hypot(c2[0] - c1[0], c2[1] - c1[1]))
            if dc > 0.15 * ref_bl:
                continue
        for bp_i in core_indices:
            if out[i, bp_i, 2] >= 0.25 and out[i - 1, bp_i, 2] >= 0.25 and out[i + 1, bp_i, 2] >= 0.25:
                d_prev = math.hypot(float(out[i, bp_i, 0] - out[i - 1, bp_i, 0]), float(out[i, bp_i, 1] - out[i - 1, bp_i, 1]))
                d_next = math.hypot(float(out[i, bp_i, 0] - out[i + 1, bp_i, 0]), float(out[i, bp_i, 1] - out[i + 1, bp_i, 1]))
                d_pn = math.hypot(float(out[i + 1, bp_i, 0] - out[i - 1, bp_i, 0]), float(out[i + 1, bp_i, 1] - out[i - 1, bp_i, 1]))
                if d_prev > max(65.0, 0.35 * ref_bl) and d_next > max(65.0, 0.35 * ref_bl) and d_pn < 0.25 * ref_bl:
                    out[i, bp_i, 2] = 0.0

    # 2. Bidirectional Lucas-Kanade optical flow gap repair
    if frames_bgr and len(frames_bgr) == n and n >= 3:
        grays = _LazyGrayList(frames_bgr)
        for bp_i in core_indices:
            valid = (out[:, bp_i, 2] >= 0.25) & (out[:, bp_i, 0] >= 0) & (out[:, bp_i, 1] >= 0)
            i = 0
            while i < n:
                if valid[i]:
                    i += 1
                    continue
                s = i
                while i < n and not valid[i]:
                    i += 1
                e = i - 1
                gap_len = e - s + 1
                if gap_len > 12:
                    continue
                left_ok = (s - 1) >= 0 and valid[s - 1]
                right_ok = (e + 1) < n and valid[e + 1]
                if not (left_ok or right_ok):
                    continue

                fwd_pts: dict[int, tuple[float, float]] = {}
                if left_ok:
                    cur = (float(out[s - 1, bp_i, 0]), float(out[s - 1, bp_i, 1]))
                    for t in range(s, e + 1):
                        nxt = _step_lk_point(grays[t - 1], grays[t], cur)
                        if nxt is None:
                            break
                        bb_t = records[t].get("bbox") if t < len(records) else None
                        if bb_t is not None:
                            bx, by, bw, bh = bb_t
                            if nxt[0] < bx - bbox_margin or nxt[0] > bx + bw + bbox_margin or nxt[1] < by - bbox_margin or nxt[1] > by + bh + bbox_margin:
                                break
                        fwd_pts[t] = nxt
                        cur = nxt

                bwd_pts: dict[int, tuple[float, float]] = {}
                if right_ok:
                    cur = (float(out[e + 1, bp_i, 0]), float(out[e + 1, bp_i, 1]))
                    for t in range(e, s - 1, -1):
                        prv = _step_lk_point(grays[t + 1], grays[t], cur)
                        if prv is None:
                            break
                        bb_t = records[t].get("bbox") if t < len(records) else None
                        if bb_t is not None:
                            bx, by, bw, bh = bb_t
                            if prv[0] < bx - bbox_margin or prv[0] > bx + bw + bbox_margin or prv[1] < by - bbox_margin or prv[1] > by + bh + bbox_margin:
                                break
                        bwd_pts[t] = prv
                        cur = prv

                for t in range(s, e + 1):
                    fp = fwd_pts.get(t)
                    bp_pt = bwd_pts.get(t)
                    if fp is not None and bp_pt is not None:
                        d_fb = math.hypot(fp[0] - bp_pt[0], fp[1] - bp_pt[1])
                        if d_fb < max(35.0, 0.22 * ref_bl):
                            alpha = float(t - (s - 1)) / float((e + 1) - (s - 1))
                            out[t, bp_i, 0] = float((1.0 - alpha) * fp[0] + alpha * bp_pt[0])
                            out[t, bp_i, 1] = float((1.0 - alpha) * fp[1] + alpha * bp_pt[1])
                            out[t, bp_i, 2] = 0.45
                            continue
                    if fp is not None and (left_ok and not right_ok and gap_len <= 5):
                        out[t, bp_i, 0], out[t, bp_i, 1], out[t, bp_i, 2] = float(fp[0]), float(fp[1]), 0.38
                    elif bp_pt is not None and (right_ok and not left_ok and gap_len <= 5):
                        out[t, bp_i, 0], out[t, bp_i, 1], out[t, bp_i, 2] = float(bp_pt[0]), float(bp_pt[1]), 0.38
                    elif fp is not None or bp_pt is not None:
                        chosen = fp if fp is not None else bp_pt
                        out[t, bp_i, 0], out[t, bp_i, 1], out[t, bp_i, 2] = float(chosen[0]), float(chosen[1]), 0.40
                    elif left_ok and right_ok and gap_len <= 3:
                        alpha = float(t - (s - 1)) / float((e + 1) - (s - 1))
                        out[t, bp_i, 0] = float((1.0 - alpha) * out[s - 1, bp_i, 0] + alpha * out[e + 1, bp_i, 0])
                        out[t, bp_i, 1] = float((1.0 - alpha) * out[s - 1, bp_i, 1] + alpha * out[e + 1, bp_i, 1])
                        out[t, bp_i, 2] = 0.32

    # 3. Confidence-weighted 3-frame temporal smoothing
    smoothed = out.copy()
    max_step = 0.30 * ref_bl
    weights = (( -1, 0.25), (0, 0.50), (1, 0.25))
    for bp_i in range(out.shape[1]):
        for i in range(1, n - 1):
            if out[i, bp_i, 2] < 0.25:
                continue
            cx_i, cy_i = float(out[i, bp_i, 0]), float(out[i, bp_i, 1])
            w_sum = 0.0
            sx = 0.0
            sy = 0.0
            for off, wt in weights:
                k = i + off
                conf_k = float(out[k, bp_i, 2])
                if conf_k < 0.25 or out[k, bp_i, 0] < 0 or out[k, bp_i, 1] < 0:
                    continue
                px_k, py_k = float(out[k, bp_i, 0]), float(out[k, bp_i, 1])
                if math.hypot(px_k - cx_i, py_k - cy_i) > max_step:
                    continue
                wk = wt * conf_k
                sx += wk * px_k
                sy += wk * py_k
                w_sum += wk
            if w_sum > 0:
                smoothed[i, bp_i, 0] = float(sx / w_sum)
                smoothed[i, bp_i, 1] = float(sy / w_sum)
    return smoothed


def _resolve_hotpad_asset(filenames: tuple[str, ...], explicit_path: Optional[str] = None) -> Optional[str]:
    """Resolves a Hotpad asset checking explicit path, user cache, frozen _MEIPASS, and repo assets."""
    if explicit_path:
        cand = os.path.abspath(os.path.expanduser(explicit_path))
        if os.path.isfile(cand):
            return cand
    repo_dir = os.path.dirname(os.path.abspath(__file__))
    meipass_dir = getattr(sys, "_MEIPASS", None)
    roots = [
        os.path.expanduser(os.path.join("~", ".cache", "mouseanalyzer")),
        os.path.join(meipass_dir, "assets") if meipass_dir else "",
        os.path.join(repo_dir, "assets"),
    ]
    for root in roots:
        if not root:
            continue
        for fname in filenames:
            cand = os.path.join(root, fname)
            if os.path.isfile(cand):
                return cand
    return None


def find_hotpad_yolo_model(model_path: Optional[str] = None) -> Optional[str]:
    """Resolves custom-trained 8-keypoint Hotpad YOLO-Pose weights if installed."""
    return _resolve_hotpad_asset((DEFAULT_HOTPAD_YOLO_MODEL,), explicit_path=model_path)


def map_yolo8_to_hotpad_kps(kps8: np.ndarray) -> np.ndarray:
    """
    Maps custom (N, 8, 3) Hotpad YOLO-Pose predictions into the standard
    (N, len(HOTPAD_BODYPARTS), 3) array without inventing fake shoulders.
    """
    arr = np.asarray(kps8, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[1] < len(HOTPAD_YOLO_KEYPOINTS):
        return np.zeros((0, len(HOTPAD_BODYPARTS), 3), dtype=np.float32)

    n = arr.shape[0]
    out = np.zeros((n, len(HOTPAD_BODYPARTS), 3), dtype=np.float32)
    for src_i, name in enumerate(HOTPAD_YOLO_KEYPOINTS):
        out[:, BP_IDX[name], :] = arr[:, src_i, :3]

    i_nose = BP_IDX["nose"]
    i_le = BP_IDX["left_ear"]
    i_re = BP_IDX["right_ear"]
    i_nk = BP_IDX["neck"]
    i_hm = BP_IDX["head_midpoint"]
    i_mb = BP_IDX["mid_back"]
    i_mc = BP_IDX["mouse_center"]
    i_mbd = BP_IDX["mid_backend"]
    i_mbd2 = BP_IDX["mid_backend2"]
    i_tb = BP_IDX["tail_base"]

    for i in range(n):
        le = out[i, i_le]
        re = out[i, i_re]
        nose = out[i, i_nose]
        neck = out[i, i_nk]
        if le[2] >= 0.25 and re[2] >= 0.25:
            out[i, i_hm, 0] = float(0.5 * (le[0] + re[0]))
            out[i, i_hm, 1] = float(0.5 * (le[1] + re[1]))
            out[i, i_hm, 2] = float(min(le[2], re[2]))
        elif nose[2] >= 0.25 and neck[2] >= 0.25:
            out[i, i_hm, 0] = float(0.55 * nose[0] + 0.45 * neck[0])
            out[i, i_hm, 1] = float(0.55 * nose[1] + 0.45 * neck[1])
            out[i, i_hm, 2] = float(0.85 * min(nose[2], neck[2]))

        mb = out[i, i_mb]
        tb = out[i, i_tb]
        if mb[2] > 0.0:
            out[i, i_mc] = mb
        if mb[2] >= 0.25 and tb[2] >= 0.25:
            c_seg = float(0.90 * min(mb[2], tb[2]))
            out[i, i_mbd] = [float(0.67 * mb[0] + 0.33 * tb[0]), float(0.67 * mb[1] + 0.33 * tb[1]), c_seg]
            out[i, i_mbd2] = [float(0.33 * mb[0] + 0.67 * tb[0]), float(0.33 * mb[1] + 0.67 * tb[1]), c_seg]
    return out


def _get_yolo_pose_model(model_path: str) -> tuple[Any, str]:
    with _YOLO_POSE_LOCK:
        cached = _YOLO_POSE_CACHE.get(model_path)
        if cached is not None:
            return cached
        import torch
        from ultralytics import YOLO

        dev = "mps" if torch.backends.mps.is_available() else ("cuda:0" if torch.cuda.is_available() else "cpu")
        model = YOLO(model_path)
        _YOLO_POSE_CACHE[model_path] = (model, dev)
        return model, dev


def compute_hotpad_pose_crop(
    frame: np.ndarray,
    bbox_xywh: Optional[tuple[float, float, float, float]],
    pad_scale: float = 2.2,
    min_side: int = 240,
) -> tuple[np.ndarray, tuple[int, int]]:
    """
    Extracts a square mouse-centered crop (exact side x side) plus (rx1, ry1) origin so
    predictions in crop coordinates map back identically via (full_x, full_y) = (cx + rx1, cy + ry1).
    """
    h, w = frame.shape[:2]
    if bbox_xywh is None:
        side = max(min(h, w), 1)
        cx, cy = w * 0.5, h * 0.5
    else:
        bx, by, bw, bh = [float(v) for v in bbox_xywh[:4]]
        side = int(round(max(float(min_side), max(bw, bh) * float(pad_scale))))
        cx, cy = bx + 0.5 * bw, by + 0.5 * bh

    rx1 = int(round(cx - 0.5 * side))
    ry1 = int(round(cy - 0.5 * side))
    if side <= w:
        rx1 = max(0, min(w - side, rx1))
    if side <= h:
        ry1 = max(0, min(h - side, ry1))
    rx2 = rx1 + side
    ry2 = ry1 + side

    pad_l = max(0, -rx1)
    pad_t = max(0, -ry1)
    pad_r = max(0, rx2 - w)
    pad_b = max(0, ry2 - h)
    sx1, sy1 = max(0, rx1), max(0, ry1)
    sx2, sy2 = min(w, rx2), min(h, ry2)

    crop = frame[sy1:sy2, sx1:sx2]
    if pad_l or pad_t or pad_r or pad_b:
        crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
    else:
        crop = crop.copy()
    return crop, (rx1, ry1)


def _extract_best_yolo_row(res: Any) -> Optional[np.ndarray]:
    kp_obj = getattr(res, "keypoints", None)
    if kp_obj is None or getattr(kp_obj, "data", None) is None:
        return None
    kd = kp_obj.data
    if hasattr(kd, "detach"):
        kd = kd.detach().cpu().numpy()
    kd = np.asarray(kd, dtype=np.float32)
    if kd.ndim != 3 or kd.shape[0] == 0 or kd.shape[1] < len(HOTPAD_YOLO_KEYPOINTS):
        return None
    best_i = 0
    boxes_obj = getattr(res, "boxes", None)
    if boxes_obj is not None and getattr(boxes_obj, "conf", None) is not None and kd.shape[0] > 1:
        bconf = boxes_obj.conf
        if hasattr(bconf, "detach"):
            bconf = bconf.detach().cpu().numpy()
        bconf = np.asarray(bconf, dtype=np.float32).reshape(-1)
        if bconf.size == kd.shape[0]:
            best_i = int(np.argmax(bconf))
    elif kd.shape[0] > 1:
        best_i = int(np.argmax(np.mean(kd[:, : len(HOTPAD_YOLO_KEYPOINTS), 2], axis=1)))
    return kd[best_i, : len(HOTPAD_YOLO_KEYPOINTS), :3].copy()


def run_yolo_hotpad_pose_on_frames(
    frames_bgr: list[np.ndarray],
    bboxes: Optional[list[Any]] = None,
    plate_bbox: Optional[tuple[int, int, int, int]] = None,
    model_path: Optional[str] = None,
    imgsz: int = 320,
    batch_size: int = 16,
    log_cb: Optional[Callable[[str], None]] = None,
    _model_override: Optional[Any] = None,
) -> tuple[Optional[np.ndarray], list[str], str]:
    """Runs custom-trained 8-keypoint Hotpad YOLO-Pose inference with optional full-plate recovery."""
    if not frames_bgr:
        return None, list(HOTPAD_BODYPARTS), "OpenCV Fallback"

    resolved_path = (model_path or DEFAULT_HOTPAD_YOLO_MODEL) if _model_override is not None else find_hotpad_yolo_model(model_path)
    if resolved_path is None:
        return None, list(HOTPAD_BODYPARTS), "OpenCV Fallback"

    try:
        if _model_override is not None:
            model, dev = _model_override, "cpu"
        else:
            model, dev = _get_yolo_pose_model(resolved_path)
    except Exception as exc:
        if log_cb:
            log_cb(f"⚠️ [Hotpad YOLO-Pose] Betöltési hiba ({exc}); OpenCV fallback.")
        return None, list(HOTPAD_BODYPARTS), "OpenCV Fallback"

    n = len(frames_bgr)
    use_crops = bboxes is not None and len(bboxes) == n

    def _batch_inputs(start: int, stop: int) -> tuple[list[np.ndarray], list[tuple[int, int]]]:
        # Crops are built per batch: materialising all crops up front (up to ~900 px squares
        # for every window frame) needed several GB of RAM on 30 s trials.
        if not use_crops:
            return list(frames_bgr[start:stop]), [(0, 0)] * (stop - start)
        imgs, orgs = [], []
        for k in range(start, stop):
            crop, org = compute_hotpad_pose_crop(frames_bgr[k], bboxes[k], pad_scale=2.2, min_side=240)
            imgs.append(crop)
            orgs.append(org)
        return imgs, orgs

    kps8 = np.zeros((n, len(HOTPAD_YOLO_KEYPOINTS), 3), dtype=np.float32)
    bsize = max(1, int(batch_size))
    try:
        for start in range(0, n, bsize):
            batch_frames, origins = _batch_inputs(start, min(n, start + bsize))
            results = model.predict(batch_frames, imgsz=imgsz, conf=0.10, verbose=False, device=dev)
            for off, res in enumerate(results):
                row = _extract_best_yolo_row(res)
                if row is None:
                    continue
                ox, oy = origins[off]
                if ox or oy:
                    vis = row[:, 2] > 0.0
                    row[vis, 0] += float(ox)
                    row[vis, 1] += float(oy)
                kps8[start + off] = row

        # Full-plate fallback on frames where mouse crop missed (e.g., OpenCV box drifted)
        if use_crops and plate_bbox is not None:
            missed_idxs = [i for i in range(n) if float(np.max(kps8[i, :, 2])) < 0.25]
            if missed_idxs:
                for start in range(0, len(missed_idxs), bsize):
                    fb_imgs: list[np.ndarray] = []
                    fb_orgs: list[tuple[int, int]] = []
                    for i in missed_idxs[start : start + bsize]:
                        c_fb, org_fb = compute_hotpad_pose_crop(frames_bgr[i], plate_bbox, pad_scale=1.15, min_side=320)
                        fb_imgs.append(c_fb)
                        fb_orgs.append(org_fb)
                    res_fb = model.predict(fb_imgs, imgsz=imgsz, conf=0.15, verbose=False, device=dev)
                    for off, res in enumerate(res_fb):
                        row = _extract_best_yolo_row(res)
                        if row is None or float(np.max(row[:, 2])) < 0.25:
                            continue
                        orig_i = missed_idxs[start + off]
                        ox, oy = fb_orgs[off]
                        if ox or oy:
                            vis = row[:, 2] > 0.0
                            row[vis, 0] += float(ox)
                            row[vis, 1] += float(oy)
                        kps8[orig_i] = row
    except Exception as exc:
        if log_cb:
            log_cb(f"⚠️ [Hotpad YOLO-Pose] Futási hiba ({exc}); OpenCV fallback.")
        return None, list(HOTPAD_BODYPARTS), "OpenCV Fallback"

    kps27 = map_yolo8_to_hotpad_kps(kps8)
    engine_name = f"Hotpad YOLO-Pose ({os.path.basename(resolved_path)})"
    if log_cb:
        n_det = int(np.count_nonzero(np.max(kps8[:, :, 2], axis=1) >= 0.25))
        log_cb(f"🦴 [Hotpad YOLO-Pose] Detektálva: {n_det}/{n} képkocka ({os.path.basename(resolved_path)})")
    return kps27, list(HOTPAD_BODYPARTS), engine_name


def _refine_t0_tend_with_yolo(
    win_records: list[dict[str, Any]],
    kps: Optional[np.ndarray],
    t0_sec: float,
    t_end_sec: float,
    cutoff_sec: float,
    cutoff_reached: bool = False,
) -> tuple[float, float, bool]:
    """
    Confirms [t0_sec, t_end_sec] against actual YOLO mouse detections so an empty-plate
    drop-in/post-removal stretch cannot slip into the timed interval.
    """
    if kps is None or len(win_records) < 4 or len(kps) != len(win_records):
        return t0_sec, t_end_sec, False
    secs = np.array([float(r["sec"]) for r in win_records], dtype=np.float64)
    in_win = (secs >= t0_sec - 0.1) & (secs <= t_end_sec + (2.0 if cutoff_reached else 0.1))
    if int(np.count_nonzero(in_win)) < 4:
        return t0_sec, t_end_sec, False

    has_mouse = in_win & (np.max(kps[:, :, 2], axis=1) >= 0.25)
    if int(np.count_nonzero(has_mouse)) < max(3, int(0.15 * np.count_nonzero(in_win))):
        return t0_sec, t_end_sec, False

    dt_est = float(np.median(np.diff(secs))) if len(secs) > 1 else 0.066
    bridge = max(1, int(round(0.80 / max(1e-3, dt_est))))
    bridged = has_mouse.copy()
    n = len(bridged)
    i = 0
    while i < n:
        if not bridged[i]:
            j = i
            while j < n and not bridged[j]:
                j += 1
            if i > 0 and j < n and bridged[i - 1] and bridged[j] and (j - i) <= bridge:
                bridged[i:j] = True
            i = j
        else:
            i += 1

    runs: list[tuple[int, int]] = []
    in_r, rs = False, 0
    for idx_r in range(n):
        if bridged[idx_r] and not in_r:
            rs, in_r = idx_r, True
        elif not bridged[idx_r] and in_r:
            runs.append((rs, idx_r - 1))
            in_r = False
    if in_r:
        runs.append((rs, n - 1))
    if not runs:
        return t0_sec, t_end_sec, False

    a, b = max(runs, key=lambda ab: ab[1] - ab[0] + 1)
    new_t0 = float(secs[a]) if (float(secs[a]) - t0_sec) >= 0.80 else t0_sec
    run_end = float(secs[b]) + dt_est
    new_t_end = run_end if (t_end_sec - run_end) >= 0.80 else t_end_sec
    if cutoff_reached and new_t0 > t0_sec and new_t_end >= t_end_sec - 0.05:
        # t0 moved later while the trial ran to the cutoff: keep the full cutoff window instead
        # of silently shortening it, as far as the mouse stays detected in the analysed window.
        new_t_end = max(new_t_end, min(new_t0 + float(cutoff_sec), run_end))
    new_t_end = min(new_t_end, new_t0 + float(cutoff_sec))
    if new_t_end <= new_t0 + 1.0:
        return t0_sec, t_end_sec, False
    changed = (abs(new_t0 - t0_sec) >= 0.5) or (abs(new_t_end - t_end_sec) >= 0.5)
    return new_t0, new_t_end, changed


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


def _compute_anterior_head_sil_area(
    contour_pts: Optional[np.ndarray],
    neck_pt: np.ndarray,
    u_fwd: np.ndarray,
    margin_back_px: float,
) -> float:
    """
    Rasterizes the mouse contour locally and counts foreground pixels lying strictly anterior
    to the shoulder/neck plane along u_fwd. Shrinks/disappears when paw-licking, grows when rearing.
    """
    if contour_pts is None or len(contour_pts) < 3:
        return float("nan")
    pts = np.asarray(contour_pts, dtype=np.int32)
    x1, y1 = int(pts[:, 0].min()), int(pts[:, 1].min())
    x2, y2 = int(pts[:, 0].max()), int(pts[:, 1].max())
    bw, bh = max(2, x2 - x1 + 1), max(2, y2 - y1 + 1)
    scale = 0.5 if (bw * bh > 25000) else 1.0
    sw = max(4, int(round(bw * scale)))
    sh = max(4, int(round(bh * scale)))

    mask = np.zeros((sh, sw), dtype=np.uint8)
    shifted = np.round((pts - np.array([[x1, y1]])) * scale).astype(np.int32)
    cv2.fillPoly(mask, [shifted], 255)

    ys, xs = np.where(mask > 0)
    if xs.size == 0:
        return 0.0
    gx = xs.astype(np.float64) / scale + float(x1)
    gy = ys.astype(np.float64) / scale + float(y1)
    proj = (gx - float(neck_pt[0])) * float(u_fwd[0]) + (gy - float(neck_pt[1])) * float(u_fwd[1])
    cnt = int(np.count_nonzero(proj >= -abs(margin_back_px)))
    return float(cnt) / (scale * scale)


def extract_hotpad_features(
    records: list[dict[str, Any]],
    kps: Optional[np.ndarray],
    plate_info: dict[str, Any],
    fps: float,
    stride: int = 1,
) -> dict[str, np.ndarray]:
    """
    Extracts smoothed per-frame biomechanical, head-size (rearing), head-disappearance
    (paw licking), and spatial posture features from DeepLabCut top-view keypoints + OpenCV.
    """
    n = len(records)
    dt = max(1e-3, float(stride) / max(1.0, float(fps)))
    wall_dist_map = plate_info["wall_dist_map"]
    mh, mw = wall_dist_map.shape[:2]

    body_len = np.full(n, np.nan, dtype=np.float64)
    ear_dist = np.full(n, np.nan, dtype=np.float64)
    head_tri_size = np.full(n, np.nan, dtype=np.float64)
    nose_protrusion = np.full(n, np.nan, dtype=np.float64)
    head_sil_area = np.full(n, np.nan, dtype=np.float64)
    head_missing_flag = np.zeros(n, dtype=bool)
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
    over_wall_arr = np.array([float(r.get("over_wall_frac") or 0.0) for r in records], dtype=np.float64)
    pink_arr = np.array([float(r.get("pink_paw_score") or 0.0) for r in records], dtype=np.float64)
    bhf_arr = np.array([float(r.get("bright_head_frac") or 0.0) for r in records], dtype=np.float64)
    secs = np.array([float(r["sec"]) for r in records], dtype=np.float64)

    for i, r in enumerate(records):
        kr = kps[i] if (kps is not None and i < len(kps)) else None
        nose_pt = _kp_pt(kr, "nose", min_conf=0.25)
        hm_pt = _kp_pt(kr, "head_midpoint", min_conf=0.30)
        neck_pt = _best_kp_pt(kr, ("neck", "head_midpoint"), min_conf=0.25)
        mid_pt = _best_kp_pt(kr, ("mouse_center", "mid_back", "mid_backend"), min_conf=0.25)
        tail_pt = _best_kp_pt(kr, ("tail_base", "mid_backend3"), min_conf=0.30)
        le = _kp_pt(kr, "left_ear", min_conf=0.28)
        re = _kp_pt(kr, "right_ear", min_conf=0.28)
        ls = _kp_pt(kr, "left_shoulder", min_conf=0.22)
        rs = _kp_pt(kr, "right_shoulder", min_conf=0.22)
        lh = _kp_pt(kr, "left_hip", min_conf=0.25)
        rh = _kp_pt(kr, "right_hip", min_conf=0.25)
        mb2 = _kp_pt(kr, "mid_backend2", min_conf=0.25)

        ear_mid = 0.5 * (le + re) if (le is not None and re is not None) else None
        # Reject nose predictions that collapse backward onto neck/mid_back when head_midpoint/ears stay anterior
        fwd_ref = hm_pt if hm_pt is not None else ear_mid
        if nose_pt is not None and neck_pt is not None and fwd_ref is not None:
            v_fn = fwd_ref - neck_pt
            fn2 = float(np.dot(v_fn, v_fn))
            if fn2 > 36.0 and float(np.dot(nose_pt - neck_pt, v_fn)) < -0.15 * fn2:
                nose_pt = None

        head_pt = nose_pt if nose_pt is not None else (hm_pt if hm_pt is not None else ear_mid)

        ocv_extended = False
        ht_ocv = r.get("head_tip_ocv")
        tb_ocv = r.get("tail_base_ocv")
        if ht_ocv is not None and tb_ocv is not None and torso_aspect_arr[i] >= 1.32:
            d_ocv = float(math.hypot(float(ht_ocv[0]) - float(tb_ocv[0]), float(ht_ocv[1]) - float(tb_ocv[1])))
            if d_ocv >= 0.72 * max(30.0, torso_major_arr[i]):
                ocv_extended = True

        if (
            kr is not None
            and nose_pt is None
            and head_pt is None
            and (le is None or re is None)
            and mid_pt is not None
            and torso_aspect_arr[i] <= 1.42
            and not ocv_extended
        ):
            head_missing_flag[i] = True

        cent = r.get("centroid")
        if cent is not None:
            ocv_cx[i], ocv_cy[i] = float(cent[0]), float(cent[1])
        elif mid_pt is not None:
            ocv_cx[i], ocv_cy[i] = mid_pt[0], mid_pt[1]

        if head_pt is not None:
            hx_arr[i], hy_arr[i] = head_pt[0], head_pt[1]
        elif cent is not None:
            hx_arr[i], hy_arr[i] = float(cent[0]), float(cent[1])

        sh_mid = 0.5 * (ls + rs) if (ls is not None and rs is not None) else neck_pt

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

        # Head triangle size sqrt(area) from (nose/head_midpoint, left_ear, right_ear)
        if le is not None and re is not None and head_pt is not None:
            tri_area = 0.5 * abs(
                (le[0] - head_pt[0]) * (re[1] - head_pt[1]) - (re[0] - head_pt[0]) * (le[1] - head_pt[1])
            )
            if tri_area > 4.0:
                head_tri_size[i] = float(math.sqrt(tri_area))

        # Forward body axis u_fwd (mid_back/tail_base -> neck/shoulder/ear_mid)
        u_fwd = None
        if sh_mid is not None and mid_pt is not None:
            dv = sh_mid - mid_pt
            dn = float(np.linalg.norm(dv))
            if dn > 4.0:
                u_fwd = dv / dn
        elif ear_mid is not None and mid_pt is not None:
            dv = ear_mid - mid_pt
            dn = float(np.linalg.norm(dv))
            if dn > 4.0:
                u_fwd = dv / dn

        if u_fwd is not None and sh_mid is not None:
            if head_pt is not None:
                nose_protrusion[i] = float(np.dot(head_pt - sh_mid, u_fwd))
            c_pts = r.get("contour_pts")
            if c_pts is not None:
                est_m = torso_major_arr[i] if torso_major_arr[i] > 20.0 else 150.0
                head_sil_area[i] = _compute_anterior_head_sil_area(c_pts, sh_mid, u_fwd, margin_back_px=0.05 * est_m)

        ref_pts = [pt for pt in (lh, rh, mb2, tail_pt) if pt is not None]
        if head_pt is not None and ref_pts:
            nose_hip_dist[i] = float(min(np.linalg.norm(head_pt - p) for p in ref_pts))

        if head_pt is not None and mid_pt is not None and tail_pt is not None:
            v1 = mid_pt - tail_pt
            v2 = head_pt - mid_pt
            n1 = float(np.linalg.norm(v1))
            n2 = float(np.linalg.norm(v2))
            if n1 > 4.0 and n2 > 4.0:
                cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
                spine_bend_deg[i] = float(np.degrees(np.arccos(cos_a)))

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

        if head_pt is not None and mid_pt is not None:
            hx_i = int(np.clip(round(head_pt[0]), 1, mw - 2))
            hy_i = int(np.clip(round(head_pt[1]), 1, mh - 2))
            gx = float(wall_dist_map[hy_i, hx_i + 1] - wall_dist_map[hy_i, hx_i - 1])
            gy = float(wall_dist_map[hy_i + 1, hx_i] - wall_dist_map[hy_i - 1, hx_i])
            out_v = np.array([-gx, -gy], dtype=np.float64)
            head_v = head_pt - mid_pt
            no, nh = float(np.linalg.norm(out_v)), float(np.linalg.norm(head_v))
            if no > 1e-4 and nh > 4.0:
                head_outward_cos[i] = float(np.dot(out_v, head_v) / (no * nh))

    body_len_s = _rolling_median_1d(_interp_nan_1d(body_len), win=5)
    ear_dist_s = _rolling_median_1d(_interp_nan_1d(ear_dist), win=5)
    head_tri_s = _rolling_median_1d(_interp_nan_1d(head_tri_size), win=5)
    nose_hip_s = _rolling_median_1d(_interp_nan_1d(nose_hip_dist), win=5)
    spine_bend_s = _rolling_median_1d(_interp_nan_1d(spine_bend_deg), win=5)
    wall_dist_s = _rolling_median_1d(wall_dist, win=3)
    torso_major_valid = np.where(torso_major_arr > 10.0, torso_major_arr, np.nan)
    torso_major_s = _rolling_median_1d(_interp_nan_1d(torso_major_valid), win=5)

    # Self-calibrated baseline from elongated, non-wall-rearing 4-paw frames
    valid_bl = body_len_s[body_len_s > 20.0]
    if valid_bl.size > 0:
        elong_mask = (
            (body_len_s >= np.percentile(valid_bl, 50))
            & (torso_aspect_arr >= 1.35)
            & (over_wall_arr < 0.05)
        )
        if int(np.count_nonzero(elong_mask)) < 3:
            elong_mask = (body_len_s >= np.percentile(valid_bl, 55)) & (torso_aspect_arr >= 1.30)
        baseline_bl = float(np.percentile(body_len_s[elong_mask], 75)) if np.any(elong_mask) else float(np.percentile(valid_bl, 75))
    else:
        elong_mask = np.ones(n, dtype=bool)
        baseline_bl = 160.0
    baseline_bl = max(40.0, baseline_bl)

    valid_tm = torso_major_s[torso_major_s > 20.0]
    if valid_tm.size > 0:
        tm_elong = elong_mask & (torso_major_s > 20.0)
        baseline_tm = float(np.percentile(torso_major_s[tm_elong], 75)) if np.any(tm_elong) else float(np.percentile(valid_tm, 75))
    else:
        baseline_tm = baseline_bl
    baseline_tm = max(35.0, baseline_tm)

    ed_pool = ear_dist_s[elong_mask & (ear_dist_s > 6.0)]
    if ed_pool.size == 0:
        ed_pool = ear_dist_s[ear_dist_s > 6.0]
    baseline_ed = float(np.median(ed_pool)) if ed_pool.size > 0 else 42.0
    baseline_ed = max(8.0, baseline_ed)
    ear_dist_ratio = ear_dist_s / baseline_ed

    ht_pool = head_tri_s[elong_mask & (head_tri_s > 3.0)]
    if ht_pool.size == 0:
        ht_pool = head_tri_s[head_tri_s > 3.0]
    if ht_pool.size > 0:
        baseline_ht = max(4.0, float(np.median(ht_pool)))
        head_tri_ratio = head_tri_s / baseline_ht
    else:
        head_tri_ratio = ear_dist_ratio.copy()

    # Anterior head silhouette area & nose protrusion ratios
    if np.any(np.isfinite(head_sil_area)):
        hs_s = _rolling_median_1d(_interp_nan_1d(head_sil_area), win=5)
        hs_pool = hs_s[elong_mask & (hs_s > 10.0)]
        if hs_pool.size == 0:
            hs_pool = hs_s[hs_s > 10.0]
        baseline_hs = max(20.0, float(np.median(hs_pool))) if hs_pool.size > 0 else 1.0
        head_sil_ratio = hs_s / baseline_hs
    else:
        head_sil_ratio = np.ones(n, dtype=np.float64)

    if np.any(np.isfinite(nose_protrusion)):
        np_s = _rolling_median_1d(_interp_nan_1d(nose_protrusion), win=5)
        np_pool = np_s[elong_mask & (np_s > 4.0)]
        if np_pool.size == 0:
            np_pool = np_s[np_s > 4.0]
        baseline_np = max(6.0, float(np.median(np_pool))) if np_pool.size > 0 else max(10.0, 0.25 * baseline_bl)
        nose_protrusion_ratio = np_s / baseline_np
    else:
        nose_protrusion_ratio = np.ones(n, dtype=np.float64)

    # Composite head-scale ratio combining ear spread, head triangle, and anterior silhouette scale
    has_sil = np.any(np.isfinite(head_sil_area))
    if has_sil:
        sil_scale = np.sqrt(np.clip(head_sil_ratio, 0.05, 4.0))
        head_scale_ratio = _rolling_median_1d(0.45 * ear_dist_ratio + 0.30 * head_tri_ratio + 0.25 * sil_scale, win=5)
    else:
        head_scale_ratio = _rolling_median_1d(0.60 * ear_dist_ratio + 0.40 * head_tri_ratio, win=5)

    valid_area = area_arr[area_arr > 100.0]
    baseline_area = float(np.percentile(valid_area, 65)) if valid_area.size > 0 else 20000.0
    baseline_area = max(500.0, baseline_area)

    if np.any(bhf_arr > 0.005):
        bhf_s = _rolling_median_1d(bhf_arr, win=5)
        bhf_pool = bhf_s[elong_mask & (bhf_s > 0.005)]
        if bhf_pool.size == 0:
            bhf_pool = bhf_s[bhf_s > 0.005]
        baseline_bhf = max(0.015, float(np.median(bhf_pool))) if bhf_pool.size > 0 else 1.0
        bright_head_ratio = bhf_s / baseline_bhf
    else:
        bright_head_ratio = np.ones(n, dtype=np.float64)

    cx_s = _rolling_mean_1d(_rolling_median_1d(_interp_nan_1d(ocv_cx), win=5), win=3)
    cy_s = _rolling_mean_1d(_rolling_median_1d(_interp_nan_1d(ocv_cy), win=5), win=3)
    hx_s = _rolling_median_1d(_interp_nan_1d(hx_arr), win=3)
    hy_s = _rolling_median_1d(_interp_nan_1d(hy_arr), win=3)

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
        "ear_dist_ratio": ear_dist_ratio,
        "head_tri_ratio": head_tri_ratio,
        "head_sil_ratio": head_sil_ratio,
        "nose_protrusion_ratio": nose_protrusion_ratio,
        "head_scale_ratio": head_scale_ratio,
        "bright_head_ratio": bright_head_ratio,
        "head_missing_flag": head_missing_flag.astype(np.float64),
        "over_wall_frac": over_wall_arr,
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


class _PortableRandomForest:
    """Pure-NumPy RandomForest inference matching sklearn predict_proba without joblib/sklearn skew."""

    def __init__(
        self,
        children_left: np.ndarray,
        children_right: np.ndarray,
        feature: np.ndarray,
        threshold: np.ndarray,
        leaf_probs: np.ndarray,
        offsets: np.ndarray,
        classes: list[str],
        feature_names: tuple[str, ...],
    ) -> None:
        self.children_left = children_left
        self.children_right = children_right
        self.feature = feature
        self.threshold = threshold
        self.leaf_probs = leaf_probs
        self.offsets = offsets
        self.classes = list(classes)
        self.feature_names = tuple(feature_names)

    @classmethod
    def load_npz(cls, path: str) -> "_PortableRandomForest":
        with np.load(path, allow_pickle=False) as d:
            return cls(
                children_left=d["children_left"],
                children_right=d["children_right"],
                feature=d["feature"],
                threshold=d["threshold"],
                leaf_probs=d["leaf_probs"],
                offsets=d["offsets"],
                classes=[str(c) for c in d["classes"]],
                feature_names=tuple(str(f) for f in d["feature_names"]),
            )

    def predict_proba(self, x_mat: np.ndarray) -> np.ndarray:
        x32 = np.asarray(x_mat, dtype=np.float32)
        n = x32.shape[0]
        n_classes = int(self.leaf_probs.shape[1])
        if n == 0:
            return np.zeros((0, n_classes), dtype=np.float64)
        n_trees = max(1, len(self.offsets) - 1)
        out = np.zeros((n, n_classes), dtype=np.float64)
        row_idx = np.arange(n)
        for t in range(n_trees):
            s = int(self.offsets[t])
            e = int(self.offsets[t + 1])
            cl = self.children_left[s:e]
            cr = self.children_right[s:e]
            feat = self.feature[s:e]
            thresh = self.threshold[s:e]
            lp = self.leaf_probs[s:e]
            nodes = np.zeros(n, dtype=np.int32)
            while True:
                left = cl[nodes]
                active = left != -1
                if not np.any(active):
                    break
                cur = nodes[active]
                go_left = x32[row_idx[active], feat[cur]] <= thresh[cur]
                nodes[active] = np.where(go_left, left[active], cr[cur])
            out += lp[nodes]
        out /= float(n_trees)
        return out


def find_hotpad_behavior_model(model_path: Optional[str] = None) -> Optional[str]:
    """Resolves the trained ML behavioral classifier (.npz portable forest preferred, .joblib fallback)."""
    return _resolve_hotpad_asset(
        (DEFAULT_HOTPAD_BEHAVIOR_NPZ, DEFAULT_HOTPAD_BEHAVIOR_MODEL),
        explicit_path=model_path,
    )


def _get_behavior_clf(model_path: str) -> Optional[dict[str, Any]]:
    with _BEHAVIOR_CLF_LOCK:
        cached = _BEHAVIOR_CLF_CACHE.get(model_path)
        if cached is not None:
            return cached
        bundle: Optional[dict[str, Any]] = None
        if model_path.lower().endswith(".npz"):
            try:
                rf = _PortableRandomForest.load_npz(model_path)
                bundle = {
                    "model": rf,
                    "classes": rf.classes,
                    "feature_names": rf.feature_names,
                }
            except Exception:
                return None
        else:
            try:
                import joblib

                loaded = joblib.load(model_path)
                if isinstance(loaded, dict):
                    bundle = loaded
            except Exception:
                return None
        if not isinstance(bundle, dict) or "model" not in bundle or "classes" not in bundle:
            return None
        if tuple(bundle.get("feature_names") or ()) != BEHAVIOR_FEATURE_NAMES:
            return None
        _BEHAVIOR_CLF_CACHE[model_path] = bundle
        return bundle


def build_behavior_feature_matrix(features: dict[str, np.ndarray]) -> np.ndarray:
    """
    Constructs the (N, 24) scale- and orientation-invariant behavioral feature matrix
    used by both training (train_hotpad_behavior.py) and runtime classification.
    """
    secs = features["secs"]
    n = len(secs)
    if n == 0:
        return np.zeros((0, len(BEHAVIOR_FEATURE_NAMES)), dtype=np.float32)

    dt_est = float(secs[1] - secs[0]) if n > 1 else 0.066
    win05 = max(3, int(round(0.50 / max(1e-3, dt_est))) | 1)

    bl_r = features["body_len_ratio"]
    hs_r = features.get("head_scale_ratio", features["ear_dist_ratio"])
    h_spd = features["head_rel_speed_bl"]
    nh_r = features["nose_hip_ratio"]

    # Temporal ~0.5s rolling context features
    roll_bl = _rolling_mean_1d(bl_r, win=win05)
    roll_hs = _rolling_mean_1d(hs_r, win=win05)
    half = win05 // 2
    roll_std_hspd = np.zeros(n, dtype=np.float64)
    roll_min_nh = np.zeros(n, dtype=np.float64)
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        roll_std_hspd[i] = float(np.std(h_spd[lo:hi]))
        roll_min_nh[i] = float(np.min(nh_r[lo:hi]))

    cols = [
        bl_r,
        features.get("torso_major_ratio", bl_r),
        features.get("torso_aspect", features["aspect"]),
        features.get("area_ratio", np.ones(n, dtype=np.float64)),
        features["ear_dist_ratio"],
        features.get("head_tri_ratio", hs_r),
        hs_r,
        features.get("head_sil_ratio", np.ones(n, dtype=np.float64)),
        features.get("nose_protrusion_ratio", np.ones(n, dtype=np.float64)),
        features.get("bright_head_ratio", np.ones(n, dtype=np.float64)),
        nh_r,
        features["spine_bend_deg"] / 180.0,
        features.get("head_missing_flag", np.zeros(n, dtype=np.float64)),
        features.get("over_wall_frac", np.zeros(n, dtype=np.float64)),
        features["wall_dist_bl"],
        features["head_outward_cos"],
        features["center_speed_bl"],
        h_spd,
        features["body_accel_bl"],
        features.get("disp_02s_bl", np.zeros(n, dtype=np.float64)),
        roll_bl,
        roll_hs,
        roll_std_hspd,
        roll_min_nh,
    ]
    mat = np.column_stack(cols).astype(np.float32)
    return np.nan_to_num(mat, nan=0.0, posinf=5.0, neginf=-5.0)


def detect_hotpad_events(
    features: dict[str, np.ndarray],
    records: list[dict[str, Any]],
    t0_sec: float,
    t_end_sec: float,
    kps: Optional[np.ndarray] = None,
    frames_bgr: Optional[list[np.ndarray]] = None,
    sensitivity: float = 1.0,
    merge_gap_s: float = 0.65,
    use_ml_classifier: bool = True,
    behavior_model_path: Optional[str] = None,
) -> list[dict[str, Any]]:
    """
    Detects all behavioral anomalies inside [t0_sec, t_end_sec]:
      - REARING (against wall/tube or upright free-standing)
      - PAW_LICKING (stationary curled/hunched licking posture)
      - JUMP_FLINCH (sudden kinematic spike / flinch)
    When a trained ML classifier bundle is installed and use_ml_classifier=True, fuses ML
    probabilities conservatively with biomechanical guards.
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
    hs_r = features.get("head_scale_ratio", ed_r)
    hsil_r = features.get("head_sil_ratio", np.ones_like(bl_r))
    nprot_r = features.get("nose_protrusion_ratio", np.ones_like(bl_r))
    h_miss = features.get("head_missing_flag", np.zeros_like(bl_r)) > 0.5
    over_wall = features.get("over_wall_frac", np.zeros_like(bl_r))
    nh_r = features["nose_hip_ratio"]
    bend = features["spine_bend_deg"]
    w_bl = features["wall_dist_bl"]
    spd = features["center_speed_bl"]
    h_spd = features["head_rel_speed_bl"]
    acc = features["body_accel_bl"]
    disp_02 = features.get("disp_02s_bl", np.zeros_like(spd))
    out_cos = features["head_outward_cos"]
    bh_r = features.get("bright_head_ratio", np.ones_like(bl_r))
    ar_r = features.get("area_ratio", np.ones_like(bl_r))

    # Normal 4-paw walking/standing guard: elongated body with normal head size inside plate
    normal_4paw = (
        (bl_r >= 0.84)
        & (tm_r >= 0.86)
        & (hs_r >= 0.78)
        & (hs_r <= 1.13)
        & (hsil_r >= 0.68)
        & (over_wall < 0.04)
    )

    # 1. REARING: head/ears enlarge closer to overhead camera and/or extend onto wall/tube
    near_wall = w_bl <= (0.15 + 0.03 * (sens - 1.0))
    head_bigger = (hs_r >= (1.14 - 0.03 * (sens - 1.0))) | (ed_r >= (1.16 - 0.03 * (sens - 1.0)))
    rear_posture = (bl_r <= 0.78) | (tm_r <= 0.82) | (t_asp <= 1.68)
    rear_wall = (
        (
            ((over_wall >= 0.06) & rear_posture & (head_bigger | (bl_r <= 0.78) | (tm_r <= 0.82)))
            | (near_wall & (out_cos >= 0.25) & head_bigger & rear_posture)
        )
        & (spd <= 1.45)
    )
    rear_free = (
        (hs_r >= (1.24 - 0.04 * (sens - 1.0)))
        & (hsil_r >= 1.12)
        & (bl_r <= 0.68)
        & (tm_r <= 0.74)
        & (spd <= 0.85)
    )
    # Upright free-standing rearing in plate center: foreshortened compact body + bright upward ears
    rear_vertical = (
        (bh_r >= (1.80 - 0.15 * (sens - 1.0)))
        & ((tm_r <= 0.65) | (ar_r <= 0.75))
        & (t_asp <= 1.45)
        & (spd <= 0.90)
    )
    rear_free = rear_free | rear_vertical
    # Climbing / rearing onto the wall or the cardboard tubes: seen from above the body stays
    # elongated (it stretches up the tube), so the foreshortening cues above miss it; a large,
    # sustained share of the torso lying beyond the plate edge is the reliable cue.
    rear_climb = (over_wall >= (0.18 - 0.03 * (sens - 1.0))) & (spd <= 1.20)
    # Stretched wall / tube rearing: from above the body stays long (no foreshortening) and only a
    # small part of it reaches beyond the plate edge, but the mouse is against the wall and its head
    # silhouette is clearly enlarged (head raised toward the camera). Missed by the cues above
    # (test recordings: 0.5-1.5 s rearings right before removal went undetected).
    rear_stretch = (
        (w_bl <= 0.04)
        & (over_wall >= 0.04)
        & (hsil_r >= (1.25 - 0.05 * (sens - 1.0)))
        & (spd <= 1.0)
    )
    rear_raw = active & (rear_stretch | ((~normal_4paw) & (rear_wall | rear_free | rear_climb)))


    head_enlarge = np.maximum(hs_r, ed_r)
    rear_score_raw = np.clip(
        0.38 * np.clip((head_enlarge - 0.98) / 0.28, 0.0, 1.0)
        + 0.24 * np.clip(over_wall / 0.16, 0.0, 1.0)
        + 0.20 * np.clip((0.30 - w_bl) / 0.30, 0.0, 1.0)
        + 0.18 * np.clip((0.86 - bl_r) / 0.28, 0.0, 1.0),
        0.0,
        1.0,
    )
    rear_vert_score = np.where(
        rear_vertical,
        np.clip(
            0.50
            + 0.25 * np.clip((bh_r - 1.50) / 1.50, 0.0, 1.0)
            + 0.25 * np.clip((0.75 - tm_r) / 0.35, 0.0, 1.0),
            0.0,
            1.0,
        ),
        0.0,
    )
    rear_score_raw = np.maximum(rear_score_raw, rear_vert_score)
    rear_climb_score = np.where(rear_climb, np.clip(0.60 + 0.40 * (over_wall - 0.18) / 0.20, 0.0, 1.0), 0.0)
    rear_score_raw = np.maximum(rear_score_raw, rear_climb_score)
    rear_stretch_score = np.where(rear_stretch, np.clip(0.60 + 0.40 * (hsil_r - 1.25) / 0.45, 0.0, 1.0), 0.0)
    rear_score_raw = np.maximum(rear_score_raw, rear_stretch_score)

    # 2. PAW_LICKING: stationary + compact/rounded + head shrinks / tucks under / disappears
    stationary = spd <= (0.68 + 0.14 * (sens - 1.0))
    compact_body = (t_asp <= 1.48) & ((bl_r <= 0.82) | (tm_r <= 0.86))
    hidden_head_corroborated = h_miss & (hsil_r <= 0.55) & (t_asp <= 1.35) & (bh_r <= 0.75)
    small_or_hidden_head = (
        (hsil_r <= (0.60 + 0.04 * (sens - 1.0)))
        | (nprot_r <= (0.52 + 0.04 * (sens - 1.0)))
        | (hs_r <= (0.78 + 0.03 * (sens - 1.0)))
        | hidden_head_corroborated
        | ((nh_r <= (0.54 + 0.04 * (sens - 1.0))) & (bend >= 45.0) & (spd <= 0.40) & (h_spd >= 0.20))
        | ((nh_r <= (0.48 + 0.04 * (sens - 1.0))) & (bl_r <= 0.76))
        | ((bend >= 60.0) & (bl_r <= 0.76))
    )
    not_rearing_head = (over_wall < 0.04) & (hs_r < 1.12) & (ed_r < 1.20) & (bh_r < 1.65)
    lick_raw = active & (~normal_4paw) & stationary & compact_body & small_or_hidden_head & not_rearing_head

    head_hide_term = np.maximum.reduce([
        np.clip((0.78 - hsil_r) / 0.40, 0.0, 1.0),
        np.clip((0.70 - nprot_r) / 0.45, 0.0, 1.0),
        np.where(hidden_head_corroborated, 0.65, 0.0),
        np.where((nh_r <= 0.56) & (bend >= 42.0), 0.45 * np.clip((0.64 - nh_r) / 0.25, 0.0, 1.0) + 0.35 * np.clip((bend - 30.0) / 60.0, 0.0, 1.0), 0.0),
    ])
    lick_score_raw = np.clip(
        0.40 * head_hide_term
        + 0.25 * np.clip((0.62 - nh_r) / 0.30, 0.0, 1.0)
        + 0.20 * np.clip((bend - 25.0) / 70.0, 0.0, 1.0)
        + 0.15 * np.clip((0.82 - bl_r) / 0.28 + 0.3 * np.clip(h_spd / 1.5, 0.0, 1.0), 0.0, 1.0),
        0.0,
        1.0,
    )

    dt_est = float(secs[1] - secs[0]) if n > 1 else 0.033
    sm_win = max(3, int(round(0.35 / max(1e-3, dt_est))) | 1)
    rear_score = _rolling_mean_1d(np.where(rear_raw, rear_score_raw, 0.0), win=sm_win)
    lick_score = _rolling_mean_1d(np.where(lick_raw, lick_score_raw, 0.0), win=sm_win)

    # Optional ML classifier fusion trained on verified human behavior intervals
    if use_ml_classifier:
        clf_path = find_hotpad_behavior_model(behavior_model_path)
        bundle = _get_behavior_clf(clf_path) if clf_path else None
        if bundle is not None:
            try:
                x_mat = build_behavior_feature_matrix(features)
                probs = bundle["model"].predict_proba(x_mat)
                cls_list = list(bundle["classes"])
                if EVENT_REARING in cls_list:
                    p_rear = _rolling_mean_1d(probs[:, cls_list.index(EVENT_REARING)], win=sm_win)
                    rear_guard = active & (~normal_4paw) & (spd <= 1.45)
                    blended_r = 0.45 * rear_score + 0.55 * p_rear
                    rear_score = np.where(rear_guard, np.maximum(rear_score, blended_r), rear_score)
                    rear_raw = rear_raw | (rear_guard & (p_rear >= (0.56 - 0.06 * (sens - 1.0))))
                if EVENT_PAW_LICKING in cls_list:
                    p_lick = _rolling_mean_1d(probs[:, cls_list.index(EVENT_PAW_LICKING)], win=sm_win)
                    lick_guard = active & (~normal_4paw) & (spd <= 0.65) & (over_wall < 0.12)
                    blended_l = 0.45 * lick_score + 0.55 * p_lick
                    lick_score = np.where(lick_guard, np.maximum(lick_score, blended_l), lick_score)
                    lick_raw = lick_raw | (lick_guard & (p_lick >= (0.58 - 0.06 * (sens - 1.0))))
            except Exception:
                pass

    rear_thresh = max(0.45, 0.58 - 0.08 * (sens - 1.0))
    lick_thresh = max(0.35, 0.52 - 0.08 * (sens - 1.0))
    post_settle = secs >= (t0_sec + 0.50)
    rear_mask = active & post_settle & (rear_raw | (rear_score >= rear_thresh)) & (rear_score >= rear_thresh * 0.85)
    lick_mask = active & post_settle & (lick_raw | (lick_score >= lick_thresh)) & (lick_score >= lick_thresh * 0.85)

    # 3. JUMP_FLINCH: abrupt physical displacement & acceleration spike from smoothed OpenCV centroid
    # Ignore final 0.25s pickup transient if trial terminated early before EOF
    pre_pickup = (secs <= (t_end_sec - 0.25)) if (t_end_sec < float(secs[-1]) - 0.25) else np.ones(n, dtype=bool)
    jump_mask = active & post_settle & pre_pickup & (
        ((spd >= (4.8 / sens)) & (disp_02 >= (0.48 / sens)))
        | ((spd >= (3.0 / sens)) & (acc >= (38.0 / sens)) & (disp_02 >= (0.38 / sens)))
    )
    jump_score = np.clip(0.45 * (spd / 5.5) + 0.35 * (acc / 45.0) + 0.20 * (disp_02 / 0.70), 0.0, 1.0)

    # Short stretched wall/tube rearings (0.3-0.5 s) are real but the 0.35 s smoothing + 0.5 s minimum
    # duration erase them: accept them on their own (unsmoothed) mask with a 0.3 s minimum.
    stretch_mask = active & post_settle & rear_stretch
    if np.any(stretch_mask):
        acc_mask = np.zeros(n, dtype=bool)
        for s_i, e_i, _p, _c in _merge_intervals(rear_mask, rear_score, secs, min_dur_s=0.50, merge_gap_s=merge_gap_s):
            acc_mask[s_i:e_i + 1] = True
        for s_i, e_i, _p, _c in _merge_intervals(stretch_mask, rear_stretch_score, secs, min_dur_s=0.30, merge_gap_s=0.20):
            acc_mask[s_i:e_i + 1] = True
        rear_mask = acc_mask
        rear_score = np.maximum(rear_score, np.where(stretch_mask, rear_stretch_score, 0.0))
        rear_min_dur = 0.30
    else:
        rear_min_dur = 0.50

    # Disambiguate overlapping rearing vs paw-licking frames by stronger score
    both_rl = rear_mask & lick_mask
    if np.any(both_rl):
        prefer_rear = both_rl & (rear_score >= lick_score)
        lick_mask[prefer_rear] = False
        rear_mask[both_rl & (~prefer_rear)] = False

    candidates = []
    for code, mask, sc_arr, min_dur in [
        (EVENT_REARING, rear_mask, rear_score, rear_min_dur),
        (EVENT_PAW_LICKING, lick_mask, lick_score, 0.50),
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
    if "left_shoulder" not in pts and "neck" in pts and "left_hip" in pts:
        cv2.line(frame, pts["neck"], pts["left_hip"], (0, 235, 255), 2, cv2.LINE_AA)
    if "right_shoulder" not in pts and "neck" in pts and "right_hip" in pts:
        cv2.line(frame, pts["neck"], pts["right_hip"], (0, 235, 255), 2, cv2.LINE_AA)
    if "mid_backend" not in pts and "mid_back" in pts and "tail_base" in pts:
        cv2.line(frame, pts["mid_back"], pts["tail_base"], (0, 235, 255), 2, cv2.LINE_AA)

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


def assess_trial_observation(
    records: list[dict[str, Any]],
    t0_sec: float,
    t_end_sec: float,
    duration_s: float,
    cutoff_reached: bool,
) -> dict[str, Any]:
    """
    Was the placement (t0) and the removal (t_end) actually seen in the recording?
      - placement: a hand / drop-in (or a camera bump while placing) within ~3 s before t0,
        and t0 not right at a scene cut onto an already occupied plate.
      - removal: a hand within ~1.5 s around t_end, or the cutoff was reached.
    A recording that starts after the mouse is already on the plate, or stops before it is
    taken out, gives a censored latency that must not be mixed with real values.
    """
    secs = np.array([float(r["sec"]) for r in records], dtype=np.float64)
    hand = np.array([bool(r.get("hand_present")) for r in records], dtype=bool)
    cam = np.array([bool(r.get("camera_moved")) for r in records], dtype=bool)
    mouse = np.array([bool(r.get("mouse_present")) for r in records], dtype=bool)

    pre = (secs >= t0_sec - 3.0) & (secs <= t0_sec + 0.3)
    # While the camera is off the plate / moving (and for a few frames while it settles) the whole
    # frame differs from the background and is also flagged as "hand": only hand frames on a steady
    # plate view, at least 0.4 s after any camera movement, count as a placement.
    cam_settle = cam.copy()
    cam_idx = np.flatnonzero(cam)
    for ci in cam_idx:
        cam_settle |= (secs >= secs[ci]) & (secs <= secs[ci] + 0.4)
    steady_hand = hand & ~cam_settle
    dt_med = float(np.median(np.diff(secs))) if len(secs) > 1 else 0.033
    hand_before = int(np.count_nonzero(steady_hand[pre])) * dt_med >= 0.15
    # scene cut: the camera was elsewhere / moving and the first steady plate view already shows the mouse
    cut_win = (secs >= t0_sec - 2.0) & (secs < t0_sec)
    scene_cut = bool(np.any(cam[cut_win])) and not hand_before
    first_view = secs[~cam][0] if np.any(~cam) else 0.0
    mouse_at_first_view = bool(np.any(mouse[(~cam) & (secs <= first_view + 0.5)]))
    placement_observed = hand_before or not (scene_cut or (t0_sec - first_view < 0.6 and mouse_at_first_view))

    post = (secs >= t_end_sec - 0.4) & (secs <= t_end_sec + 1.5)
    hand_after = bool(np.any(steady_hand[post]))
    # The trial can end a moment before the last frame (e.g. a jump flagged as hand) while the mouse
    # is still on the plate when the recording stops (a test recording: t_end 1 s before the end).
    # Decide from what follows t_end: mouse still seen in most of the remaining frames -> the removal
    # was not recorded; plate mostly empty (e.g. lifted out at the top edge) -> it was.
    tail = (secs > t_end_sec + 0.1) & ~hand
    mouse_after = bool(np.count_nonzero(tail) >= 3 and np.mean(mouse[tail]) >= 0.6)
    at_video_end = (duration_s - t_end_sec) < 0.5 or ((duration_s - t_end_sec) < 2.0 and mouse_after)
    removal_observed = bool(cutoff_reached or hand_after or not at_video_end)

    warnings: list[str] = []
    if not placement_observed:
        warnings.append("Behelyezés nem látszik (t0 bizonytalan, az idő alulbecsült lehet)")
    if not removal_observed:
        warnings.append("Kivétel nem látszik (a videó előbb ér véget)")
    return {
        "placement_observed": bool(placement_observed),
        "removal_observed": bool(removal_observed),
        "warnings": warnings,
    }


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
    # Hot-plate latency endpoint is a nociceptive response (paw licking / jump-flinch);
    # rearing is exploratory and must not end the latency.
    first_noci = next(
        (e for e in valid_events if e["type_code"] in (EVENT_PAW_LICKING, EVENT_JUMP_FLINCH)), None
    )

    res["summary"] = {
        "first_anomaly_rel_s": first_any["start_rel_s"] if first_any else None,
        "first_anomaly_video_s": first_any["start_video_s"] if first_any else None,
        "first_anomaly_type": first_any["type_label_hu"] if first_any else "Nincs (Cutoff)" if res["cutoff_reached"] else "Nincs",
        "first_rearing_rel_s": first_rear["start_rel_s"] if first_rear else None,
        "first_paw_licking_rel_s": first_lick["start_rel_s"] if first_lick else None,
        "first_jump_flinch_rel_s": first_jump["start_rel_s"] if first_jump else None,
        "first_nociceptive_rel_s": first_noci["start_rel_s"] if first_noci else None,
        "first_nociceptive_type": first_noci["type_label_hu"] if first_noci else "Nincs",
        "total_events": len(valid_events),
        "rearing_count": sum(1 for e in valid_events if e["type_code"] == EVENT_REARING),
        "paw_licking_count": sum(1 for e in valid_events if e["type_code"] == EVENT_PAW_LICKING),
        "jump_flinch_count": sum(1 for e in valid_events if e["type_code"] == EVENT_JUMP_FLINCH),
    }

    # "Animal time" (the reported latency). The assistant takes the animal out right after it
    # shows a heat reaction, so the default is the removal time (t_end - t0); alternatively the
    # reaction that immediately precedes the removal can be used. Cutoff -> cutoff_sec.
    cutoff = float(res.get("cutoff_sec", DEFAULT_CUTOFF_SEC))
    win = float(res.get("reaction_window_s", DEFAULT_REACTION_WINDOW_S))
    mode = str(res.get("latency_mode") or DEFAULT_LATENCY_MODE)
    if mode not in LATENCY_MODES:
        mode = DEFAULT_LATENCY_MODE
    removal_lat = min(cutoff, max(0.0, t_end - t0))
    # A reaction that started shortly before the window but is still going on when the window opens
    # counts too (a test recording: rearing 10.6-14.4 s, removal 14.6 s, hand-timed 11.85 s); very long
    # bouts (> 2x window before the removal, e.g. sustained climbing) do not.
    pre_removal = [
        e for e in valid_events
        if e["type_code"] in NOCICEPTIVE_EVENT_CODES
        and float(e["start_video_s"]) <= (t_end + 0.05)
        and (
            float(e["start_video_s"]) >= (t_end - win - 0.05)
            or (
                float(e.get("end_video_s", e["start_video_s"])) >= (t_end - win - 0.05)
                and float(e["start_video_s"]) >= (t_end - 2.0 * win - 0.05)
            )
        )
    ]
    latency_warnings: list[str] = []
    last_react = max(pre_removal, key=lambda e: float(e["start_video_s"])) if pre_removal else None
    if res.get("cutoff_reached"):
        animal_time, source = cutoff, "Cutoff"
    elif res.get("removal_observed") is False:
        # Recording stopped with the mouse still on the plate: censored, not a removal latency
        animal_time, source = removal_lat, "Videó vége (≥, nincs kivétel)"
    elif mode == LATENCY_MODE_FIRST_NOCI:
        if first_noci is not None and float(first_noci["start_rel_s"]) <= removal_lat + 0.05:
            animal_time = float(first_noci["start_rel_s"])
            source = f"Első nociceptív reakció ({first_noci['type_label_hu']})"
            gap = removal_lat - animal_time
            if gap > REACTION_REMOVAL_GAP_WARN_S:
                latency_warnings.append(
                    f"Az első nociceptív reakció és a kivétel között {gap:.1f} s telt el (ellenőrizd)"
                )
        else:
            # No nociceptive event before the removal: do not silently equate removal with reaction.
            animal_time, source = removal_lat, LATENCY_SOURCE_REMOVAL_NO_REACTION
            latency_warnings.append("Nincs nociceptív reakció a kivétel előtt: kézi döntés szükséges")
    elif mode == LATENCY_MODE_REACTION and last_react is not None:
        animal_time, source = float(last_react["start_rel_s"]), f"Reakció ({last_react['type_label_hu']})"
    else:
        animal_time, source = removal_lat, "Kivétel"
    # Scoring cap: the animal may stay on the plate up to `cutoff_sec` (30 s), but anything longer
    # than `score_cap_sec` (20 s) is scored as 20 s. A recording that stops after the cap is then no
    # longer censored. 0 / None disables the cap.
    cap_raw = res.get("score_cap_sec", DEFAULT_SCORE_CAP_SEC)
    score_cap = float(cap_raw) if cap_raw else 0.0
    if score_cap > 0.0 and animal_time >= score_cap - 1e-6:
        source = f"Max {score_cap:g} s ({source}: {animal_time:.2f} s)"
        animal_time = score_cap
    res["latency_mode"] = mode
    res["summary"].update({
        "removal_latency_s": removal_lat,
        "pre_removal_reaction_rel_s": float(last_react["start_rel_s"]) if last_react else None,
        "pre_removal_reaction_type": last_react["type_label_hu"] if last_react else "Nincs",
        "animal_time_s": animal_time,
        "animal_time_source": source,
        "latency_mode": mode,
        "latency_needs_review": source == LATENCY_SOURCE_REMOVAL_NO_REACTION,
        "warnings": "; ".join(list(res.get("trial_warnings") or []) + latency_warnings),
    })
    return res


AUTO_STRIDE_TARGET_HZ = 60.0


def auto_stride(fps, target_hz=AUTO_STRIDE_TARGET_HZ) -> int:
    """Time-based frame step: about `target_hz` analysed frames per second (1 for bad fps)."""
    try:
        f = float(fps)
    except (TypeError, ValueError):
        return 1
    if not (f > 0) or f != f:
        return 1
    return max(1, int(round(f / float(target_hz))))


def analyze_hotpad_video(
    video_path: str,
    animal_id: str,
    output_dir: str,
    cutoff_sec: float = DEFAULT_CUTOFF_SEC,
    use_dlc: bool = True,
    dlc_model: str = DEFAULT_DLC_MODEL,
    use_sam: Optional[bool] = None,
    sam_model: str = DEFAULT_SAM_MODEL,
    pose_backend: str = "auto",
    yolo_pose_model: Optional[str] = None,
    use_ml_classifier: bool = True,
    behavior_model_path: Optional[str] = None,
    sensitivity: float = 1.0,
    stride: int = 1,
    latency_mode: str = DEFAULT_LATENCY_MODE,
    reaction_window_s: float = DEFAULT_REACTION_WINDOW_S,
    score_cap_sec: Optional[float] = DEFAULT_SCORE_CAP_SEC,
    uid: Optional[str] = None,
    log_cb: Optional[Callable[[str], None]] = None,
    status_cb: Optional[Callable[[str], None]] = None,
    stop_check: Optional[Callable[[], bool]] = None,
) -> Optional[dict[str, Any]]:
    """
    Full hotpad analysis pipeline for a single video:
      1. Compute empty-plate background & plate ROI + wall distance map
      2. Scan video for hand/glove & mouse presence -> t0 & t_end
      3. Run custom Hotpad YOLO-Pose or SAM + DLC SuperAnimal-TopViewMouse pose on active frames
      4. Extract biomechanical posture features & detect all behavioral events
    """
    if status_cb:
        status_cb("Hotpad: Háttér...")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        if log_cb:
            log_cb(f"❌ [Hotpad] Nem nyitható meg: {video_path}")
        return None

    if int(stride or 0) <= 0:
        stride = auto_stride(cap.get(cv2.CAP_PROP_FPS))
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
        # +2 s tail lets the YOLO t0 refinement keep a full cutoff window if t0 moves later
        win_end = min(presence["duration_s"], t_end_sec + (2.0 if presence["cutoff_reached"] else 0.5))
        win_indices = [i for i, r in enumerate(records) if win_start <= r["sec"] <= win_end]
        if not win_indices:
            win_indices = list(range(len(records)))

        win_records = [records[i] for i in win_indices]
        win_frames = _JpegFrameList()
        win_bboxes: list[tuple[int, int, int, int]] = []
        px, py, pw, ph = plate_info["bbox"]
        default_box = (px + pw // 4, py + ph // 4, max(40, pw // 2), max(40, ph // 2))

        wanted_fidxs = {r["frame_idx"] for r in win_records}
        win_frames_by_idx: dict[int, int] = {}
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
                    # store compressed right away; never hold the whole window as raw arrays
                    win_frames_by_idx[cur_f] = len(win_frames)
                    win_frames.append(fr)
                cur_f += 1

        last_box = default_box
        valid_win_records = []
        for r in win_records:
            if r["frame_idx"] not in win_frames_by_idx:
                continue
            valid_win_records.append(r)
            box = r.get("dlc_bbox") or r.get("bbox")
            box = box if box is not None else last_box
            last_box = box
            win_bboxes.append(box)
    finally:
        cap.release()

    if not valid_win_records:
        return None

    yolo_model_path = None
    if use_dlc and pose_backend in ("auto", "yolo"):
        yolo_model_path = find_hotpad_yolo_model(yolo_pose_model)
        if pose_backend == "yolo" and yolo_model_path is None and log_cb:
            log_cb("⚠️ [Hotpad YOLO-Pose] Saját modell (hotpad_pose_ai.pt) még nem található — visszalépés DLC/SAM módra.")

    use_custom_yolo = bool(use_dlc and yolo_model_path is not None and pose_backend in ("auto", "yolo"))
    effective_use_sam = (not use_custom_yolo) if use_sam is None else bool(use_sam)

    if effective_use_sam:
        if status_cb:
            status_cb("Hotpad: SAM szegmentálás...")
        valid_win_records = refine_records_with_sam(
            win_frames,
            valid_win_records,
            plate_info,
            model_name=sam_model,
            log_cb=log_cb,
        )
        last_box = default_box
        win_bboxes = []
        for r in valid_win_records:
            box = r.get("dlc_bbox") or r.get("bbox")
            box = box if box is not None else last_box
            last_box = box
            win_bboxes.append(box)

    pose_engine = "OpenCV Fallback"
    kps = None
    bodyparts = list(HOTPAD_BODYPARTS)
    if use_custom_yolo:
        if status_cb:
            status_cb("Hotpad: Saját YOLO-Pose...")
        kps, bodyparts, pose_engine = run_yolo_hotpad_pose_on_frames(
            win_frames,
            bboxes=win_bboxes,
            plate_bbox=plate_info["bbox"],
            model_path=yolo_model_path,
            log_cb=log_cb,
        )
        new_t0, new_t_end, trimmed = _refine_t0_tend_with_yolo(
            valid_win_records, kps, t0_sec, t_end_sec, cutoff_sec=cutoff_sec,
            cutoff_reached=bool(presence["cutoff_reached"]),
        )
        if trimmed:
            t0_sec, t_end_sec = new_t0, new_t_end
            presence["cutoff_reached"] = (t_end_sec - t0_sec) >= (float(cutoff_sec) - 0.15)
            if log_cb:
                log_cb(f"🎯 [Hotpad YOLO t0] Időablak pontosítva: t0={t0_sec:.2f}s -> t_end={t_end_sec:.2f}s")
        if kps is not None:
            kps = _refine_skeleton_anatomical_flow(kps, win_frames, valid_win_records)
    elif use_dlc and pose_backend != "opencv":
        if status_cb:
            status_cb(f"Hotpad: DLC ({dlc_model})...")
        kps, bodyparts, pose_engine = run_dlc_topview_on_frames(
            win_frames,
            win_bboxes,
            model_name=dlc_model,
            log_cb=log_cb,
            contour_pts_list=[r.get("contour_pts") for r in valid_win_records],
        )
        if kps is not None:
            kps = _refine_skeleton_anatomical_flow(kps, win_frames, valid_win_records)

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
        use_ml_classifier=use_ml_classifier,
        behavior_model_path=behavior_model_path,
    )

    # Capture t0 start snapshot
    t0_win_i = min(range(len(valid_win_records)), key=lambda i: abs(valid_win_records[i]["sec"] - t0_sec))
    t0_frame_buf = encode_frame_jpg(win_frames[t0_win_i])
    t0_kps = kps[t0_win_i].tolist() if (kps is not None and t0_win_i < len(kps)) else None

    safe_id = "".join(c for c in str(animal_id) if c.isalnum() or c in ("-", "_")) or "1"
    removal_sec = None if presence["cutoff_reached"] else t_end_sec
    trial_obs = assess_trial_observation(
        presence["records"], t0_sec, t_end_sec, float(presence["duration_s"]), bool(presence["cutoff_reached"])
    )

    res: dict[str, Any] = {
        "mode": "hotpad",
        "uid": uid or "",
        "video_path": video_path,
        "video_name": os.path.basename(video_path),
        "animal_id": str(animal_id),
        "safe_id": safe_id,
        "output_dir": output_dir,
        "fps": fps,
        "fps_source": presence.get("fps_source", FPS_SOURCE_CONTAINER),
        "stride": stride,
        "duration_s": presence["duration_s"],
        "cutoff_sec": float(cutoff_sec),
        "score_cap_sec": float(score_cap_sec) if score_cap_sec else 0.0,
        "latency_mode": latency_mode,
        "reaction_window_s": float(reaction_window_s),
        "t0_sec": t0_sec,
        "t_end_sec": t_end_sec,
        "removal_sec": removal_sec,
        "cutoff_reached": bool(presence["cutoff_reached"]),
        "placement_observed": trial_obs["placement_observed"],
        "removal_observed": trial_obs["removal_observed"],
        "trial_warnings": list(trial_obs["warnings"]) + (
            ["A videó képkockasebessége nem olvasható, 30 fps feltételezve (az idők pontatlanok lehetnek)"]
            if presence.get("fps_source") == FPS_SOURCE_DEFAULT else []
        ),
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
            "head_scale_ratio": features["head_scale_ratio"].tolist(),
            "head_sil_ratio": features["head_sil_ratio"].tolist(),
            "over_wall_frac": features["over_wall_frac"].tolist(),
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
            f"Első anomália: {fa} | Összes esemény: {sm['total_events']} | "
            f"Állat ideje: {sm['animal_time_s']:.2f}s ({sm['animal_time_source']})"
            + (f" | ⚠️ {sm['warnings']}" if sm.get("warnings") else "")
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
    hs = np.asarray(tl.get("head_scale_ratio") or [], dtype=np.float64)
    hsil = np.asarray(tl.get("head_sil_ratio") or [], dtype=np.float64)
    for arr, col in [(bl, (0, 255, 160)), (hs, (0, 180, 255)), (hsil, (255, 220, 40))]:
        if arr.size == rel.size:
            pts = [
                [x_of(float(rel[i])), y_of(float(arr[i]), vmax=1.6)]
                for i in range(rel.size) if active[i]
            ]
            if len(pts) >= 2:
                cv2.polylines(img, [np.array(pts, dtype=np.int32)], False, col, 2, cv2.LINE_AA)

    cv2.putText(
        img,
        "Zold: Testhossz | Narancs: Fejmeret | Cian: Elulso fejterulet | Savok: Anomaliak",
        (pad_l, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (235, 240, 245), 1,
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
        "Elso_Nociceptiv_Rel_mp", "Elso_Nociceptiv_Tipus",
        "Allat_Ideje_mp", "Allat_Ideje_Forras", "Latencia_Mod", "Kivetel_Latencia_mp",
        "Kivetel_Elotti_Reakcio_Rel_mp", "Kivetel_Elotti_Reakcio_Tipus", "Figyelmeztetes",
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
            fmt_opt(sm.get("first_nociceptive_rel_s")),
            _sanitize_csv_cell(str(sm.get("first_nociceptive_type", "Nincs"))),
            fmt_opt(sm.get("animal_time_s")),
            _sanitize_csv_cell(str(sm.get("animal_time_source", ""))),
            _sanitize_csv_cell(str(sm.get("latency_mode", ""))),
            fmt_opt(sm.get("removal_latency_s")),
            fmt_opt(sm.get("pre_removal_reaction_rel_s")),
            _sanitize_csv_cell(str(sm.get("pre_removal_reaction_type", "Nincs"))),
            _sanitize_csv_cell(str(sm.get("warnings", ""))),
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
