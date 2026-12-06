"""Calibrated ladder geometry registration and orthographic panorama projection.

Maps a millimeter-accurate `ladder_model.json` (exported by Ladder Calibrator)
onto moving-camera side-view panoramas and individual video frames.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, percentile_filter
from scipy.optimize import minimize


@dataclass
class LadderModel:
    """Millimeter-accurate 2D/3D model of the horizontal ladder."""

    name: str
    length_mm: float
    width_mm: float
    start_gate_x_mm: float
    end_gate_x_mm: float
    rung_ids: np.ndarray
    rungs_mm: np.ndarray
    gaps_mm: np.ndarray
    empties_mm: np.ndarray
    raw_rungs: list[dict[str, Any]]
    source_path: str


def load_ladder_model(path: Optional[str] = None, video_path: Optional[str] = None) -> Optional[LadderModel]:
    """Load calibrated ladder_model.json from explicit path, video ancestors, or bundled default."""
    candidates: list[Path] = []
    explicit = path.strip() if isinstance(path, str) else path
    if explicit:
        candidates.append(Path(explicit))
    else:
        if video_path:
            v_dir = Path(video_path).resolve().parent
            for anc in (v_dir, *list(v_dir.parents)[:3]):
                candidates.append(anc / "ladder_model.json")

        here = Path(__file__).resolve()
        candidates.append(Path.cwd() / "ladder_model.json")
        candidates.append(here.parent / "ladder_model.json")
        if len(here.parents) > 1:
            candidates.append(here.parents[1] / "ladder_model.json")
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            candidates.append(Path(meipass) / "assets" / "ladder_model.json")
        candidates.append(here.parent / "assets" / "ladder_model.json")

    seen: set[Path] = set()
    chosen: Optional[Path] = None
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        if cand.is_file():
            chosen = cand
            break
    if chosen is None:
        return None

    try:
        with chosen.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        meta = data.get("metadata") or {}
        rungs = sorted(data.get("rungs") or [], key=lambda r: float(r["x_mm"]))
        if len(rungs) < 4:
            return None

        rung_ids = np.array([int(r["id"]) for r in rungs], dtype=np.int32)
        rungs_mm = np.array([float(r["x_mm"]) for r in rungs], dtype=np.float64)
        gaps_mm = np.array([float(r.get("gap_from_prev_mm", 0.0)) for r in rungs], dtype=np.float64)
    except (OSError, ValueError, KeyError, TypeError):
        return None

    # Empty 10 mm holes lie at the midpoint of >= 15 mm gaps (20 mm double-step spacings)
    empties = [
        0.5 * (float(rungs_mm[i]) + float(rungs_mm[i + 1]))
        for i in range(len(rungs_mm) - 1)
        if (float(rungs_mm[i + 1]) - float(rungs_mm[i])) >= 15.0
    ]
    empties_mm = np.array(empties, dtype=np.float64)

    length_mm = float(meta.get("length_mm") or max(float(rungs_mm[-1]), 500.0))
    width_mm = float(meta.get("width_mm") or 50.0)

    return LadderModel(
        name=str(meta.get("name", "Ladder_Model")),
        length_mm=length_mm,
        width_mm=width_mm,
        start_gate_x_mm=float(meta.get("start_gate_x_mm", 0.0)),
        end_gate_x_mm=float(meta.get("end_gate_x_mm", length_mm)),
        rung_ids=rung_ids,
        rungs_mm=rungs_mm,
        gaps_mm=gaps_mm,
        empties_mm=empties_mm,
        raw_rungs=rungs,
        source_path=str(chosen),
    )


def _quick_deinterlace_gray(frame_bgr: np.ndarray, do_deinterlace: bool) -> np.ndarray:
    """Convert frame to grayscale, blending interlaced fields when needed."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    if not do_deinterlace or gray.shape[0] < 4:
        return gray
    even = gray[0::2, :].astype(np.float32)
    odd = gray[1::2, :].astype(np.float32)
    h_min = min(even.shape[0], odd.shape[0])
    blend = np.clip(0.5 * (even[:h_min] + odd[:h_min]), 0, 255).astype(np.uint8)
    return cv2.resize(blend, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_LINEAR)


def estimate_video_focal_length(
    video_path: str,
    do_deinterlace: bool = True,
    max_samples: int = 36,
    stride_frames: int = 25,
) -> Optional[float]:
    """Estimate camcorder focal length (pixels at full 1x width) from panning homographies."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    samples: list[np.ndarray] = []
    idx = 0
    try:
        while len(samples) < max_samples:
            if idx % stride_frames == 0:
                ok, fr = cap.read()
                if not ok or fr is None:
                    break
                samples.append(_quick_deinterlace_gray(fr, do_deinterlace))
            else:
                if not cap.grab():
                    break
            idx += 1
    finally:
        cap.release()

    if len(samples) < 4:
        return None

    h, w = samples[0].shape[:2]
    cx, cy = 0.5 * float(w), 0.5 * float(h)
    T = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    Tinv = np.array([[1.0, 0.0, cx], [0.0, 1.0, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    sift = cv2.SIFT_create(nfeatures=900)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    kp_prev, des_prev = sift.detectAndCompute(samples[0], None)

    focals: list[float] = []
    for g_curr in samples[1:]:
        kp_curr, des_curr = sift.detectAndCompute(g_curr, None)
        if des_prev is not None and des_curr is not None and len(kp_prev) >= 25 and len(kp_curr) >= 25:
            matches = bf.knnMatch(des_prev, des_curr, k=2)
            good = [m_n[0] for m_n in matches if len(m_n) == 2 and m_n[0].distance < 0.72 * m_n[1].distance]
            if len(good) >= 28:
                p1 = np.float32([kp_prev[m.queryIdx].pt for m in good])
                p2 = np.float32([kp_curr[m.trainIdx].pt for m in good])
                H, mask = cv2.findHomography(p1, p2, cv2.RANSAC, 2.5)
                if H is not None and mask is not None and int(mask.sum()) >= 30:
                    inl = mask.ravel() == 1
                    dx = float(np.median(p2[inl, 0] - p1[inl, 0]))
                    if abs(dx) >= 45.0:
                        Hn = T @ H @ Tinv
                        h0, h1, h2 = Hn[0]
                        h3, h4, h5 = Hn[1]
                        h6, _, h8 = Hn[2]
                        denom = h6 * h8
                        if abs(denom) > 1e-9:
                            f2 = -(h0 * h2 + h3 * h5) / denom
                            if 700.0 ** 2 <= f2 <= 4500.0 ** 2:
                                focals.append(float(np.sqrt(f2)))
        kp_prev, des_prev = kp_curr, des_curr

    if len(focals) < 3:
        return None
    return float(np.median(focals))


def _sample_rod_signal_for_slant(
    bh_f32: np.ndarray,
    valid_col: np.ndarray,
    rail_y_s: np.ndarray,
    u_c_s: float,
    focal_s: float,
    slant_k: float,
    ps: float,
    dy0_05: float = 4.0,
) -> np.ndarray:
    """Sample blackhat response along perspective-slanted rung rays above the front rail."""
    ph, pw = bh_f32.shape
    rod_h = max(10, int(round(14.0 * (ps / 0.5))))
    dy_start = max(2, int(round(dy0_05 * (ps / 0.5))))
    dys = np.arange(dy_start, dy_start + rod_h, dtype=np.float64)[:, None]  # (R, 1)
    us = np.arange(pw, dtype=np.float64)[None, :]  # (1, W)

    # Perspective depth slant (negative slant_k for upward-tilted camera, positive for downward-tilted)
    x_grid = us + slant_k * ((u_c_s - us) / max(200.0, float(focal_s))) * dys
    x_idx = np.clip(np.round(x_grid).astype(np.int32), 0, pw - 1)
    y_grid = rail_y_s[None, :] - dys
    y_idx = np.clip(np.round(y_grid).astype(np.int32), 0, ph - 1)

    sampled = bh_f32[y_idx, x_idx]  # (R, W)
    # Median across the rod ray suppresses 3-4 px acrylic holes while preserving full rods
    raw = np.median(sampled, axis=0)
    raw[~valid_col] = 0.0
    return raw


def extract_rung_rod_signal(
    pano_gray_s: np.ndarray,
    pano_valid_s: np.ndarray,
    rail_y_s: np.ndarray,
    u_c_s: float,
    focal_s: float,
    ps: float = 0.5,
) -> tuple[np.ndarray, float, float]:
    """Extract a locally normalized 1D metal-rung signal along the front rail band.

    Returns (signal_array, best_slant_k, best_u_v).
    """
    ph, pw = pano_gray_s.shape[:2]
    # Horizontal-dominant blackhat highlights vertical/slanted dark rods and suppresses horizontal rail lines
    kw = max(9, int(round(13.0 * (ps / 0.5))) | 1)
    kh = max(3, int(round(3.0 * (ps / 0.5))) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
    bh = cv2.morphologyEx(pano_gray_s, cv2.MORPH_BLACKHAT, kernel).astype(np.float64)

    # Suppress wide dark blobs (box walls, cardboard tubes, any mouse remnants) so rods stand out cleanly
    k_blob = max(13, int(round(17.0 * (ps / 0.5))) | 1)
    blob_mask = (
        cv2.morphologyEx(
            (pano_gray_s < 105).astype(np.uint8),
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_blob, k_blob)),
        )
        > 0
    )
    bh[blob_mask] = 0.0

    valid_col = np.zeros(pw, dtype=bool)
    for u in range(pw):
        y_top = max(0, int(round(rail_y_s[u] - 36.0 * (ps / 0.5))))
        y_bot = max(y_top + 1, int(round(rail_y_s[u] - 2.0 * (ps / 0.5))))
        if int(np.count_nonzero(pano_valid_s[y_top:y_bot, u])) >= max(4, (y_bot - y_top) // 2):
            valid_col[u] = True

    if int(np.count_nonzero(valid_col)) < 40:
        return np.zeros(pw, dtype=np.float64), -1.8, float(u_c_s)

    uv_lo = max(pw * 0.35, min(pw * 0.42, float(u_c_s) - pw * 0.10))
    uv_hi = min(pw * 0.65, max(pw * 0.58, float(u_c_s) + pw * 0.10))
    uv_candidates = np.linspace(uv_lo, uv_hi, 5)
    slant_candidates = (-4.6, -3.6, -2.6, -1.6, -0.6, 0.6, 1.4, 2.2)
    dy0_candidates = (2.0, 8.0, 14.0, 20.0)

    s_l0, s_l1 = int(round(pw * 0.22)), int(round(pw * 0.42))
    s_c0, s_c1 = int(round(pw * 0.42)), int(round(pw * 0.62))
    s_r0, s_r1 = int(round(pw * 0.62)), int(round(pw * 0.82))

    best_raw = None
    best_slant = -1.8
    best_uv = float(u_c_s)
    best_contrast = -1.0

    for uv_cand in uv_candidates:
        for slant_k in slant_candidates:
            layers = [
                _sample_rod_signal_for_slant(
                    bh, valid_col, rail_y_s, float(uv_cand), focal_s, slant_k, ps, dy0_05=d0
                )
                for d0 in dy0_candidates
            ]
            raw = np.max(np.stack(layers, axis=0), axis=0)
            thirds = []
            for a, b in ((s_l0, s_l1), (s_c0, s_c1), (s_r0, s_r1)):
                sub = raw[a:b][valid_col[a:b]]
                if sub.size >= 16:
                    thirds.append(max(0.4, float(np.percentile(sub, 94) - np.percentile(sub, 25))))
            if thirds:
                contrast = float(np.prod(thirds) ** (1.0 / len(thirds)))
            else:
                vals = raw[valid_col]
                contrast = float(np.percentile(vals, 94) - np.percentile(vals, 25))
            if contrast > best_contrast:
                best_contrast = contrast
                best_raw = raw
                best_slant = slant_k
                best_uv = float(uv_cand)

    # Local adaptive normalization so bright/dark outer boxes cannot suppress middle/side rods
    win = max(95, int(round(150.0 * (ps / 0.5))))
    lo = percentile_filter(best_raw, 20, size=win, mode="nearest")
    hi = percentile_filter(best_raw, 96, size=win, mode="nearest")
    sig = np.clip((best_raw - lo) / np.maximum(6.0, hi - lo), 0.0, 1.3)
    sig[~valid_col] = 0.0
    return sig, best_slant, best_uv


def x_mm_to_u_s(reg: dict[str, Any], x_mm: float | np.ndarray) -> float | np.ndarray:
    """Project physical ladder X (mm) into 0.5x cylindrical panorama column u_s."""
    x_eff = (float(reg["length_mm"]) - x_mm) if reg["flipped"] else x_mm
    u = float(reg["u_c_s"]) + float(reg["focal_s"]) * np.arctan(
        float(reg["alpha"]) * x_eff + float(reg["beta"])
    )
    return float(u) if np.isscalar(x_mm) else u


def u_s_to_x_mm(reg: dict[str, Any], u_s: float | np.ndarray) -> float | np.ndarray:
    """Invert 0.5x cylindrical panorama column u_s back to physical ladder X (mm)."""
    x_eff = (np.tan((u_s - float(reg["u_c_s"])) / float(reg["focal_s"])) - float(reg["beta"])) / float(reg["alpha"])
    x = (float(reg["length_mm"]) - x_eff) if reg["flipped"] else x_eff
    return float(x) if np.isscalar(u_s) else x


def local_px_per_mm_1x(reg: dict[str, Any], u_s: float | np.ndarray) -> float | np.ndarray:
    """Exact local horizontal scale (1x pixels per mm) at cylindrical panorama column u_s."""
    theta = (u_s - float(reg["u_c_s"])) / float(reg["focal_s"])
    # du_s/dx = f_s * alpha * cos^2(theta); multiply by 2.0 for 1x pixels (ps=0.5)
    scale = 2.0 * float(reg["focal_s"]) * abs(float(reg["alpha"])) * (np.cos(theta) ** 2)
    return float(scale) if np.isscalar(u_s) else scale


def nearest_rung_info(reg: dict[str, Any], x_mm: float) -> Optional[dict[str, Any]]:
    """Find the closest calibrated rung in `reg` to a given X coordinate (mm)."""
    rungs = reg.get("rungs") or []
    if not rungs:
        return None
    best = min(rungs, key=lambda r: abs(float(r["x_mm"]) - float(x_mm)))
    return {
        "rung_id": int(best["id"]),
        "rung_x_mm": round(float(best["x_mm"]), 2),
        "gap_from_prev_mm": round(float(best["gap_from_prev_mm"]), 2),
        "dist_mm": round(float(x_mm) - float(best["x_mm"]), 2),
    }


def project_rungs_to_frame(
    reg: dict[str, Any],
    ox_s: float,
    oy_s: float,
    fw: int,
    fh: int,
    rail_y_s: np.ndarray,
) -> list[dict[str, Any]]:
    """Project all calibrated ladder rungs visible in a 1x cylindrical frame."""
    if not reg or not reg.get("valid"):
        return []
    pw_s = len(rail_y_s)
    visible: list[dict[str, Any]] = []
    slant_k = float(reg.get("slant_k", 0.8))
    u_c_s = float(reg["u_c_s"])
    focal_s = float(reg["focal_s"])

    for r in reg["rungs"]:
        u_s = float(r["u_s"])
        fx = 2.0 * (u_s - float(ox_s))
        if -12.0 <= fx <= float(fw) + 12.0:
            u_clamped = int(np.clip(round(u_s), 0, pw_s - 1))
            ry_1x = 2.0 * (float(rail_y_s[u_clamped]) - float(oy_s))
            if 0.0 <= ry_1x <= float(fh):
                visible.append(
                    {
                        "id": int(r["id"]),
                        "x_mm": float(r["x_mm"]),
                        "gap_from_prev_mm": float(r["gap_from_prev_mm"]),
                        "frame_x_1x": float(fx),
                        "rail_y_1x": float(ry_1x),
                        "slant_dx_per_px": slant_k * ((u_c_s - u_s) / max(200.0, focal_s)),
                    }
                )
    return visible


# Expected gate positions as fractions of the mouse-nose extent along the panorama (start box exit
# .. deepest point reached in the goal box); measured on cleanly registered 1st-round recordings.
TRAJ_START_FRAC = 0.025
TRAJ_GOAL_FRAC = 0.755
TRAJ_PENALTY = 0.6
ORIENT_PENALTY = 0.08


def register_ladder_model_to_panorama(
    pano_gray_s: np.ndarray,
    pano_valid_s: np.ndarray,
    rail_y_s: np.ndarray,
    focal_s: float,
    model: LadderModel,
    forced_flipped: Optional[bool] = None,
    ps: float = 0.5,
    gate_hint_u_s: Optional[tuple[float, float]] = None,
    trajectory_u_s: Optional[tuple[float, float]] = None,
    preferred_flipped: Optional[bool] = None,
    trajectory_dir: float = 1.0,
) -> dict[str, Any]:
    """Match the irregular rung spacing of `ladder_model.json` onto the panorama.

    The rung pattern is nearly periodic (20 mm grid with a few 10 mm doublets), so on a ghosted
    panorama several offsets/scales score almost equally. `trajectory_u_s` = (lo, hi) is the
    typical horizontal extent of the mouse nose in panorama px (start box exit .. deepest point in
    the goal box). When given, the search is confined to gate positions consistent with it and the
    candidates are ranked by pattern score minus a small penalty for deviating from the expected
    gate positions (start gate ~ at the start of the trajectory, goal gate ~76% along it).
    `trajectory_dir` = -1 when the mouse travels toward smaller panorama u (start box on the right).
    `preferred_flipped`: the rig's usual ladder orientation; the other orientation must beat it by
    `ORIENT_PENALTY` (the near-periodic pattern discriminates orientation only weakly).
    """
    ph, pw = pano_gray_s.shape[:2]
    L_mm = float(model.length_mm)

    # Estimate camera optical axis u_c0 from the highest arch point (min y) of rail_y_s in central 60%
    c0, c1 = int(round(pw * 0.20)), int(round(pw * 0.80))
    if c1 > c0 + 10:
        u_c0 = float(c0 + int(np.argmin(rail_y_s[c0:c1])))
    else:
        u_c0 = 0.5 * float(pw)

    sig_raw, slant_k, u_v_est = extract_rung_rod_signal(pano_gray_s, pano_valid_s, rail_y_s, u_c0, focal_s, ps=ps)
    if float(np.max(sig_raw)) <= 0.0:
        return {"valid": False, "reason": "empty_signal"}

    sig_med = gaussian_filter1d(sig_raw, sigma=2.2)
    sig_fine = gaussian_filter1d(sig_raw, sigma=0.9)
    xs_idx = np.arange(pw, dtype=np.float64)

    orientations = [forced_flipped] if forced_flipped is not None else [False, True]
    candidates: list[tuple[float, bool, np.ndarray]] = []

    use_gate_bounds = (
        gate_hint_u_s is not None
        and (float(gate_hint_u_s[1]) - float(gate_hint_u_s[0])) >= 0.25 * pw
    )
    min_span = 0.25 * pw  # minimum gate distance (panorama px), relaxed when the trajectory is known
    traj_pred: Optional[tuple[float, float, float]] = None
    if trajectory_u_s is not None:
        t_lo, t_hi = float(trajectory_u_s[0]), float(trajectory_u_s[1])
        t_span = t_hi - t_lo
        # absolute floor: a wide pan (0. nap/23: whole room in the panorama) makes the ladder a
        # small fraction of the panorama width, so a pw-relative threshold dropped the prior there
        if t_span >= max(250.0, 0.15 * pw):
            if trajectory_dir >= 0:
                traj_pred = (t_lo + TRAJ_START_FRAC * t_span, t_lo + TRAJ_GOAL_FRAC * t_span, t_span)
            else:
                traj_pred = (t_hi - TRAJ_GOAL_FRAC * t_span, t_hi - TRAJ_START_FRAC * t_span, t_span)
            use_gate_bounds = False
    if traj_pred is not None:
        t_span = traj_pred[2]
        # start-box side gate: -14.5% .. +11.5% of the trajectory; goal side: -20.5% .. +22.5%
        if trajectory_dir >= 0:
            us_rng, ue_rng = (-0.145, 0.115), (-0.205, 0.225)
        else:
            us_rng, ue_rng = (-0.225, 0.205), (-0.115, 0.145)
        us_lo = max(1.0, traj_pred[0] + us_rng[0] * t_span)
        us_hi = min(pw - 20.0, traj_pred[0] + us_rng[1] * t_span)
        min_span = 0.45 * t_span
        ue_lo = max(us_lo + min_span, traj_pred[1] + ue_rng[0] * t_span)
        ue_hi = min(pw - 2.0, traj_pred[1] + ue_rng[1] * t_span)
        u_s_grid = np.arange(us_lo, us_hi, 2.5)
        ue_direct_grid = np.arange(ue_lo, ue_hi, 2.5)
    elif use_gate_bounds:
        g_lo, g_hi = float(gate_hint_u_s[0]), float(gate_hint_u_s[1])
        # A 53 cm ladder sits inside (or slightly overlapping) the 53-60 cm red holding-box gates
        us_lo = max(1.0, g_lo - 0.03 * pw)
        us_hi = min(pw - 20.0, g_lo + 0.14 * pw)
        ue_lo = max(us_lo + 0.35 * pw, g_hi - 0.14 * pw)
        ue_hi = min(pw - 2.0, g_hi + 0.03 * pw)
        u_s_grid = np.arange(us_lo, us_hi, 2.5)
        ue_direct_grid = np.arange(ue_lo, ue_hi, 2.5)
    else:
        us_lo, us_hi = 1.0, pw - 20.0
        ue_lo, ue_hi = 1.0, pw - 2.0
        # ~2.5 px steps: the irregular rung pattern repeats only within a few px, a coarse grid
        # scored on a heavily smoothed signal lands in alias basins (wrong offset / scale)
        u_s_grid = np.arange(pw * 0.06, pw * 0.45, 2.5)
        span_grid = np.arange(pw * 0.35, pw * 0.80, 2.5)
        ue_direct_grid = None

    u_c_grid = np.linspace(max(pw * 0.25, u_v_est - pw * 0.12), min(pw * 0.75, u_v_est + pw * 0.12), 5)

    for flipped in orientations:
        rx = (L_mm - model.rungs_mm)[::-1] if flipped else model.rungs_mm
        ex = (L_mm - model.empties_mm)[::-1] if flipped else model.empties_mm

        coarse_hits: list[tuple[float, float, float, float, float]] = []
        for uc in u_c_grid:
            ts_vec = np.tan((u_s_grid - uc) / focal_s)
            for us_val, ts in zip(u_s_grid, ts_vec, strict=True):
                ue_vals = ue_direct_grid if ue_direct_grid is not None else (us_val + span_grid)
                valid_span = (ue_vals > us_val + min_span) & (ue_vals <= (pw - 4.0))
                if not np.any(valid_span):
                    continue
                ue_sub = ue_vals[valid_span]
                te_vec = np.tan((ue_sub - uc) / focal_s)
                alphas = (te_vec - ts) / L_mm  # (M,)

                ur = uc + focal_s * np.arctan(alphas[:, None] * rx[None, :] + ts)  # (M, N)
                sr = np.interp(ur, xs_idx, sig_med)
                if ex.size > 0:
                    ue_p = uc + focal_s * np.arctan(alphas[:, None] * ex[None, :] + ts)
                    se = np.interp(ue_p, xs_idx, sig_med)
                    scores = np.mean(sr, axis=1) - 1.15 * np.mean(se, axis=1)
                else:
                    scores = np.mean(sr, axis=1)

                # keep the few best spans per start (distinct basins), not only the single best
                top_k = np.argsort(scores)[-3:]
                for idx_best in top_k:
                    coarse_hits.append((float(scores[idx_best]), float(uc), float(us_val), float(ue_sub[idx_best]), float(focal_s)))

        if not coarse_hits:
            continue

        # Refine top-2 distinct coarse basins so a nearby periodic alias cannot beat the true global match
        coarse_hits.sort(key=lambda item: item[0], reverse=True)
        top_seeds: list[tuple[float, float, float, float, float]] = []
        for item in coarse_hits:
            if all(abs(item[2] - s[2]) > 25.0 or abs(item[3] - s[3]) > 25.0 for s in top_seeds):
                top_seeds.append(item)
                if len(top_seeds) >= 6:
                    break

        f_lo, f_hi = 0.85 * float(focal_s), 1.15 * float(focal_s)

        def _make_loss(
            sig_arr: np.ndarray,
            rx_arr: np.ndarray = rx,
            ex_arr: np.ndarray = ex,
            f_min: float = f_lo,
            f_max: float = f_hi,
        ):
            def _loss(params: np.ndarray) -> float:
                uc, us, ue, fv = params
                if fv < f_min or fv > f_max or ue <= us + 1.1 * min_span or us < us_lo or us > us_hi or ue < ue_lo or ue > ue_hi:
                    return 10.0
                if uc < pw * 0.15 or uc > pw * 0.85:
                    return 10.0
                ts = np.tan((us - uc) / fv)
                te = np.tan((ue - uc) / fv)
                a = (te - ts) / L_mm
                ur = uc + fv * np.arctan(a * rx_arr + ts)
                if ur.min() < 1.0 or ur.max() >= pw - 2.0:
                    return 10.0
                sr = np.interp(ur, xs_idx, sig_arr)
                if ex_arr.size > 0:
                    ue_p = uc + fv * np.arctan(a * ex_arr + ts)
                    se = np.interp(ue_p, xs_idx, sig_arr)
                    return -(float(np.mean(sr)) - 1.15 * float(np.mean(se)))
                return -float(np.mean(sr))

            return _loss

        for seed in top_seeds:
            p0 = np.array(seed[1:], dtype=np.float64)
            r2 = minimize(_make_loss(sig_med), p0, method="Nelder-Mead", options={"maxiter": 250})
            r3 = minimize(_make_loss(sig_fine), r2.x, method="Nelder-Mead", options={"maxiter": 250})
            candidates.append((-float(r3.fun), bool(flipped), r3.x))

    if not candidates:
        return {"valid": False, "reason": "no_candidates"}

    def _finalize(best_score: float, best_flipped: bool, best_params: np.ndarray, slant_k: float) -> dict[str, Any]:
        uc, us, ue, fv = [float(v) for v in best_params]

        rx = (L_mm - model.rungs_mm)[::-1] if best_flipped else model.rungs_mm
        ex = (L_mm - model.empties_mm)[::-1] if best_flipped else model.empties_mm
        f_lo, f_hi = 0.85 * float(focal_s), 1.15 * float(focal_s)

        def _pattern_score(params: np.ndarray, sig_arr: np.ndarray) -> float:
            uc_p, us_p, ue_p, fv_p = [float(v) for v in params]
            ts_p = np.tan((us_p - uc_p) / fv_p)
            a_p = (np.tan((ue_p - uc_p) / fv_p) - ts_p) / L_mm
            sr_p = np.interp(uc_p + fv_p * np.arctan(a_p * rx + ts_p), xs_idx, sig_arr)
            if ex.size == 0:
                return float(np.mean(sr_p))
            se_p = np.interp(uc_p + fv_p * np.arctan(a_p * ex + ts_p), xs_idx, sig_arr)
            return float(np.mean(sr_p)) - 1.15 * float(np.mean(se_p))

        # Re-extract rod signal using refined optical center & focal length for final sub-pixel polish.
        # The re-extraction can pick a worse rod slant / vanishing point than the search signal; then a
        # correct match was scored on a degraded signal and rejected as invalid (0. nap/10:
        # 0.48 pattern score on the search signal, -0.02 on the re-extracted one). Keep the better one.
        sig_final_raw, slant_k_re, _ = extract_rung_rod_signal(pano_gray_s, pano_valid_s, rail_y_s, uc, fv, ps=ps)
        sig_final = gaussian_filter1d(sig_final_raw, sigma=0.9)
        sig_search = gaussian_filter1d(sig_raw, sigma=0.9)
        cur = np.array([uc, us, ue, fv], dtype=np.float64)
        if _pattern_score(cur, sig_search) > _pattern_score(cur, sig_final):
            sig_final = sig_search
        else:
            slant_k = slant_k_re

        def _polish_loss(params: np.ndarray) -> float:
            uc_p, us_p, ue_p, fv_p = params
            if fv_p < f_lo or fv_p > f_hi or ue_p <= us_p + 1.1 * min_span or us_p < us_lo or us_p > us_hi or ue_p < ue_lo or ue_p > ue_hi:
                return 10.0
            ts = np.tan((us_p - uc_p) / fv_p)
            te = np.tan((ue_p - uc_p) / fv_p)
            a = (te - ts) / L_mm
            ur = uc_p + fv_p * np.arctan(a * rx + ts)
            if ur.min() < 1.0 or ur.max() >= pw - 2.0:
                return 10.0
            sr = np.interp(ur, xs_idx, sig_final)
            if ex.size > 0:
                ue_arr = uc_p + fv_p * np.arctan(a * ex + ts)
                se = np.interp(ue_arr, xs_idx, sig_final)
                return -(float(np.mean(sr)) - 1.15 * float(np.mean(se)))
            return -float(np.mean(sr))

        r_pol = minimize(_polish_loss, np.array([uc, us, ue, fv]), method="Nelder-Mead", options={"maxiter": 200})
        if -float(r_pol.fun) >= best_score - 0.02:
            uc, us, ue, fv = [float(v) for v in r_pol.x]

        ts = float(np.tan((us - uc) / fv))
        te = float(np.tan((ue - uc) / fv))
        alpha = (te - ts) / L_mm
        beta = ts

        reg: dict[str, Any] = {
            "valid": False,
            "flipped": best_flipped,
            "u_c_s": uc,
            "u_start_s": us,
            "u_end_s": ue,
            "focal_s": fv,
            "alpha": alpha,
            "beta": beta,
            "slant_k": slant_k,
            "length_mm": L_mm,
            "width_mm": float(model.width_mm),
            "start_gate_x_mm": float(model.start_gate_x_mm),
            "end_gate_x_mm": float(model.end_gate_x_mm),
            "model_name": model.name,
            "source_path": model.source_path,
        }

        # Evaluate per-rung match scores and local peak residuals within +/- 5 px (0.5x scale)
        rung_entries: list[dict[str, Any]] = []
        residuals_px: list[float] = []
        residuals_mm: list[float] = []
        hit_scores: list[float] = []
        search_rad = max(4, int(round(5.0 * (ps / 0.5))))

        for r_id, x_mm, gap_mm in zip(
            model.rung_ids.tolist(), model.rungs_mm.tolist(), model.gaps_mm.tolist(), strict=True
        ):
            u_pred = float(x_mm_to_u_s(reg, x_mm))
            u_int = int(np.clip(round(u_pred), 0, pw - 1))
            hit = float(np.interp(u_pred, xs_idx, sig_final))
            hit_scores.append(hit)

            w0 = max(0, u_int - search_rad)
            w1 = min(pw, u_int + search_rad + 1)
            local_win = sig_final[w0:w1]
            if local_win.size > 0 and float(np.max(local_win)) >= 0.20:
                pk_idx = w0 + int(np.argmax(local_win))
                err_px = abs(float(pk_idx) - u_pred)
                ppm_1x = max(0.5, float(local_px_per_mm_1x(reg, u_pred)))
                residuals_px.append(err_px)
                residuals_mm.append(err_px * 2.0 / ppm_1x)

            rung_entries.append(
                {
                    "id": int(r_id),
                    "x_mm": round(float(x_mm), 2),
                    "gap_from_prev_mm": round(float(gap_mm), 2),
                    "u_s": round(u_pred, 2),
                    "rail_y_s": round(float(np.interp(u_pred, xs_idx, rail_y_s)), 2),
                    "hit_score": round(hit, 3),
                }
            )

        matched_rungs = int(sum(1 for h_s in hit_scores if h_s >= 0.22))
        if model.empties_mm.size > 0:
            u_empties = np.array([x_mm_to_u_s(reg, ex_v) for ex_v in model.empties_mm], dtype=np.float64)
            empty_scores = np.interp(u_empties, xs_idx, sig_final)
            clean_empties = int(np.sum(empty_scores < 0.25))
            mean_empty = float(np.mean(empty_scores))
        else:
            clean_empties = 0
            mean_empty = 0.0

        mean_rung = float(np.mean(hit_scores)) if hit_scores else 0.0
        confidence = mean_rung - mean_empty
        med_res_mm = float(np.median(residuals_mm)) if residuals_mm else 99.9
        med_res_px = float(np.median(residuals_px)) if residuals_px else 99.9

        n_rungs = len(model.rungs_mm)
        n_empties = len(model.empties_mm)
        std_ok = (
            confidence >= 0.16
            and matched_rungs >= int(np.ceil(0.60 * n_rungs))
            and (n_empties == 0 or clean_empties >= int(np.ceil(0.60 * n_empties)))
        )
        high_conf_partial_ok = (
            confidence >= 0.24
            and matched_rungs >= int(np.ceil(0.50 * n_rungs))
            and (n_empties > 0 and clean_empties >= int(np.ceil(0.80 * n_empties)))
        )
        is_valid = (std_ok or high_conf_partial_ok) and med_res_mm <= 3.0

        reg.update(
            {
                "valid": bool(is_valid),
                "confidence": round(confidence, 3),
                "mean_rung_signal": round(mean_rung, 3),
                "mean_empty_signal": round(mean_empty, 3),
                "matched_rungs": matched_rungs,
                "total_rungs": n_rungs,
                "clean_empties": clean_empties,
                "total_empties": n_empties,
                "median_residual_px": round(med_res_px, 2),
                "median_residual_mm": round(med_res_mm, 2),
                "start_gate_u_s": round(float(x_mm_to_u_s(reg, model.start_gate_x_mm)), 2),
                "end_gate_u_s": round(float(x_mm_to_u_s(reg, model.end_gate_x_mm)), 2),
                "rungs": rung_entries,
            }
        )
        return reg

    def _rank_key(c: tuple[float, bool, np.ndarray]) -> float:
        key = c[0]
        if preferred_flipped is not None and bool(c[1]) != bool(preferred_flipped):
            key -= ORIENT_PENALTY
        if traj_pred is not None:
            dev = (abs(float(c[2][1]) - traj_pred[0]) + abs(float(c[2][2]) - traj_pred[1])) / traj_pred[2]
            key -= TRAJ_PENALTY * dev
        return key

    ranked = sorted(candidates, key=_rank_key, reverse=True)
    margin = None
    for c in ranked[1:]:
        if abs(float(c[2][1]) - float(ranked[0][2][1])) > 12.0 or abs(float(c[2][2]) - float(ranked[0][2][2])) > 12.0:
            margin = round(_rank_key(ranked[0]) - _rank_key(c), 3)
            break
    result = None
    for sc, fl, prm in ranked[:4]:
        cand = _finalize(sc, fl, prm, slant_k)
        if result is None:
            result = cand
        if cand.get("valid"):
            result = cand
            break
    result["candidate_margin"] = margin
    if traj_pred is not None:
        result["trajectory_u_s"] = [round(float(trajectory_u_s[0]), 1), round(float(trajectory_u_s[1]), 1)]
        result["trajectory_dev"] = round(
            (abs(result["u_start_s"] - traj_pred[0]) + abs(result["u_end_s"] - traj_pred[1])) / traj_pred[2], 3
        )
    return result


def x_mm_to_ortho_x(ortho_info: dict[str, Any], x_mm: float | np.ndarray) -> float | np.ndarray:
    """Convert physical ladder X (mm) into orthographic panorama pixel X."""
    ppm = float(ortho_info["px_per_mm"])
    if ortho_info["flipped"]:
        # Visual left-to-right preserves video direction (end gate on left, start gate on right)
        x_disp = float(ortho_info["x_max_mm"]) - x_mm
    else:
        x_disp = x_mm - float(ortho_info["x_min_mm"])
    out = x_disp * ppm
    return float(out) if np.isscalar(x_mm) else out


def build_orthographic_ladder_panorama(
    pano_bg_s: np.ndarray,
    pano_valid_s: np.ndarray,
    rail_y_s: np.ndarray,
    reg: dict[str, Any],
    px_per_mm: float = 4.0,
    pad_x_mm: float = 65.0,
    top_mm: float = 90.0,
    bot_mm: float = 70.0,
) -> dict[str, Any]:
    """Remap the cylindrical panorama onto a straight, millimeter-accurate orthographic canvas."""
    length_mm = float(reg["length_mm"])
    x_min_mm = -float(pad_x_mm)
    x_max_mm = length_mm + float(pad_x_mm)
    total_w_mm = x_max_mm - x_min_mm
    total_h_mm = float(top_mm) + float(bot_mm)

    out_w = max(200, int(round(total_w_mm * px_per_mm)))
    out_h = max(120, int(round(total_h_mm * px_per_mm)))

    cols = np.arange(out_w, dtype=np.float64)
    if reg["flipped"]:
        x_mm_cols = x_max_mm - (cols / px_per_mm)
    else:
        x_mm_cols = x_min_mm + (cols / px_per_mm)

    u_s_cols = x_mm_to_u_s(reg, x_mm_cols)
    pw_s = pano_bg_s.shape[1]
    ph_s = pano_bg_s.shape[0]
    xs_u = np.arange(pw_s, dtype=np.float64)
    rail_cols = np.interp(np.clip(u_s_cols, 0.0, float(pw_s - 1)), xs_u, rail_y_s)
    local_ppm_s = np.maximum(0.25, 0.5 * local_px_per_mm_1x(reg, u_s_cols))

    rows = np.arange(out_h, dtype=np.float64)
    z_mm_rows = float(top_mm) - (rows / px_per_mm)  # +top_mm at top, 0 at front rail, -bot_mm below
    rail_row_px = float(top_mm) * px_per_mm

    map_x = np.broadcast_to(u_s_cols[None, :], (out_h, out_w)).astype(np.float32)
    map_y = (rail_cols[None, :] - z_mm_rows[:, None] * local_ppm_s[None, :]).astype(np.float32)

    ortho_bg = cv2.remap(
        pano_bg_s,
        map_x,
        map_y,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(238, 240, 244),
    )
    ortho_valid = cv2.remap(
        pano_valid_s,
        map_x,
        map_y,
        interpolation=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    in_bounds = (
        (map_x >= 0.0)
        & (map_x <= float(pw_s - 1))
        & (map_y >= 0.0)
        & (map_y <= float(ph_s - 1))
        & (ortho_valid > 0)
    )
    ortho_bg[~in_bounds] = (238, 240, 244)

    ortho_vis = ortho_bg.copy()
    ortho_info = {
        "ortho_bg": ortho_bg,
        "ortho_vis": ortho_vis,
        "ortho_valid": in_bounds.astype(np.uint8) * 255,
        "px_per_mm": float(px_per_mm),
        "x_min_mm": x_min_mm,
        "x_max_mm": x_max_mm,
        "top_mm": float(top_mm),
        "bot_mm": float(bot_mm),
        "rail_y_px": rail_row_px,
        "flipped": bool(reg["flipped"]),
    }

    # Draw straight horizontal rail (Z = 0 mm) & fault line
    ry_i = int(round(rail_row_px))
    fy_i = int(round(rail_row_px + 4.0 * px_per_mm * 0.45))
    cv2.line(ortho_vis, (0, ry_i), (out_w - 1, ry_i), (255, 200, 0), 1, cv2.LINE_AA)
    cv2.line(ortho_vis, (0, fy_i), (out_w - 1, fy_i), (0, 0, 255), 2, cv2.LINE_AA)

    # Draw calibrated rungs (#1..#30)
    for r in reg["rungs"]:
        rx = int(round(x_mm_to_ortho_x(ortho_info, float(r["x_mm"]))))
        if 0 <= rx < out_w:
            color = (245, 195, 50) if float(r["hit_score"]) >= 0.22 else (140, 140, 160)
            cv2.line(ortho_vis, (rx, max(0, ry_i - int(18 * px_per_mm))), (rx, ry_i + 6), color, 1, cv2.LINE_AA)
            label_y = ry_i + (24 if (r["id"] % 2 == 1) else 38)
            cv2.putText(
                ortho_vis,
                f"#{r['id']}",
                (rx - 10, min(out_h - 32, label_y)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (20, 40, 70),
                1,
                cv2.LINE_AA,
            )

    # Start & End Gates
    sx = int(round(x_mm_to_ortho_x(ortho_info, float(reg["start_gate_x_mm"]))))
    ex = int(round(x_mm_to_ortho_x(ortho_info, float(reg["end_gate_x_mm"]))))
    cv2.line(ortho_vis, (sx, 14), (sx, out_h - 32), (40, 185, 60), 2, cv2.LINE_AA)
    cv2.putText(ortho_vis, "START (0mm)", (max(8, sx - 42), 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (20, 140, 40), 2)
    cv2.line(ortho_vis, (ex, 14), (ex, out_h - 32), (50, 50, 225), 2, cv2.LINE_AA)
    cv2.putText(
        ortho_vis,
        f"CEL ({reg['end_gate_x_mm']:.1f}mm)",
        (max(8, min(out_w - 140, ex - 45)), 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (40, 40, 200),
        2,
    )

    # Millimeter ruler along bottom edge
    ruler_y = out_h - 24
    cv2.rectangle(ortho_vis, (0, ruler_y - 4), (out_w, out_h), (245, 247, 250), -1)
    cv2.line(ortho_vis, (0, ruler_y - 4), (out_w, ruler_y - 4), (160, 170, 185), 1)
    for mm_tick in range(0, int(round(length_mm)) + 1, 10):
        tx = int(round(x_mm_to_ortho_x(ortho_info, float(mm_tick))))
        if 0 <= tx < out_w:
            major = (mm_tick % 50 == 0)
            cv2.line(ortho_vis, (tx, ruler_y - 4), (tx, ruler_y + (7 if major else 3)), (40, 50, 70), 1)
            if major:
                cv2.putText(ortho_vis, str(mm_tick), (tx - 10, out_h - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (30, 40, 60), 1)

    summary = (
        f"Calibrated Ortho ({px_per_mm:.1f} px/mm) | "
        f"Rungs: {reg['matched_rungs']}/{reg['total_rungs']} | "
        f"Empty: {reg['clean_empties']}/{reg['total_empties']} | "
        f"Res: {reg['median_residual_mm']:.2f}mm | "
        f"f1x={2.0 * reg['focal_s']:.0f}px"
    )
    cv2.putText(ortho_vis, summary, (12, out_h - 32), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (25, 35, 55), 1, cv2.LINE_AA)

    return ortho_info
