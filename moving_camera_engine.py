"""
Moving-camera (panning side-view .MTS) and overhead perspective (felulrol.MOV)
kinematic & foot-fault analysis engine for MouseAnalyzer PRO.

Exports results compatible with MouseTracker.PerVideoIDTrackerApp._export_worker
and the 42-column Minden_Egyed_Meresi_Adatai.csv schema.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Callable, Optional

import cv2
import numpy as np

try:
    import ladder_geometry as lg_mod
except ImportError:
    lg_mod = None

logger = logging.getLogger("MouseTracker.MovingCamera")
SCALE_SOURCE_GATE = "kapu"  # measured from the gate-to-gate span of the runs
SCALE_SOURCE_FALLBACK = "tartalek_40"  # nothing to measure from: a fixed 40 px/cm

MOVING_VIDEO_EXTS = (".mts", ".m2ts")


def needs_deinterlace(video_path: str) -> bool:
    """Returns True for interlaced AVCHD transport stream containers (.mts/.m2ts)."""
    return os.path.splitext(str(video_path or ""))[1].lower() in MOVING_VIDEO_EXTS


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


def deinterlace_frame(bgr: np.ndarray) -> np.ndarray:
    """
    Blend-deinterlaces even/odd scanlines to eliminate 1080i combing artifacts
    on moving paws, rungs, and background textures while preserving shape.
    """
    if bgr is None or bgr.ndim < 2 or bgr.shape[0] < 4:
        return bgr
    h, w = bgr.shape[:2]
    even = bgr[0::2]
    odd = bgr[1::2]
    m = min(even.shape[0], odd.shape[0])
    blended = cv2.addWeighted(even[:m], 0.5, odd[:m], 0.5, 0.0)
    return cv2.resize(blended, (w, h), interpolation=cv2.INTER_LINEAR)


def compute_skin_chromaticity_fallback(crop_bgr: np.ndarray) -> Optional[np.ndarray]:
    """Pure-NumPy/OpenCV fallback for pink-paw chromaticity scoring."""
    if crop_bgr is None or crop_bgr.ndim != 3 or crop_bgr.shape[2] < 3:
        return None
    lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB)
    sub = crop_bgr[::8, ::8].astype(np.float32)
    raw_rg_sub = sub[:, :, 2] - sub[:, :, 1]
    raw_rb_sub = sub[:, :, 2] - sub[:, :, 0]
    amb_rg = max(0.0, float(np.median(raw_rg_sub)) * 0.70)
    amb_rb = max(0.0, float(np.median(raw_rb_sub)) * 0.70)
    amb_a = max(0.0, float(np.median(lab[::8, ::8, 1].astype(np.float32) - 128.0)) * 0.75)

    bgr_f = crop_bgr.astype(np.float32)
    ex_rg = np.maximum(0.0, (bgr_f[:, :, 2] - bgr_f[:, :, 1]) - amb_rg)
    ex_rb = np.maximum(0.0, (bgr_f[:, :, 2] - bgr_f[:, :, 0]) - amb_rb)
    a_star = lab[:, :, 1].astype(np.float32) - 128.0
    b_star = lab[:, :, 2].astype(np.float32) - 128.0
    b_excess = np.maximum(0.0, b_star - 10.0)
    bio_a = np.maximum(0.0, (a_star - amb_a) - 0.25 * b_excess)
    out = 0.65 * ex_rg + 0.40 * ex_rb + 0.85 * bio_a
    return cv2.GaussianBlur(out, (3, 3), 0)


class DynamicLadderLineEstimator:
    """
    Estimates the per-frame curved quadratic bottom rail / rung line
    y_rail(x) = c2 * x_n^2 + c1 * x_n + c0 + local_dy
    where x_n = (x - 0.5*w) / (0.5*w) in [-1, 1], adapting to lens curvature
    and oblique camera angles as the camera pans.
    """

    def __init__(self, frame_h: int = 1080, frame_w: int = 1440):
        self.frame_h = max(64, int(frame_h))
        self.frame_w = max(64, int(frame_w))
        self.c2 = 0.0
        self.c1 = 0.0
        self.c0 = float(self.frame_h) * 0.56
        self.local_dy = 0.0
        self.initialized = False
        self._k_bh = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 13))

    @property
    def slope(self) -> float:
        return self.c1 / max(1.0, 0.5 * self.frame_w)

    @property
    def intercept(self) -> float:
        return self.c0 - self.slope * (0.5 * self.frame_w) + self.local_dy

    def poly_coeffs(self) -> tuple[float, float, float, float]:
        return (float(self.c2), float(self.c1), float(self.c0), float(self.local_dy))

    def _eval_curve(self, x: float, include_local: bool = True) -> float:
        half_w = max(1.0, 0.5 * self.frame_w)
        xn = (float(x) - half_w) / half_w
        y = self.c2 * (xn * xn) + self.c1 * xn + self.c0
        if include_local:
            y += self.local_dy
        return float(y)

    def update(self, gray: np.ndarray, mouse_bbox: Optional[tuple] = None) -> tuple[float, float]:
        h, w = gray.shape[:2]
        self.frame_h, self.frame_w = h, w
        y_min = int(h * 0.24)
        y_max = int(h * 0.78)
        if y_max <= y_min + 24:
            return self.slope, self.intercept

        band = gray[y_min:y_max, :]
        blackhat = cv2.morphologyEx(band, cv2.MORPH_BLACKHAT, self._k_bh)
        sobel_x = cv2.convertScaleAbs(cv2.Sobel(band, cv2.CV_32F, 1, 0, ksize=3))
        energy = cv2.addWeighted(blackhat, 0.65, sobel_x, 0.35, 0)

        # Mask out mouse region (plus horizontal margin) so the body doesn't bias the rail fit
        if mouse_bbox is not None:
            mx, my, mw, mh = [int(v) for v in mouse_bbox]
            x_lo = max(0, mx - 20)
            x_hi = min(w, mx + mw + 20)
            y_lo = max(0, my - y_min - 16)
            y_hi = min(y_max - y_min, my + mh - y_min + 12)
            if x_hi > x_lo and y_hi > y_lo:
                energy[y_lo:y_hi, x_lo:x_hi] = 0

        n_slices = 18
        slice_w = max(20, w // n_slices)
        xs_pts = []
        ys_pts = []

        for s_idx in range(n_slices):
            sx1 = s_idx * slice_w
            sx2 = w if s_idx == n_slices - 1 else min(w, sx1 + slice_w)
            if sx2 - sx1 < 12:
                continue
            sl = energy[:, sx1:sx2]
            row_e = np.mean(sl, axis=1)
            k_len = max(5, int(h * 0.025) | 1)
            row_sm = np.convolve(row_e, np.ones(k_len, dtype=np.float32) / k_len, mode="same")
            peak_val = float(np.max(row_sm))
            if peak_val < 6.0:
                continue
            cy_rel = int(np.argmax(row_sm))
            below_thresh = np.where(row_sm[cy_rel:] < peak_val * 0.42)[0]
            if len(below_thresh) > 0:
                bot_rel = cy_rel + min(int(below_thresh[0]), max(12, int(h * 0.055)))
            else:
                bot_rel = min(len(row_sm) - 1, cy_rel + max(8, int(h * 0.028)))
            xs_pts.append(0.5 * (sx1 + sx2))
            ys_pts.append(float(y_min + bot_rel))

        if len(xs_pts) < 4:
            return self.slope, self.intercept

        xs_arr = np.asarray(xs_pts, dtype=np.float64)
        ys_arr = np.asarray(ys_pts, dtype=np.float64)
        half_w = max(1.0, 0.5 * w)
        xn_arr = (xs_arr - half_w) / half_w

        # Robust initial linear filter (Theil-Sen) to prune stray start/goal box outliers
        slopes = []
        for i in range(len(xs_arr)):
            for j in range(i + 1, len(xs_arr)):
                dx = xn_arr[j] - xn_arr[i]
                if abs(dx) >= 0.12:
                    slopes.append((ys_arr[j] - ys_arr[i]) / dx)
        if not slopes:
            return self.slope, self.intercept

        lin_c1 = float(np.clip(np.median(slopes), -0.22 * h, 0.22 * h))
        lin_c0 = float(np.median(ys_arr - lin_c1 * xn_arr))
        inl = np.abs((lin_c1 * xn_arr + lin_c0) - ys_arr) <= max(24.0, 0.025 * h)
        if int(np.count_nonzero(inl)) < 4:
            inl = np.ones(len(xs_arr), dtype=bool)

        x_span = float(xs_arr[inl].max() - xs_arr[inl].min()) if np.any(inl) else 0.0
        if int(np.count_nonzero(inl)) >= 6 and x_span >= 0.45 * w:
            p2 = np.polyfit(xn_arr[inl], ys_arr[inl], 2)
            # Second-pass tighter inlier refit around quadratic curve
            pred2 = p2[0] * (xn_arr ** 2) + p2[1] * xn_arr + p2[2]
            inl2 = np.abs(pred2 - ys_arr) <= max(18.0, 0.02 * h)
            if int(np.count_nonzero(inl2)) >= 6 and float(xs_arr[inl2].max() - xs_arr[inl2].min()) >= 0.45 * w:
                p2 = np.polyfit(xn_arr[inl2], ys_arr[inl2], 2)
            cand_c2 = float(np.clip(p2[0], -0.08 * h, 0.08 * h))
            cand_c1 = float(np.clip(p2[1], -0.22 * h, 0.22 * h))
            cand_c0 = float(p2[2])
        else:
            p1 = np.polyfit(xn_arr[inl], ys_arr[inl], 1)
            cand_c2 = 0.0
            cand_c1 = float(np.clip(p1[0], -0.22 * h, 0.22 * h))
            cand_c0 = float(p1[1])

        if not self.initialized:
            self.c2, self.c1, self.c0 = cand_c2, cand_c1, cand_c0
            self.initialized = True
        else:
            if abs(cand_c0 - self.c0) <= max(35.0, 0.05 * h):
                alpha = 0.35
                self.c2 = (1.0 - alpha) * self.c2 + alpha * cand_c2
                self.c1 = (1.0 - alpha) * self.c1 + alpha * cand_c1
                self.c0 = (1.0 - alpha) * self.c0 + alpha * cand_c0

        # Local mouse-neighborhood rail anchor so fault curve hugs rungs directly under paws
        target_local_dy = 0.0
        if mouse_bbox is not None:
            mcx = mouse_bbox[0] + 0.5 * mouse_bbox[2]
            near_mask = np.abs(xs_arr - mcx) <= 260.0
            if int(np.count_nonzero(near_mask)) >= 2:
                near_errs = []
                for x_s, y_s in zip(xs_arr[near_mask], ys_arr[near_mask], strict=False):
                    near_errs.append(float(y_s) - self._eval_curve(float(x_s), include_local=False))
                target_local_dy = float(np.clip(np.median(near_errs), -18.0, 18.0))
        self.local_dy = 0.55 * self.local_dy + 0.45 * target_local_dy

        return self.slope, self.intercept

    def rail_y_at(self, x: float) -> float:
        return self._eval_curve(x, include_local=True)

    def fault_y_at(self, x: float, fault_offset_px: float = 14.0) -> float:
        return self.rail_y_at(x) + float(fault_offset_px)

    def fault_curve(self, width: int, fault_offset_px: float = 14.0) -> np.ndarray:
        half_w = max(1.0, 0.5 * self.frame_w)
        xs = np.arange(width, dtype=np.float64)
        xn = (xs - half_w) / half_w
        vals = self.c2 * (xn * xn) + self.c1 * xn + self.c0 + self.local_dy + float(fault_offset_px)
        return np.clip(np.round(vals), 10, self.frame_h - 4).astype(np.int32)


def eval_fault_curve_poly(poly: list[float] | tuple[float, ...], width: int, frame_h: int = 1080) -> np.ndarray:
    """Evaluates serialized [c2, c1, c0, local_dy, fault_offset_px, orig_fw] across x=0..width-1."""
    c2, c1, c0, local_dy, fault_off, orig_fw = [float(v) for v in poly[:6]]
    half_w = max(1.0, 0.5 * orig_fw)
    xs = np.arange(width, dtype=np.float64)
    xn = (xs - half_w) / half_w
    vals = c2 * (xn * xn) + c1 * xn + c0 + local_dy + fault_off
    return np.clip(np.round(vals), 4, frame_h - 4).astype(np.int32)


def estimate_local_rung_pitch(
    gray: np.ndarray,
    rail_estimator: DynamicLadderLineEstimator,
    mouse_bbox: Optional[tuple] = None,
    prev_pitch: Optional[float] = None,
) -> Optional[float]:
    """
    Estimates local pixel spacing between adjacent ladder rungs along the curved rail
    via 1D autocorrelation, enabling perspective-foreshortening compensation during panning.
    """
    h, w = gray.shape[:2]
    x_lo = int(round(w * 0.10))
    x_hi = int(round(w * 0.90))
    sw = x_hi - x_lo
    if sw < 140:
        return prev_pitch

    xs = np.arange(x_lo, x_hi, dtype=np.float32)
    rail_ys = np.array([rail_estimator.rail_y_at(float(x)) for x in xs], dtype=np.float32)
    dys = np.arange(-18, 10, dtype=np.float32)[:, None]
    map_x = np.broadcast_to(xs[None, :], (dys.shape[0], sw)).astype(np.float32)
    map_y = np.clip(rail_ys[None, :] + dys, 0.0, float(h - 1)).astype(np.float32)
    strip = cv2.remap(gray, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    bh = cv2.morphologyEx(strip, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
    sig = np.mean(bh, axis=0).astype(np.float64)
    valid = np.ones(sw, dtype=bool)
    if mouse_bbox is not None:
        mx, _my, mw, _mh = mouse_bbox
        m1 = max(0, int(mx - 15) - x_lo)
        m2 = min(sw, int(mx + mw + 15) - x_lo)
        if m2 > m1:
            valid[m1:m2] = False

    if int(np.count_nonzero(valid)) < 120:
        return prev_pitch

    sig_v = sig.copy()
    mean_v = float(np.mean(sig_v[valid]))
    sig_v = np.where(valid, sig_v - mean_v, 0.0)
    energy0 = float(np.sum(sig_v * sig_v))
    if energy0 <= 1e-6:
        return prev_pitch

    best_lag = None
    best_corr = 0.15
    for lag in range(20, min(96, sw // 2)):
        num = float(np.sum(sig_v[:-lag] * sig_v[lag:]))
        denom = float(np.sqrt(np.sum(sig_v[:-lag] ** 2) * np.sum(sig_v[lag:] ** 2)))
        if denom > 1e-6:
            corr = num / denom
            if corr > best_corr:
                best_corr = corr
                best_lag = float(lag)

    if best_lag is None:
        return prev_pitch
    if prev_pitch is not None and 20.0 <= prev_pitch <= 95.0:
        if abs(best_lag - prev_pitch) > 28.0:
            return prev_pitch
        return 0.85 * float(prev_pitch) + 0.15 * best_lag
    return best_lag


def detect_vertical_red_line(frame_bgr: np.ndarray) -> Optional[tuple[int, float, int]]:
    """
    Detects a narrow vertical red start/finish marker line drawn on white paper tape.
    Rejects wide brown cardboard tubes and red clothing using hue + dual-flank checks.
    Returns (x_px, score, v_span_px) or None.
    """
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] < 3:
        return None
    h, w = frame_bgr.shape[:2]
    y1, y2 = int(h * 0.08), int(h * 0.65)
    if y2 <= y1 + 30:
        return None

    band = frame_bgr[y1:y2, :, :3]
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    gray_band = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
    b = band[:, :, 0].astype(np.int16)
    g = band[:, :, 1].astype(np.int16)
    r = band[:, :, 2].astype(np.int16)
    redness = r - np.maximum(g, b)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]

    is_red = (redness >= 16) & (sat >= 28) & ((hue <= 12) | (hue >= 165))
    col_cnt = is_red.sum(axis=0).astype(np.float32)
    col_sum = np.where(is_red, redness, 0).sum(axis=0).astype(np.float32)
    sm = np.convolve(col_sum, np.ones(5, dtype=np.float32) / 5.0, mode="same")

    best = None
    best_sc = 0.0
    tmp = sm.copy()
    for _ in range(5):
        px = int(np.argmax(tmp))
        sc = float(tmp[px])
        if sc < 900.0:
            break
        tmp[max(0, px - 25) : min(w, px + 26)] = 0.0

        strip_rows = is_red[:, max(0, px - 3) : min(w, px + 4)].any(axis=1)
        v_span = int(strip_rows.sum())
        min_span = 60 if (px <= 60 or px >= w - 60) else 85
        if v_span < min_span:
            continue

        # Dual-flank white-paper check: every in-bounds flank at +/-24px must be bright & non-red
        flanks_checked = 0
        flanks_ok = True
        for dx_f in (-24, 24):
            fx_c = px + dx_f
            if 6 <= fx_c <= w - 7:
                flanks_checked += 1
                fx1, fx2 = fx_c - 6, fx_c + 7
                f_red = float(np.mean(np.maximum(0, redness[:, fx1:fx2])))
                f_gray = float(np.median(gray_band[:, fx1:fx2]))
                if f_red >= 8.5 or f_gray <= 135.0:
                    flanks_ok = False
                    break
        if flanks_checked == 0 or not flanks_ok:
            continue

        wide_red = int((col_cnt[max(0, px - 24) : min(w, px + 25)] >= 35).sum())
        if wide_red > 22:
            continue

        if sc > best_sc:
            best_sc = sc
            best = (px, sc, v_span)

    return best


class CameraPanOdometry:
    """
    Estimates frame-to-frame camera translation (dx_cam, dy_cam) using Lucas-Kanade
    optical flow on static background & ladder features while masking out the mouse
    and high-saturation clothing/gloves.
    """

    def __init__(self, scale: float = 0.5):
        self.scale = float(scale)
        self.prev_gray: Optional[np.ndarray] = None
        self.cum_cam_x = 0.0
        self.cum_cam_y = 0.0
        self.lk_params = dict(
            winSize=(25, 25),
            maxLevel=4,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )

    def reset(self):
        self.prev_gray = None
        self.cum_cam_x = 0.0
        self.cum_cam_y = 0.0

    def update(
        self,
        frame_bgr_or_gray: np.ndarray,
        mouse_bbox: Optional[tuple] = None,
        hsv_frame: Optional[np.ndarray] = None,
    ) -> tuple[float, float, float, float]:
        """
        Updates cumulative camera displacement and returns:
        (dx_cam_full, dy_cam_full, cum_cam_x_full, cum_cam_y_full).
        """
        if frame_bgr_or_gray.ndim == 3:
            gray_full = cv2.cvtColor(frame_bgr_or_gray, cv2.COLOR_BGR2GRAY)
        else:
            gray_full = frame_bgr_or_gray

        fh, fw = gray_full.shape[:2]
        sw = max(64, int(round(fw * self.scale)))
        sh = max(48, int(round(fh * self.scale)))
        gray_s = cv2.resize(gray_full, (sw, sh), interpolation=cv2.INTER_AREA)

        dx_cam = 0.0
        dy_cam = 0.0

        if self.prev_gray is not None and self.prev_gray.shape == gray_s.shape:
            mask = np.full((sh, sw), 255, dtype=np.uint8)
            mask[: int(sh * 0.16), :] = 0
            mask[int(sh * 0.90) :, :] = 0

            if mouse_bbox is not None:
                mx, my, mw, mh = mouse_bbox
                pad = 35
                x1 = max(0, int(round(mx * self.scale)) - pad)
                y1 = max(0, int(round(my * self.scale)) - 22)
                x2 = min(sw, int(round((mx + mw) * self.scale)) + pad)
                y2 = min(sh, int(round((my + mh) * self.scale)) + 28)
                if x2 > x1 and y2 > y1:
                    mask[y1:y2, x1:x2] = 0

            if hsv_frame is not None and hsv_frame.shape[:2] == (fh, fw):
                hsv_s = cv2.resize(hsv_frame, (sw, sh), interpolation=cv2.INTER_NEAREST)
                mask[hsv_s[:, :, 1] > 85] = 0

            pts = cv2.goodFeaturesToTrack(
                self.prev_gray, maxCorners=140, qualityLevel=0.02, minDistance=16, mask=mask
            )
            if pts is not None and len(pts) >= 8:
                nxt, st, _ = cv2.calcOpticalFlowPyrLK(
                    self.prev_gray, gray_s, pts, None, **self.lk_params
                )
                if nxt is not None and st is not None:
                    good = st.reshape(-1) == 1
                    if int(np.count_nonzero(good)) >= 6:
                        disp = (nxt[good] - pts[good]).reshape(-1, 2)
                        mdx = float(np.median(disp[:, 0]))
                        mdy = float(np.median(disp[:, 1]))
                        inl = np.hypot(disp[:, 0] - mdx, disp[:, 1] - mdy) < 3.5
                        if int(np.count_nonzero(inl)) >= 5:
                            # If world points move by +d in image, camera moved by -d in world
                            dx_cam = -float(np.median(disp[inl, 0])) / self.scale
                            dy_cam = -float(np.median(disp[inl, 1])) / self.scale

        self.cum_cam_x += dx_cam
        self.cum_cam_y += dy_cam
        self.prev_gray = gray_s
        return dx_cam, dy_cam, self.cum_cam_x, self.cum_cam_y


def build_cylindrical_maps(h: int, w: int, focal_px: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Precomputes inverse cylindrical remap tables (map_x, map_y) and an eroded valid interior mask
    for panning-camera footage recorded from a fixed tripod point.
    """
    ys, xs = np.indices((h, w), dtype=np.float32)
    cx, cy = 0.5 * float(w), 0.5 * float(h)
    f = max(200.0, float(focal_px))
    theta = (xs - cx) / f
    h_cyl = (ys - cy) / f
    cos_t = np.maximum(0.25, np.cos(theta))
    map_x = (f * np.tan(theta) + cx).astype(np.float32)
    map_y = (f * (h_cyl / cos_t) + cy).astype(np.float32)
    pad = max(4, int(round(min(h, w) * 0.012)))
    raw_valid = (
        (map_x >= float(pad))
        & (map_x <= float(w - 1 - pad))
        & (map_y >= float(pad))
        & (map_y <= float(h - 1 - pad))
    ).astype(np.uint8) * 255
    k_sz = max(5, int(round(min(h, w) * 0.015)) | 1)
    valid_mask = cv2.erode(raw_valid, np.ones((k_sz, k_sz), np.uint8), iterations=1)
    return map_x, map_y, valid_mask


def fit_panorama_rail_curve(
    pano_gray: np.ndarray,
    pano_valid: np.ndarray,
    rail_hints: Optional[list[tuple[float, float]]] = None,
) -> np.ndarray:
    """
    Fits a smooth global ladder-rail curve y_rail(u) across the clean mouse-free panorama
    background image using Pass-1 rung priors (when available) + vertical rung blackhat peaks
    with robust outlier pruning so cage bottoms/molding cannot pull the rail curve down.
    """
    ph, pw = pano_gray.shape[:2]
    if pw < 32 or ph < 32:
        return np.full(max(1, pw), 0.55 * float(ph), dtype=np.float64)

    half_w = max(1.0, 0.5 * pw)
    xs_u = np.arange(pw, dtype=np.float64)
    xn_u = (xs_u - half_w) / half_w

    y_lo = int(ph * 0.22)
    y_hi = int(ph * 0.85)
    prior_curve = None
    hint_xa: list[float] = []
    hint_ya: list[float] = []

    if rail_hints and len(rail_hints) >= 8:
        h_arr = np.array(rail_hints, dtype=np.float64)
        valid_h = (h_arr[:, 0] >= 0.0) & (h_arr[:, 0] < pw) & (h_arr[:, 1] >= y_lo) & (h_arr[:, 1] <= y_hi)
        h_arr = h_arr[valid_h]
        if len(h_arr) >= 8:
            hx_n = (h_arr[:, 0] - half_w) / half_w
            p_coeff = np.polyfit(hx_n, h_arr[:, 1], 2)
            p_res = np.abs(h_arr[:, 1] - np.polyval(p_coeff, hx_n))
            p_inl = p_res <= max(8.0, 2.5 * float(np.median(p_res)))
            if int(np.count_nonzero(p_inl)) >= 6:
                p_coeff = np.polyfit(hx_n[p_inl], h_arr[p_inl, 1], 2)
                prior_curve = np.clip(np.polyval(p_coeff, xn_u), float(y_lo), float(y_hi))
                hint_xa = h_arr[p_inl, 0].tolist()
                hint_ya = h_arr[p_inl, 1].tolist()

    bh = cv2.morphologyEx(
        pano_gray,
        cv2.MORPH_BLACKHAT,
        cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)),
    )

    n_slices = 28
    xs_fit = []
    ys_fit = []
    for s_idx in range(n_slices):
        x1 = int(pw * s_idx / n_slices)
        x2 = int(pw * (s_idx + 1) / n_slices)
        if x2 <= x1 + 6:
            continue
        xc_s = int(round(0.5 * (x1 + x2)))
        if prior_curve is not None:
            y_ref = float(prior_curve[min(pw - 1, max(0, xc_s))])
            sy_lo = max(y_lo, int(round(y_ref - 18.0)))
            sy_hi = min(y_hi, int(round(y_ref + 14.0)))
        else:
            sy_lo, sy_hi = y_lo, y_hi
        if sy_hi <= sy_lo + 12:
            continue

        col_val = pano_valid[sy_lo:sy_hi, x1:x2]
        if int(np.count_nonzero(col_val)) < (sy_hi - sy_lo) * max(3, (x2 - x1) // 3):
            continue
        strip_bh = np.where(col_val > 0, bh[sy_lo:sy_hi, x1:x2], 0.0)
        row_energy = np.mean(strip_bh, axis=1)
        if row_energy.size < 10:
            continue
        sm = np.convolve(row_energy, np.ones(5) / 5.0, mode="same")
        peak = float(np.max(sm))
        if peak < 1.8:
            continue
        band = np.where(sm >= peak * 0.42)[0]
        if band.size == 0:
            continue
        p_idx = int(np.argmax(sm))
        bot = p_idx
        thresh = peak * 0.38
        while bot + 1 < sm.size and sm[bot + 1] >= thresh and (bot - p_idx) < int(ph * 0.07):
            bot += 1
        xs_fit.append(0.5 * (x1 + x2))
        ys_fit.append(float(sy_lo + bot + 2.0))

    if prior_curve is not None and hint_xa:
        # Combine clean local Pass-1 anchors with panorama rung peaks for rock-solid global fit
        comb_x = np.array(xs_fit + hint_xa[:: max(1, len(hint_xa) // 24)], dtype=np.float64)
        comb_y = np.array(ys_fit + hint_ya[:: max(1, len(hint_ya) // 24)], dtype=np.float64)
        xa, ya = comb_x, comb_y
    elif len(xs_fit) >= 4:
        xa = np.array(xs_fit, dtype=np.float64)
        ya = np.array(ys_fit, dtype=np.float64)
    elif prior_curve is not None:
        return prior_curve
    else:
        return np.full(pw, 0.56 * float(ph), dtype=np.float64)

    deg = 2 if prior_curve is not None else (3 if len(xa) >= 8 else (2 if len(xa) >= 5 else 1))
    xn = (xa - half_w) / half_w
    coeffs = np.polyfit(xn, ya, deg)
    pred = np.polyval(coeffs, xn)
    res = np.abs(ya - pred)
    mad = float(np.median(res))
    inliers = res <= max(6.0, 2.4 * mad)
    if int(np.count_nonzero(inliers)) >= max(4, deg + 1):
        coeffs = np.polyfit(xn[inliers], ya[inliers], deg)

    curve = np.polyval(coeffs, xn_u)
    return np.clip(curve, float(y_lo), float(y_hi))


class CylindricalPanoramaBuilder:
    """
    Tripod cylindrical panorama stitcher using consecutive Lucas-Kanade optical flow
    plus loop-closed SIFT keyframe localization to eliminate drift across repeated runs.
    Operates at ps=0.5 for high throughput and stitches a clean mouse-free background canvas.
    """

    def __init__(self, frame_h: int, frame_w: int, focal_px: Optional[float] = None, ps: float = 0.5):
        self.fh = int(frame_h)
        self.fw = int(frame_w)
        self.ps = float(ps)
        self.hs = max(32, int(round(self.fh * self.ps)))
        self.ws = max(32, int(round(self.fw * self.ps)))
        self.focal_1x = float(focal_px) if focal_px is not None else 1850.0 * (self.fw / 1440.0)
        self.focal_s = self.focal_1x * self.ps

        self.map_x_1x, self.map_y_1x, self.valid_1x = build_cylindrical_maps(self.fh, self.fw, self.focal_1x)
        self.map_x_s, self.map_y_s, self.valid_s = build_cylindrical_maps(self.hs, self.ws, self.focal_s)

        self.sift = cv2.SIFT_create(nfeatures=500)
        self.bf = cv2.BFMatcher(cv2.NORM_L2)
        self.lk_params = dict(
            winSize=(25, 25),
            maxLevel=4,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )

        self.keyframes: list[dict] = []
        self.cur_x_s = 0.0
        self.cur_y_s = 0.0
        self.last_sift_x = 0.0
        self.last_sift_y = 0.0
        self.last_kf_idx = 0
        self.prev_gray_s: Optional[np.ndarray] = None
        self.prev_mask_s: Optional[np.ndarray] = None
        self.prev_sift_state: Optional[tuple[float, float, object, np.ndarray]] = None
        self.frame_counter = 0

        # Reservoir buckets keyed by spatial x bin (width 45 px at 0.5x) for clean median stitching
        self.bg_buckets: dict[int, list[dict]] = {}

    def warp_frame_1x(self, frame_bgr: np.ndarray) -> np.ndarray:
        return cv2.remap(
            frame_bgr, self.map_x_1x, self.map_y_1x, cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
        )

    def _build_bg_mask_s(
        self,
        cyl_s: np.ndarray,
        mouse_bbox_1x: Optional[tuple] = None,
        pad_x: int = 46,
        pad_y_top: int = 42,
        pad_y_bot: int = 68,
    ) -> np.ndarray:
        hsv_s = cv2.cvtColor(cyl_s, cv2.COLOR_BGR2HSV)
        gray_s = cv2.cvtColor(cyl_s, cv2.COLOR_BGR2GRAY)
        mask = self.valid_s.copy()
        mask[hsv_s[:, :, 1] > 80] = 0

        # Black-mouse fallback guard inside the central ladder band (above holding boxes & bedding)
        y_band0 = int(round(self.hs * 0.22))
        y_band1 = int(round(self.hs * 0.62))
        if y_band1 > y_band0 + 20:
            dark_body = cv2.morphologyEx(
                (gray_s[y_band0:y_band1, :] < 75).astype(np.uint8),
                cv2.MORPH_OPEN,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)),
            )
            if np.any(dark_body):
                dark_dil = cv2.dilate(
                    dark_body,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
                    iterations=1,
                )
                mask[y_band0:y_band1, :][dark_dil > 0] = 0

        if mouse_bbox_1x is not None:
            mx, my, mw, mh = mouse_bbox_1x
            x1 = max(0, int(np.floor((mx - pad_x) * self.ps)))
            y1 = max(0, int(np.floor((my - pad_y_top) * self.ps)))
            x2 = min(self.ws, int(np.ceil((mx + mw + pad_x) * self.ps)))
            y2 = min(self.hs, int(np.ceil((my + mh + pad_y_bot) * self.ps)))
            if x2 > x1 and y2 > y1:
                mask[y1:y2, x1:x2] = 0
        return mask

    def _match_descriptors(
        self,
        ref_kp,
        ref_des: Optional[np.ndarray],
        ref_px: float,
        ref_py: float,
        cur_kp,
        cur_des: Optional[np.ndarray],
        inlier_rad: float = 4.0,
    ) -> Optional[tuple[float, float, int, float]]:
        if ref_des is None or cur_des is None or len(ref_kp) < 10 or len(cur_kp) < 10:
            return None
        matches = self.bf.knnMatch(ref_des, cur_des, k=2)
        good = [m_n[0] for m_n in matches if len(m_n) == 2 and m_n[0].distance < 0.72 * m_n[1].distance]
        if len(good) < 8:
            return None
        pts1 = np.float32([ref_kp[m.queryIdx].pt for m in good])
        pts2 = np.float32([cur_kp[m.trainIdx].pt for m in good])
        dxy = pts1 - pts2
        best_inl = np.empty(0, dtype=np.int64)
        for k in range(len(dxy)):
            dist = np.hypot(dxy[:, 0] - dxy[k, 0], dxy[:, 1] - dxy[k, 1])
            inl = np.where(dist <= inlier_rad)[0]
            if inl.size > best_inl.size:
                best_inl = inl
        if best_inl.size < 8:
            return None
        dx = float(np.median(dxy[best_inl, 0]))
        dy = float(np.median(dxy[best_inl, 1]))
        err = float(np.median(np.hypot(dxy[best_inl, 0] - dx, dxy[best_inl, 1] - dy)))
        return ref_px + dx, ref_py + dy, int(best_inl.size), err

    def localize_and_add(
        self,
        cyl_1x: np.ndarray,
        mouse_bbox_1x: Optional[tuple] = None,
    ) -> tuple[float, float]:
        """
        Localizes cylindrical 1x frame in global 0.5x panorama coordinates and stores
        masked background samples for median panorama construction.
        """
        cyl_s = cv2.resize(cyl_1x, (self.ws, self.hs), interpolation=cv2.INTER_AREA)
        gray_s = cv2.cvtColor(cyl_s, cv2.COLOR_BGR2GRAY)
        mask_s = self._build_bg_mask_s(cyl_s, mouse_bbox_1x=mouse_bbox_1x)

        lk_ok = False
        if self.prev_gray_s is not None and self.prev_mask_s is not None:
            pts = cv2.goodFeaturesToTrack(
                self.prev_gray_s, maxCorners=200, qualityLevel=0.02, minDistance=14, mask=self.prev_mask_s
            )
            if pts is not None and len(pts) >= 8:
                nxt, st, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray_s, gray_s, pts, None, **self.lk_params)
                if nxt is not None and st is not None:
                    good = st.reshape(-1) == 1
                    if int(np.count_nonzero(good)) >= 6:
                        p0 = pts[good].reshape(-1, 2)
                        p1 = nxt[good].reshape(-1, 2)
                        ix = np.clip(np.round(p1[:, 0]).astype(int), 0, self.ws - 1)
                        iy = np.clip(np.round(p1[:, 1]).astype(int), 0, self.hs - 1)
                        keep = mask_s[iy, ix] > 0
                        if int(np.count_nonzero(keep)) >= 6:
                            dp = p1[keep] - p0[keep]
                            mdx = float(np.median(dp[:, 0]))
                            mdy = float(np.median(dp[:, 1]))
                            inl = np.hypot(dp[:, 0] - mdx, dp[:, 1] - mdy) <= 4.0
                            if int(np.count_nonzero(inl)) >= 5:
                                step_dx = -float(np.median(dp[inl, 0]))
                                step_dy = -float(np.median(dp[inl, 1]))
                                if abs(step_dx) < 180.0 and abs(step_dy) < 80.0:
                                    self.cur_x_s += step_dx
                                    self.cur_y_s += step_dy
                                    lk_ok = True

        dist_since_sift = float(np.hypot(self.cur_x_s - self.last_sift_x, self.cur_y_s - self.last_sift_y))
        need_sift = (
            not self.keyframes
            or (self.frame_counter % 4 == 0)
            or dist_since_sift >= 28.0
            or (not lk_ok)
        )

        if need_sift:
            kp, des = self.sift.detectAndCompute(gray_s, mask_s)
            if des is not None and len(kp) >= 12:
                if not self.keyframes:
                    self.keyframes.append({"pos_x": 0.0, "pos_y": 0.0, "kp": kp, "des": des})
                    self.cur_x_s = 0.0
                    self.cur_y_s = 0.0
                    self.last_kf_idx = 0
                else:
                    # Match closest existing keyframes first (plus global loop closure across all KFs)
                    kf_order = sorted(
                        range(len(self.keyframes)),
                        key=lambda j: np.hypot(
                            self.keyframes[j]["pos_x"] - self.cur_x_s,
                            self.keyframes[j]["pos_y"] - self.cur_y_s,
                        ),
                    )
                    best = None
                    for j in kf_order:
                        kf = self.keyframes[j]
                        res = self._match_descriptors(kf["kp"], kf["des"], kf["pos_x"], kf["pos_y"], kp, des)
                        if res is not None:
                            px, py, ninl, err = res
                            if err <= 2.8 and (best is None or ninl > best[2]):
                                best = (px, py, ninl, err, j)
                            if ninl >= 42 and err <= 1.8:
                                break

                    snapped = False
                    if best is not None and best[2] >= 12:
                        self.cur_x_s, self.cur_y_s, ninl_b, _err_b, best_j = best
                        self.last_kf_idx = best_j
                        snapped = True
                    elif (not lk_ok) and self.prev_sift_state is not None:
                        p_px, p_py, p_kp, p_des = self.prev_sift_state
                        p_res = self._match_descriptors(p_kp, p_des, p_px, p_py, kp, des)
                        if p_res is not None and p_res[2] >= 10:
                            self.cur_x_s, self.cur_y_s = p_res[0], p_res[1]
                            snapped = True

                    min_kf_dist = min(
                        float(np.hypot(self.cur_x_s - kf["pos_x"], self.cur_y_s - kf["pos_y"]))
                        for kf in self.keyframes
                    )
                    if min_kf_dist >= 95.0 and len(kp) >= 20 and (snapped or lk_ok):
                        self.keyframes.append({"pos_x": self.cur_x_s, "pos_y": self.cur_y_s, "kp": kp, "des": des})
                        self.last_kf_idx = len(self.keyframes) - 1

                self.last_sift_x = self.cur_x_s
                self.last_sift_y = self.cur_y_s
                self.prev_sift_state = (self.cur_x_s, self.cur_y_s, kp, des)

        # Keep diverse mouse-masked samples per spatial X bin (30 px @0.5x)
        b_id = int(round(self.cur_x_s / 30.0))
        bucket = self.bg_buckets.setdefault(b_id, [])
        if len(bucket) < 4:
            bucket.append({
                "pos_x": float(self.cur_x_s),
                "pos_y": float(self.cur_y_s),
                "cyl_s": cyl_s.copy(),
                "mask_s": mask_s.copy(),
            })
        elif len(bucket) < 10 and (self.frame_counter % 5 == 0):
            # Prefer frames with more valid background pixels or different mouse X
            cov = int(np.count_nonzero(mask_s))
            worst_i = min(range(len(bucket)), key=lambda idx_b: bucket[idx_b].get("cov", 0))
            if cov > bucket[worst_i].get("cov", 0):
                bucket[worst_i] = {
                    "pos_x": float(self.cur_x_s),
                    "pos_y": float(self.cur_y_s),
                    "cyl_s": cyl_s.copy(),
                    "mask_s": mask_s.copy(),
                    "cov": cov,
                }
        if bucket and "cov" not in bucket[-1]:
            bucket[-1]["cov"] = int(np.count_nonzero(mask_s))

        self.prev_gray_s = gray_s
        self.prev_mask_s = mask_s
        self.frame_counter += 1
        return float(self.cur_x_s), float(self.cur_y_s)

    def _refine_sample_offset(
        self,
        patch_gray: np.ndarray,
        patch_valid: np.ndarray,
        running_gray: np.ndarray,
        running_valid: np.ndarray,
        ox: int,
        oy: int,
        pw_s: int,
        ph_s: int,
    ) -> tuple[int, int]:
        """Refine integer (ox, oy) by +/- 3 px prioritizing the central ladder band."""
        band_y0 = int(round(self.hs * 0.24))
        band_y1 = int(round(self.hs * 0.78))
        best_dx, best_dy = 0, 0
        best_sad = 1e18

        def _score_shift(dx: int, dy: int) -> float:
            cx, cy = ox + dx, oy + dy
            y0 = max(0, cy)
            x0 = max(0, cx)
            y1 = min(ph_s, cy + self.hs)
            x1 = min(pw_s, cx + self.ws)
            if y1 <= y0 + 16 or x1 <= x0 + 16:
                return 1e18
            sy0, sx0 = y0 - cy, x0 - cx
            sy1, sx1 = sy0 + (y1 - y0), sx0 + (x1 - x0)

            ov = (patch_valid[sy0:sy1, sx0:sx1] > 0) & running_valid[y0:y1, x0:x1]
            # Focus alignment on the central ladder strip when enough overlap exists there
            if band_y1 > band_y0 + 10:
                sub_y0 = max(0, band_y0 - sy0)
                sub_y1 = min(ov.shape[0], band_y1 - sy0)
                if sub_y1 > sub_y0 + 8 and int(np.count_nonzero(ov[sub_y0:sub_y1, :])) >= 400:
                    pg = patch_gray[sy0 + sub_y0 : sy0 + sub_y1, sx0:sx1][ov[sub_y0:sub_y1, :]]
                    rg = running_gray[y0 + sub_y0 : y0 + sub_y1, x0:x1][ov[sub_y0:sub_y1, :]]
                    return float(np.mean(np.abs(pg - rg)))
            if int(np.count_nonzero(ov)) < 400:
                return 1e18
            return float(np.mean(np.abs(patch_gray[sy0:sy1, sx0:sx1][ov] - running_gray[y0:y1, x0:x1][ov])))

        # Coarse +/-2 step, then fine +/-1 around best
        for ddx in (-2, 0, 2):
            for ddy in (-2, 0, 2):
                sc = _score_shift(ddx, ddy)
                if sc < best_sad:
                    best_sad = sc
                    best_dx, best_dy = ddx, ddy

        base_dx, base_dy = best_dx, best_dy
        for ddx in range(base_dx - 1, base_dx + 2):
            for ddy in range(base_dy - 1, base_dy + 2):
                if abs(ddx) > 3 or abs(ddy) > 3:
                    continue
                sc = _score_shift(ddx, ddy)
                if sc < best_sad:
                    best_sad = sc
                    best_dx, best_dy = ddx, ddy

        return ox + best_dx, oy + best_dy

    def build_panorama(
        self,
        positions_05: list[tuple[float, float]],
        rail_world_hints: Optional[list[tuple[float, float]]] = None,
    ) -> dict:
        """
        Stitches all collected mouse-free cylindrical samples into a seamless, ghost-free
        center-proximity-weighted median panorama and fits the global curved rail line.
        """
        all_samples = []
        for b_id in sorted(self.bg_buckets.keys()):
            for smp in self.bg_buckets[b_id]:
                all_samples.append(smp)

        pts_x = [p[0] for p in positions_05] if positions_05 else [s["pos_x"] for s in all_samples]
        pts_y = [p[1] for p in positions_05] if positions_05 else [s["pos_y"] for s in all_samples]
        if not pts_x:
            pts_x, pts_y = [0.0], [0.0]

        min_x = int(np.floor(min(pts_x))) - 10
        max_x = int(np.ceil(max(pts_x))) + 10
        min_y = int(np.floor(min(pts_y))) - 10
        max_y = int(np.ceil(max(pts_y))) + 10
        pw_s = max(self.ws + 4, max_x - min_x + self.ws + 2)
        ph_s = max(self.hs + 4, max_y - min_y + self.hs + 2)

        # Anchor from middle X outward so overlap alignment & luminance match chain smoothly
        if all_samples:
            mid_anchor_x = float(np.median([s["pos_x"] for s in all_samples]))
            all_samples.sort(key=lambda s: abs(s["pos_x"] - mid_anchor_x))

        # Horizontal normalized distance from camera optical center [0..1] per sample column
        half_ws = max(1.0, 0.5 * float(self.ws))
        d_center_1d = np.abs(np.arange(self.ws, dtype=np.float32) - half_ws) / half_ws

        running_gray = np.zeros((ph_s, pw_s), dtype=np.float32)
        running_valid = np.zeros((ph_s, pw_s), dtype=bool)
        in_fov = np.zeros((ph_s, pw_s), dtype=bool)
        min_d_center = np.full((ph_s, pw_s), 2.0, dtype=np.float32)
        prepared_samples: list[dict] = []

        # Pass A: Refine sample alignment on the ladder band, normalize luminance, track best center proximity
        for smp in all_samples:
            ox_init = int(round(smp["pos_x"] - min_x))
            oy_init = int(round(smp["pos_y"] - min_y))
            patch_gray_full = cv2.cvtColor(smp["cyl_s"], cv2.COLOR_BGR2GRAY).astype(np.float32)
            ox, oy = self._refine_sample_offset(
                patch_gray_full,
                smp["mask_s"],
                running_gray,
                running_valid,
                ox_init,
                oy_init,
                pw_s,
                ph_s,
            )

            y0 = max(0, oy)
            x0 = max(0, ox)
            y1 = min(ph_s, oy + self.hs)
            x1 = min(pw_s, ox + self.ws)
            if y1 <= y0 or x1 <= x0:
                continue
            sy0, sx0 = y0 - oy, x0 - ox
            sy1, sx1 = sy0 + (y1 - y0), sx0 + (x1 - x0)

            cs_patch = smp["cyl_s"][sy0:sy1, sx0:sx1]
            v_sub = smp["mask_s"][sy0:sy1, sx0:sx1] > 0
            fov_sub = self.valid_s[sy0:sy1, sx0:sx1] > 0
            in_fov[y0:y1, x0:x1] |= fov_sub
            ov = v_sub & running_valid[y0:y1, x0:x1]
            if int(np.count_nonzero(ov)) >= 400:
                pg_sub = patch_gray_full[sy0:sy1, sx0:sx1]
                lum_off = float(np.clip(np.median(running_gray[y0:y1, x0:x1][ov] - pg_sub[ov]), -20.0, 20.0))
                if abs(lum_off) >= 0.6:
                    cs_patch = np.clip(cs_patch.astype(np.float32) + lum_off, 0.0, 255.0).astype(np.uint8)
                    pg_sub = np.clip(pg_sub + lum_off, 0.0, 255.0)
            else:
                pg_sub = patch_gray_full[sy0:sy1, sx0:sx1]

            # Update running reference & center-proximity map
            new_pix = v_sub & (~running_valid[y0:y1, x0:x1])
            if np.any(new_pix):
                running_gray[y0:y1, x0:x1][new_pix] = pg_sub[new_pix]
                running_valid[y0:y1, x0:x1][new_pix] = True

            d_row = d_center_1d[sx0:sx1][None, :]
            d_sub = np.broadcast_to(d_row, (y1 - y0, x1 - x0))
            min_d_center[y0:y1, x0:x1] = np.where(v_sub, np.minimum(min_d_center[y0:y1, x0:x1], d_sub), min_d_center[y0:y1, x0:x1])

            prepared_samples.append({
                "y0": y0,
                "y1": y1,
                "x0": x0,
                "x1": x1,
                "cs_patch": cs_patch,
                "v_sub": v_sub,
                "fov_sub": fov_sub,
                "d_sub": d_sub,
            })

        # Pass B: Center-proximity-weighted median compositing (eliminates parallax rung ghosting)
        K = 11
        buf = np.zeros((K, ph_s, pw_s, 3), dtype=np.uint8)
        cnt = np.zeros((ph_s, pw_s), dtype=np.uint8)

        for psmp in prepared_samples:
            y0, y1, x0, x1 = psmp["y0"], psmp["y1"], psmp["x0"], psmp["x1"]
            c_sub = cnt[y0:y1, x0:x1]
            near_center = psmp["d_sub"] <= (min_d_center[y0:y1, x0:x1] + 0.30)
            can_add = psmp["v_sub"] & near_center & (c_sub < K)
            ys_a, xs_a = np.where(can_add)
            if ys_a.size > 0:
                slot = c_sub[ys_a, xs_a]
                buf[slot, y0 + ys_a, x0 + xs_a] = psmp["cs_patch"][ys_a, xs_a]
                cnt[y0 + ys_a, x0 + xs_a] = slot + 1

        # Top up any valid pixel with < 3 samples so median reliably rejects any missed mouse frame
        if np.any(running_valid & (cnt < 3)):
            for psmp in prepared_samples:
                y0, y1, x0, x1 = psmp["y0"], psmp["y1"], psmp["x0"], psmp["x1"]
                c_sub = cnt[y0:y1, x0:x1]
                outside_tol = psmp["d_sub"] > (min_d_center[y0:y1, x0:x1] + 0.30)
                need = psmp["v_sub"] & outside_tol & (c_sub < 3)
                ys_a, xs_a = np.where(need)
                if ys_a.size > 0:
                    slot = c_sub[ys_a, xs_a]
                    buf[slot, y0 + ys_a, x0 + xs_a] = psmp["cs_patch"][ys_a, xs_a]
                    cnt[y0 + ys_a, x0 + xs_a] = slot + 1

        # Unmasked FOV fallback so static dark objects (cardboard tube mouths, bedding) never leave white holes
        if np.any(in_fov & (cnt == 0)):
            for psmp in prepared_samples:
                y0, y1, x0, x1 = psmp["y0"], psmp["y1"], psmp["x0"], psmp["x1"]
                need = psmp["fov_sub"] & (cnt[y0:y1, x0:x1] == 0)
                ys_a, xs_a = np.where(need)
                if ys_a.size > 0:
                    buf[0, y0 + ys_a, x0 + xs_a] = psmp["cs_patch"][ys_a, xs_a]
                    cnt[y0 + ys_a, x0 + xs_a] = 1

        pano_bg_s = np.zeros((ph_s, pw_s, 3), dtype=np.uint8)
        for k_val in range(1, K + 1):
            mk = cnt == k_val
            if np.any(mk):
                pano_bg_s[mk] = np.median(buf[:k_val, mk], axis=0).astype(np.uint8)

        pano_valid_s = (cnt > 0).astype(np.uint8) * 255
        pano_gray_s = cv2.cvtColor(pano_bg_s, cv2.COLOR_BGR2GRAY)
        shifted_hints = (
            [(rx - float(min_x), ry - float(min_y)) for (rx, ry) in rail_world_hints]
            if rail_world_hints else None
        )
        rail_y_s = fit_panorama_rail_curve(pano_gray_s, pano_valid_s, rail_hints=shifted_hints)

        # Build clean visual panorama capped at 2200 px width (maintaining exact aspect ratio from 0.5x canvas)
        vis_scale = min(2.0, 2200.0 / max(1.0, float(pw_s)))
        pw_vis = max(64, int(round(pw_s * vis_scale)))
        ph_vis = max(64, int(round(ph_s * vis_scale)))
        pano_vis_fill = pano_bg_s.copy()
        pano_vis_fill[pano_valid_s == 0] = (238, 240, 244)
        pano_vis = cv2.resize(pano_vis_fill, (pw_vis, ph_vis), interpolation=cv2.INTER_CUBIC if vis_scale > 1.0 else cv2.INTER_AREA)
        pano_faded = cv2.addWeighted(pano_vis, 0.35, np.full_like(pano_vis, 255), 0.65, 0)

        return {
            "min_x_s": min_x,
            "min_y_s": min_y,
            "pw_s": pw_s,
            "ph_s": ph_s,
            "pano_bg_s": pano_bg_s,
            "pano_gray_s": pano_gray_s,
            "pano_valid_s": pano_valid_s,
            "rail_y_s": rail_y_s,
            "vis_scale": vis_scale,
            "pw_vis": pw_vis,
            "ph_vis": ph_vis,
            "pano_vis": pano_vis,
            "pano_faded": pano_faded,
        }


def refine_frame_in_panorama(
    frame_gray_s: np.ndarray,
    pano_gray_s: np.ndarray,
    pano_valid_s: np.ndarray,
    frame_valid_s: np.ndarray,
    ox_init: float,
    oy_init: float,
    mouse_bbox_1x: Optional[tuple] = None,
    ps: float = 0.5,
) -> tuple[float, float]:
    """
    Refines (ox, oy) alignment of a single 0.5x cylindrical frame against the clean
    panorama gray background within +/- 6 px using masked coarse-to-fine SAD search.
    """
    ph, pw = pano_gray_s.shape[:2]
    hs, ws = frame_gray_s.shape[:2]
    bx_s = by_s = bw_s = bh_s = 0
    has_mouse = mouse_bbox_1x is not None
    if has_mouse:
        mx, my, mw, mh = mouse_bbox_1x
        bx_s = max(0, int((mx - 28) * ps))
        by_s = max(0, int((my - 28) * ps))
        bw_s = min(ws - bx_s, int((mw + 56) * ps))
        bh_s = min(hs - by_s, int((mh + 75) * ps))

    # Build sparse sample mask avoiding mouse and border for ultra-fast <0.3ms alignment
    valid = (frame_valid_s > 0).copy()
    if has_mouse and bw_s > 0 and bh_s > 0:
        valid[by_s : by_s + bh_s, bx_s : bx_s + bw_s] = False
    valid_dec = valid[::4, ::4]
    ys_d, xs_d = np.where(valid_dec)
    if ys_d.size < 180:
        return float(ox_init), float(oy_init)
    ys_u = ys_d * 4
    xs_u = xs_d * 4
    f_vals = frame_gray_s[ys_u, xs_u].astype(np.int16)

    base_ox = int(round(ox_init))
    base_oy = int(round(oy_init))
    best_ox, best_oy = base_ox, base_oy
    best_cost = 1e9

    def _eval(cx: int, cy: int) -> float:
        pxs = cx + xs_u
        pys = cy + ys_u
        ok = (pxs >= 0) & (pxs < pw) & (pys >= 0) & (pys < ph)
        if int(np.count_nonzero(ok)) < 120:
            return 1e9
        pxs_o = pxs[ok]
        pys_o = pys[ok]
        pv = pano_valid_s[pys_o, pxs_o] > 0
        if int(np.count_nonzero(pv)) < 100:
            return 1e9
        diff = pano_gray_s[pys_o[pv], pxs_o[pv]].astype(np.int16) - f_vals[ok][pv]
        med = int(np.median(diff))
        return float(np.mean(np.abs(diff - med)))

    # Coarse step 2px across [-6, 6], then fine +-1px
    for dy_c in range(-6, 7, 2):
        for dx_c in range(-6, 7, 2):
            cost = _eval(base_ox + dx_c, base_oy + dy_c)
            if cost < best_cost:
                best_cost = cost
                best_ox, best_oy = base_ox + dx_c, base_oy + dy_c

    c_ox, c_oy = best_ox, best_oy
    for dy_f in (-1, 0, 1):
        for dx_f in (-1, 0, 1):
            if dx_f == 0 and dy_f == 0:
                continue
            cost = _eval(c_ox + dx_f, c_oy + dy_f)
            if cost < best_cost:
                best_cost = cost
                best_ox, best_oy = c_ox + dx_f, c_oy + dy_f

    return float(best_ox), float(best_oy)


def _default_pose_model_path() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in (
        os.path.join(here, "assets", "mouse_pose_ai.pt"),
        os.path.join(os.getcwd(), "assets", "mouse_pose_ai.pt"),
    ):
        if os.path.exists(cand):
            return cand
    return os.path.join(here, "assets", "mouse_pose_ai.pt")


class MovingCameraMouseDetector:
    """
    Appearance-only rodent detector + 9-keypoint pose estimator for panning camera videos.
    Applies geometric, chromatic, darkness, and temporal-continuity filtering to reject
    experimenter hands/clothing and background clutter.
    """

    KPT_NAMES = (
        "nose_pt",
        "head_pt",
        "shoulder_pt",
        "fore_paw_pt",
        "spine_mid",
        "hip_pt",
        "hind_paw_pt",
        "tail_base",
        "tail_tip",
    )

    def __init__(self, yolo_engine=None, model_path: Optional[str] = None, imgsz: int = 512, conf: float = 0.22):
        self.yolo_engine = yolo_engine
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self._own_model = None
        self._own_lock = None
        self.device = "cpu"

        if self.yolo_engine is not None and getattr(self.yolo_engine, "yolo_model", None) is not None:
            self.device = getattr(self.yolo_engine, "device", "cpu")
        else:
            self._init_standalone(model_path or _default_pose_model_path())

    def _init_standalone(self, model_path: str):
        import threading
        self._own_lock = threading.RLock()
        if not os.path.exists(model_path):
            logger.warning("Pose model not found at %s", model_path)
            return
        try:
            import torch
            from ultralytics import YOLO

            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = "mps"
            elif torch.cuda.is_available():
                self.device = "cuda:0"
            else:
                self.device = "cpu"
            self._own_model = YOLO(model_path)
            # Warmup
            dummy = np.zeros((128, 128, 3), dtype=np.uint8)
            self._own_model.predict(dummy, imgsz=128, conf=0.25, device=self.device, verbose=False)
        except Exception as exc:
            logger.warning("Failed initializing YOLO pose model: %s", exc)
            self._own_model = None

    def _predict_raw(self, frame_bgr: np.ndarray):
        if self.yolo_engine is not None and getattr(self.yolo_engine, "yolo_model", None) is not None:
            with self.yolo_engine.yolo_lock:
                res = self.yolo_engine.yolo_model.predict(
                    frame_bgr, conf=self.conf, imgsz=self.imgsz, device=self.yolo_engine.device, verbose=False
                )
                return res[0] if res else None
        if self._own_model is not None:
            with self._own_lock:
                res = self._own_model.predict(
                    frame_bgr, conf=self.conf, imgsz=self.imgsz, device=self.device, verbose=False
                )
                return res[0] if res else None
        return None

    def detect(
        self,
        frame_bgr: np.ndarray,
        gray: Optional[np.ndarray] = None,
        hsv: Optional[np.ndarray] = None,
        rail_estimator: Optional[DynamicLadderLineEstimator] = None,
        prev_world_x: Optional[float] = None,
        cum_cam_x: float = 0.0,
        dt_since_prev: float = 999.0,
    ) -> Optional[dict]:
        res = self._predict_raw(frame_bgr)
        if res is None or res.boxes is None or len(res.boxes) == 0:
            return None

        fh, fw = frame_bgr.shape[:2]
        if gray is None:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if hsv is None:
            hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

        boxes = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        has_kpts = (
            res.keypoints is not None
            and res.keypoints.xy is not None
            and len(res.keypoints.xy) == len(boxes)
        )

        best_det = None
        best_score = -1e9

        for i in range(len(boxes)):
            x1, y1, x2, y2 = [float(v) for v in boxes[i]]
            bw = x2 - x1
            bh = y2 - y1
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            conf = float(confs[i])

            # 1. Size & vertical corridor checks
            if not (0.18 * fh <= cy <= 0.78 * fh):
                continue
            if not (0.06 * fw <= bw <= 0.60 * fw and 0.04 * fh <= bh <= 0.38 * fh):
                continue
            if rail_estimator is not None and rail_estimator.initialized:
                rail_y = rail_estimator.rail_y_at(cx)
                if abs(y2 - rail_y) > 0.22 * fh:
                    continue

            ix1, iy1 = max(0, int(round(x1))), max(0, int(round(y1)))
            ix2, iy2 = min(fw, int(round(x2))), min(fh, int(round(y2)))
            if ix2 <= ix1 + 8 or iy2 <= iy1 + 8:
                continue

            # 2. Chromatic rejection (rejects blue gloves, red sweaters, colored objects)
            box_hsv = hsv[iy1:iy2, ix1:ix2]
            if float(np.median(box_hsv[:, :, 1])) >= 75.0:
                continue
            # Also reject if blue nitrile glove pixels (>12% high-sat cyan/blue) overlap the box
            h_ch, s_ch = box_hsv[:, :, 0], box_hsv[:, :, 1]
            if float(np.mean((h_ch >= 88) & (h_ch <= 132) & (s_ch >= 65))) > 0.12:
                continue

            # 3. Darkness check (dark C57BL/6 fur must occupy >= 8% of box)
            box_gray = gray[iy1:iy2, ix1:ix2]
            dark_frac = float(np.mean(box_gray < 110))
            if dark_frac < 0.08:
                continue

            # 4. Score with temporal continuity
            score = conf
            cand_wx = cum_cam_x + cx
            if prev_world_x is not None and dt_since_prev < 0.50:
                score += 0.35 * float(np.exp(-abs(cand_wx - prev_world_x) / 180.0))

            if score > best_score:
                best_score = score
                kpts_dict = {}
                if has_kpts:
                    kxy = res.keypoints.xy[i].cpu().numpy()
                    kcf = (
                        res.keypoints.conf[i].cpu().numpy()
                        if getattr(res.keypoints, "conf", None) is not None
                        else np.ones(len(kxy), dtype=np.float32)
                    )
                    if len(kxy) >= 9:
                        for k_idx, k_name in enumerate(self.KPT_NAMES):
                            kx = float(kxy[k_idx][0])
                            ky = float(kxy[k_idx][1])
                            kc = float(kcf[k_idx]) if k_idx < len(kcf) else 1.0
                            if kx > 1.0 and ky > 1.0 and kc >= 0.18:
                                kpts_dict[k_name] = (
                                    int(np.clip(round(kx), 0, fw - 1)),
                                    int(np.clip(round(ky), 0, fh - 1)),
                                )
                                kpts_dict[k_name + "_conf"] = kc

                move_dir = 1.0
                if "nose_pt" in kpts_dict and "tail_base" in kpts_dict:
                    move_dir = 1.0 if (kpts_dict["nose_pt"][0] >= kpts_dict["tail_base"][0]) else -1.0

                best_det = {
                    "bbox": (ix1, iy1, ix2 - ix1, iy2 - iy1),
                    "conf": conf,
                    "center": (cx, cy),
                    "keypoints": kpts_dict,
                    "move_dir": move_dir,
                }

        return best_det


def _build_full_anatomy_from_det(det: dict, frame_w: int, frame_h: int) -> dict:
    """Builds a MouseTracker._draw_rodent_skeleton-compatible anatomy dict in frame coordinates."""
    bx, by, bw, bh = det["bbox"]
    kpts = det.get("keypoints") or {}
    move_dir = float(det.get("move_dir", 1.0))

    def pt_or(name: str, fx: float, fy: float) -> tuple[int, int]:
        if name in kpts:
            return kpts[name]
        return (
            int(np.clip(round(bx + bw * fx), 0, frame_w - 1)),
            int(np.clip(round(by + bh * fy), 0, frame_h - 1)),
        )

    nose_pt = pt_or("nose_pt", 0.92 if move_dir >= 0 else 0.08, 0.52)
    head_pt = pt_or("head_pt", 0.80 if move_dir >= 0 else 0.20, 0.40)
    shoulder_pt = pt_or("shoulder_pt", 0.65 if move_dir >= 0 else 0.35, 0.45)
    fore_paw_pt = pt_or("fore_paw_pt", 0.62 if move_dir >= 0 else 0.38, 0.90)
    spine_mid = pt_or("spine_mid", 0.50, 0.35)
    hip_pt = pt_or("hip_pt", 0.32 if move_dir >= 0 else 0.68, 0.45)
    hind_paw_pt = pt_or("hind_paw_pt", 0.34 if move_dir >= 0 else 0.66, 0.90)
    tail_base = pt_or("tail_base", 0.14 if move_dir >= 0 else 0.86, 0.52)
    tail_tip = pt_or("tail_tip", 0.02 if move_dir >= 0 else 0.98, 0.55)

    hind_knee_pt = (
        int(np.clip(round(0.52 * hip_pt[0] + 0.48 * hind_paw_pt[0] - 6 * move_dir), 0, frame_w - 1)),
        int(np.clip(round(0.45 * hip_pt[1] + 0.55 * hind_paw_pt[1]), 0, frame_h - 1)),
    )
    fore_elbow_pt = (
        int(np.clip(round(0.52 * shoulder_pt[0] + 0.48 * fore_paw_pt[0] - 4 * move_dir), 0, frame_w - 1)),
        int(np.clip(round(0.45 * shoulder_pt[1] + 0.55 * fore_paw_pt[1]), 0, frame_h - 1)),
    )

    t_left = bx + int(bw * (0.14 if move_dir >= 0 else 0.06))
    t_width = max(24, int(bw * 0.80))
    head_pitch_down = (nose_pt[1] - shoulder_pt[1] >= 10) and (head_pt[1] - spine_mid[1] >= 6)

    return {
        "torso_left_x": t_left,
        "torso_right_x": t_left + t_width,
        "torso_width": t_width,
        "torso_cx": float(bx + bw * 0.5),
        "torso_cy": float(by + bh * 0.45),
        "move_dir": move_dir,
        "tail_tip": tail_tip,
        "tail_base": tail_base,
        "tail_chain": [tail_tip, tail_base],
        "hip_pt": hip_pt,
        "spine_mid": spine_mid,
        "shoulder_pt": shoulder_pt,
        "head_pt": head_pt,
        "nose_pt": nose_pt,
        "hind_knee_pt": hind_knee_pt,
        "hind_paw_pt": hind_paw_pt,
        "fore_elbow_pt": fore_elbow_pt,
        "fore_paw_pt": fore_paw_pt,
        "spine_chain": [tail_base, hip_pt, spine_mid, shoulder_pt, head_pt, nose_pt],
        "head_pitch_down": bool(head_pitch_down),
    }


def detect_moving_camera_dip(
    frame_bgr: np.ndarray,
    gray: np.ndarray,
    det: dict,
    rail_estimator: DynamicLadderLineEstimator,
    skin_fn: Optional[Callable[[np.ndarray], Optional[np.ndarray]]] = None,
    fault_offset_px: float = 14.0,
    min_depth_px: float = 12.0,
    classify_fn: Optional[Callable] = None,
) -> tuple[bool, int, int, float, float, dict]:
    """
    Appearance-only dip detector for moving-camera frames.
    Combines pose keypoint projection below the dynamic fault line with a below-rail
    dark/pink foreground blob search while suppressing diagonal metal rungs.
    """
    fh, fw = gray.shape[:2]
    bx, by, bw, bh = det["bbox"]
    gx1, gy1 = max(0, bx - 10), max(0, by - 24)
    gx2, gy2 = min(fw, bx + bw + 10), min(fh, by + bh + 12)
    if gx2 > gx1 + 8 and gy2 > gy1 + 8:
        roi_hsv = cv2.cvtColor(frame_bgr[gy1:gy2, gx1:gx2], cv2.COLOR_BGR2HSV)
        h_r, s_r = roi_hsv[:, :, 0], roi_hsv[:, :, 1]
        if float(np.mean((h_r >= 88) & (h_r <= 132) & (s_r >= 65))) > 0.08:
            return False, 0, 0, 1.0, 0.0, {}

    kpts = det.get("keypoints") or {}
    anatomy = _build_full_anatomy_from_det(det, fw, fh)
    move_dir = anatomy["move_dir"]

    if skin_fn is None:
        skin_fn = compute_skin_chromaticity_fallback

    crop_x1 = max(0, bx - 20)
    crop_x2 = min(fw, bx + bw + 20)
    crop_y1 = max(0, by)
    crop_y2 = min(fh, by + bh + 110)
    skin_crop = skin_fn(frame_bgr[crop_y1:crop_y2, crop_x1:crop_x2]) if (crop_x2 > crop_x1 and crop_y2 > crop_y1) else None

    def _local_skin_at(gx: int, gy: int, r: int = 6) -> float:
        if skin_crop is None:
            return 0.0
        lx = gx - crop_x1
        ly = gy - crop_y1
        sy1, sy2 = max(0, ly - r), min(skin_crop.shape[0], ly + r + 1)
        sx1, sx2 = max(0, lx - r), min(skin_crop.shape[1], lx + r + 1)
        if sy2 <= sy1 or sx2 <= sx1:
            return 0.0
        return float(np.percentile(skin_crop[sy1:sy2, sx1:sx2], 80))

    candidates = []

    # Signal 1: Pose keypoints dipping below fault line
    for k_name in ("fore_paw_pt", "hind_paw_pt", "nose_pt", "tail_base"):
        if k_name not in kpts:
            continue
        kc = float(kpts.get(k_name + "_conf", 0.0))
        if kc < 0.30:
            continue
        kx, ky = kpts[k_name]
        fy = rail_estimator.fault_y_at(kx, fault_offset_px)
        depth = float(ky) - fy
        if depth < min_depth_px:
            continue
        # Verify patch at keypoint isn't empty bright white background wall or cardboard/blue glove
        py1, py2 = max(0, ky - 5), min(fh, ky + 5)
        px1, px2 = max(0, kx - 5), min(fw, kx + 5)
        patch_g = gray[py1:py2, px1:px2]
        if patch_g.size == 0:
            continue
        p20_g = float(np.percentile(patch_g, 20))
        skin_sc = _local_skin_at(kx, ky, 6)
        if p20_g >= 145.0 and skin_sc < 10.0:
            continue
        # Reject blue glove / colored occlusion around keypoint
        patch_hsv = cv2.cvtColor(frame_bgr[py1:py2, px1:px2], cv2.COLOR_BGR2HSV)
        if float(np.median(patch_hsv[:, :, 1])) > 68.0 and skin_sc < 11.0:
            continue
        candidates.append((kx, ky, depth, skin_sc, 1.0, k_name))

    # Signal 2: Below-rail dark / pink foreground blob within mouse X span
    rx1 = max(crop_x1, bx + int(bw * 0.14))
    rx2 = min(crop_x2, bx + int(bw * 0.86))
    fy_mid = int(round(rail_estimator.fault_y_at(bx + 0.5 * bw, fault_offset_px)))
    ry1 = max(0, fy_mid - 16)
    ry2 = min(fh, fy_mid + 95)
    if rx2 > rx1 + 12 and ry2 > ry1 + 20:
        sub_g = gray[ry1:ry2, rx1:rx2]
        fg = sub_g < 95
        if skin_crop is not None:
            sc_y1, sc_y2 = ry1 - crop_y1, ry2 - crop_y1
            sc_x1, sc_x2 = rx1 - crop_x1, rx2 - crop_x1
            if 0 <= sc_y1 and sc_y2 <= skin_crop.shape[0] and 0 <= sc_x1 and sc_x2 <= skin_crop.shape[1]:
                fg = fg | (skin_crop[sc_y1:sc_y2, sc_x1:sc_x2] >= 11.5)

        fg_u8 = fg.astype(np.uint8) * 255
        fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

        row_fault = np.clip(
            np.round([rail_estimator.fault_y_at(x, fault_offset_px) - ry1 for x in range(rx1, rx2)]),
            0,
            fg_u8.shape[0] - 1,
        ).astype(np.int32)
        rows_idx = np.arange(fg_u8.shape[0], dtype=np.int32)[:, None]
        below_mask = (rows_idx >= row_fault[None, :]).astype(np.uint8) * 255
        above_band_y1 = max(0, int(np.median(row_fault)) - 14)
        above_band_y2 = min(fg_u8.shape[0], int(np.median(row_fault)) + 2)

        key_xs = [
            anatomy[kn][0] for kn in ("fore_paw_pt", "hind_paw_pt", "nose_pt", "shoulder_pt", "hip_pt")
            if kn in anatomy
        ]

        num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)
        for lbl in range(1, num_lbl):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < 65:
                continue
            comp = (labels == lbl).astype(np.uint8) * 255
            # Require continuity near/above fault line (connected to belly/limb coming down)
            if cv2.countNonZero(comp[above_band_y1:above_band_y2, :]) < 6:
                continue
            comp_below = cv2.bitwise_and(comp, below_mask)
            if cv2.countNonZero(comp_below) < 48:
                continue
            ys_b, xs_b = np.where(comp_below > 0)
            depths_b = (ry1 + ys_b) - np.array(
                [rail_estimator.fault_y_at(rx1 + int(xx), fault_offset_px) for xx in xs_b]
            )
            max_i = int(np.argmax(depths_b))
            depth_b = float(depths_b[max_i])
            if depth_b < max(16.0, min_depth_px) or depth_b > min(62.0, max(46.0, 0.58 * float(bh))):
                continue
            dip_gx = rx1 + int(xs_b[max_i])
            dip_gy = ry1 + int(ys_b[max_i])
            bw_b = max(1, int(xs_b.max() - xs_b.min() + 1))
            bh_b = max(1, int(ys_b.max() - ys_b.min() + 1))
            # Reject wide horizontal smears / cardboard tube rims / plastic cage walls
            if bw_b > 52 or (bw_b > bh_b * 2.2 and depth_b < 22.0):
                continue
            # Must be near an anatomical limb/snout X-coordinate (rejects stray rung/box shadows)
            if key_xs and min(abs(dip_gx - kx) for kx in key_xs) > 40:
                continue
            # Verify tip is genuinely dark fur or pink skin (not translucent gray plastic or blue glove)
            ty1_b, ty2_b = max(0, dip_gy - 6), min(fh, dip_gy + 4)
            tx1_b, tx2_b = max(0, dip_gx - 5), min(fw, dip_gx + 6)
            tip_g = gray[ty1_b:ty2_b, tx1_b:tx2_b]
            tip_hsv = cv2.cvtColor(frame_bgr[ty1_b:ty2_b, tx1_b:tx2_b], cv2.COLOR_BGR2HSV)
            skin_sc = _local_skin_at(dip_gx, dip_gy, 6)
            if tip_g.size > 0 and float(np.percentile(tip_g, 20)) > 92.0 and skin_sc < 11.0:
                continue
            if tip_hsv.size > 0 and float(np.median(tip_hsv[:, :, 1])) > 65.0 and skin_sc < 11.0:
                continue
            aspect_b = float(bw_b) / float(bh_b)
            candidates.append((dip_gx, dip_gy, depth_b, skin_sc, aspect_b, "blob"))

    if not candidates:
        return False, 0, 0, 1.0, 0.0, {}

    t_left = float(anatomy["torso_left_x"])
    t_width = max(24.0, float(anatomy["torso_width"]))

    best_score = -1e9
    best_res = None
    for dx, dy, depth, skin_sc, aspect, src_tag in candidates:
        if move_dir >= 0:
            rel_pos_norm = float(np.clip((dx - t_left) / t_width, 0.0, 1.0))
        else:
            rel_pos_norm = float(np.clip(((t_left + t_width) - dx) / t_width, 0.0, 1.0))

        if classify_fn is not None:
            part_label, part_code = classify_fn(
                dx, dy, anatomy, rel_pos_norm, aspect, depth, skin_sc, anatomy["head_pitch_down"], move_dir
            )
        else:
            part_label, part_code = _fallback_classify_dip(
                dx, dy, anatomy, rel_pos_norm, aspect, depth, skin_sc, move_dir
            )

        type_bonus = (25.0 if depth < 14.0 else 60.0) if part_code == "PAW" else (10.0 if part_code == "NOSE" else 0.0)
        # Prefer confirmed paw dips; slightly bonus Signal 1 keypoint match
        sig_bonus = 8.0 if src_tag in ("fore_paw_pt", "hind_paw_pt") else 0.0
        sc = type_bonus + sig_bonus + depth + 0.15 * skin_sc
        if sc > best_score:
            best_score = sc
            subcode = _resolve_subcode(part_code, part_label)
            meta = {
                "dlc_part": part_label,
                "dlc_code": part_code,
                "dlc_subcode": subcode,
                "rel_pos_norm": rel_pos_norm,
                "paw_skin_score": skin_sc,
                "head_pitch_down": anatomy["head_pitch_down"],
                "torso_left_x": int(t_left),
                "torso_width": int(t_width),
                "move_dir": move_dir,
                "anatomy": anatomy,
                "fault_y_at_dip": float(rail_estimator.fault_y_at(dx, fault_offset_px)),
                "rail_slope": float(rail_estimator.slope),
                "rail_intercept": float(rail_estimator.intercept),
                "fault_curve_poly": [
                    float(rail_estimator.c2),
                    float(rail_estimator.c1),
                    float(rail_estimator.c0),
                    float(rail_estimator.local_dy),
                    float(fault_offset_px),
                    float(fw),
                ],
            }
            best_res = (True, int(dx), int(dy), float(aspect), float(depth), meta)

    return best_res if best_res is not None else (False, 0, 0, 1.0, 0.0, {})


def detect_panorama_bg_dip(
    frame_bgr: np.ndarray,
    gray: np.ndarray,
    bg_bgr_crop: np.ndarray,
    bg_gray_crop: np.ndarray,
    bg_valid_crop: np.ndarray,
    crop_origin: tuple[int, int],
    det: dict,
    rail_y_fn: Callable[[float], float],
    skin_fn: Optional[Callable[[np.ndarray], Optional[np.ndarray]]] = None,
    fault_offset_px: float = 5.0,
    min_depth_px: float = 8.0,
    classify_fn: Optional[Callable] = None,
    poly_approx: Optional[list[float]] = None,
) -> tuple[bool, int, int, float, float, dict]:
    """
    Panorama background-subtracted paw-slip & exploratory-dip detector.
    Compares a locally aligned clean panorama crop against the live frame, removing static rungs,
    plastic cage walls, and cardboard tubes so subtle paw slips (>= 8 px below rung bottom)
    with upward torso/limb bridge continuity are captured accurately.
    """
    fh, fw = gray.shape[:2]
    crop_x1, crop_y1 = int(crop_origin[0]), int(crop_origin[1])
    ch, cw = bg_gray_crop.shape[:2]
    crop_x2 = min(fw, crop_x1 + cw)
    crop_y2 = min(fh, crop_y1 + ch)
    if crop_x2 <= crop_x1 + 12 or crop_y2 <= crop_y1 + 12:
        return False, 0, 0, 1.0, 0.0, {}

    bx, by, bw, bh = det["bbox"]
    gx1, gy1 = max(0, bx - 10), max(0, by - 24)
    gx2, gy2 = min(fw, bx + bw + 10), min(fh, by + bh + 12)
    if gx2 > gx1 + 8 and gy2 > gy1 + 8:
        roi_hsv = cv2.cvtColor(frame_bgr[gy1:gy2, gx1:gx2], cv2.COLOR_BGR2HSV)
        h_r, s_r = roi_hsv[:, :, 0], roi_hsv[:, :, 1]
        if float(np.mean((h_r >= 88) & (h_r <= 132) & (s_r >= 65))) > 0.08:
            return False, 0, 0, 1.0, 0.0, {}

    kpts = det.get("keypoints") or {}
    anatomy = _build_full_anatomy_from_det(det, fw, fh)
    move_dir = anatomy["move_dir"]

    if skin_fn is None:
        skin_fn = compute_skin_chromaticity_fallback

    live_bgr = frame_bgr[crop_y1:crop_y2, crop_x1:crop_x2]
    live_g = gray[crop_y1:crop_y2, crop_x1:crop_x2]
    bg_b = bg_bgr_crop[: live_g.shape[0], : live_g.shape[1]]
    bg_g = bg_gray_crop[: live_g.shape[0], : live_g.shape[1]]
    bg_val = bg_valid_crop[: live_g.shape[0], : live_g.shape[1]] > 0

    # Require sufficient panorama coverage under/around the mouse, else fall back cleanly
    if float(np.mean(bg_val)) < 0.35:
        return False, 0, 0, 1.0, 0.0, {}

    # Estimate per-crop luminance offset using non-dark background wall pixels
    bg_wall_mask = bg_val & (bg_g >= 110) & (live_g >= 110)
    if int(np.count_nonzero(bg_wall_mask)) >= 80:
        illum_delta = float(np.clip(np.median(live_g[bg_wall_mask].astype(np.float32) - bg_g[bg_wall_mask].astype(np.float32)), -24.0, 24.0))
    else:
        illum_delta = 0.0

    bg_g_norm = np.clip(bg_g.astype(np.float32) + illum_delta, 0.0, 255.0)
    bg_b_norm = np.clip(bg_b.astype(np.float32) + illum_delta, 0.0, 255.0)
    bg_min_7 = cv2.erode(bg_g_norm.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(np.float32)

    diff_dark = bg_g_norm - live_g.astype(np.float32)
    diff_robust = np.maximum(0.0, bg_min_7 - live_g.astype(np.float32))
    diff_col = np.max(np.abs(live_bgr.astype(np.float32) - bg_b_norm), axis=2)
    skin_crop = skin_fn(live_bgr)

    limb_pts = [
        kpts[kn] for kn in ("fore_paw_pt", "hind_paw_pt", "nose_pt")
        if kn in kpts and float(kpts.get(kn + "_conf", 0.0)) >= 0.25
    ]

    def _local_skin_at(gx: int, gy: int, r: int = 6) -> float:
        if skin_crop is None:
            return 0.0
        lx = gx - crop_x1
        ly = gy - crop_y1
        sy1, sy2 = max(0, ly - r), min(skin_crop.shape[0], ly + r + 1)
        sx1, sx2 = max(0, lx - r), min(skin_crop.shape[1], lx + r + 1)
        if sy2 <= sy1 or sx2 <= sx1:
            return 0.0
        return float(np.percentile(skin_crop[sy1:sy2, sx1:sx2], 80))

    def _local_diff_at(gx: int, gy: int, r: int = 5) -> tuple[float, float, float]:
        lx = gx - crop_x1
        ly = gy - crop_y1
        sy1, sy2 = max(0, ly - r), min(diff_dark.shape[0], ly + r + 1)
        sx1, sx2 = max(0, lx - r), min(diff_dark.shape[1], lx + r + 1)
        if sy2 <= sy1 or sx2 <= sx1:
            return 0.0, 0.0, 0.0
        return (
            float(np.percentile(diff_dark[sy1:sy2, sx1:sx2], 85)),
            float(np.percentile(diff_col[sy1:sy2, sx1:sx2], 85)),
            float(np.percentile(diff_robust[sy1:sy2, sx1:sx2], 85)),
        )

    candidates = []

    def _verify_dip_candidate(gx: int, gy: int, fy_ref: float, bw_hint: int | None = None) -> tuple[bool, float]:
        """Verify live paw/nose protrusion into bright background and reject acrylic box rims & dangling tails."""
        skin_sc = _local_skin_at(gx, gy, 6)
        dd_v, dc_v, dr_v = _local_diff_at(gx, gy, 5)
        ty1_v, ty2_v = max(0, gy - 5), min(fh, gy + 4)
        tx1_v, tx2_v = max(0, gx - 5), min(fw, gx + 6)
        tip_g_v = gray[ty1_v:ty2_v, tx1_v:tx2_v]
        p20_g_v = float(np.percentile(tip_g_v, 20)) if tip_g_v.size > 0 else 255.0
        ty1_lv = max(0, ty1_v - crop_y1)
        ty2_lv = min(bg_min_7.shape[0], ty2_v - crop_y1)
        tx1_lv = max(0, tx1_v - crop_x1)
        tx2_lv = min(bg_min_7.shape[1], tx2_v - crop_x1)
        tip_bg7_v = bg_min_7[ty1_lv:ty2_lv, tx1_lv:tx2_lv]
        bg_tip_min7_v = float(np.percentile(tip_bg7_v, 65)) if tip_bg7_v.size > 0 else 0.0

        # Dark fur tip must protrude into a genuinely bright clean wall background (rejects acrylic box rims),
        # OR show clear pink paw/nose skin contrast.
        dark_ok = dd_v >= 22.0 and dr_v >= 18.0 and p20_g_v <= 100.0 and bg_tip_min7_v >= 138.0
        skin_ok = dc_v >= 22.0 and skin_sc >= 11.0 and bg_tip_min7_v >= 122.0
        if not (dark_ok or skin_ok):
            return False, skin_sc

        tip_hsv_v = cv2.cvtColor(frame_bgr[ty1_v:ty2_v, tx1_v:tx2_v], cv2.COLOR_BGR2HSV)
        if float(np.median(tip_hsv_v[:, :, 1])) > 70.0 and skin_sc < 10.5:
            return False, skin_sc

        # Require live dark fur / foreground density directly above the fault line so shifted steel rungs & box rims don't trigger
        yf_int = int(round(fy_ref))
        ay1 = max(0, yf_int - 22)
        ay2 = max(ay1 + 1, min(fh, yf_int))
        ax1 = max(0, gx - 10)
        ax2 = min(fw, gx + 11)
        a_g = gray[ay1:ay2, ax1:ax2]
        ay1_l = max(0, ay1 - crop_y1)
        ay2_l = min(diff_dark.shape[0], ay2 - crop_y1)
        ax1_l = max(0, ax1 - crop_x1)
        ax2_l = min(diff_dark.shape[1], ax2 - crop_x1)
        a_dd = diff_dark[ay1_l:ay2_l, ax1_l:ax2_l]
        above_dark_frac = float(np.mean(a_g <= 115)) if a_g.size > 0 else 0.0
        above_diff_frac = float(np.mean(a_dd >= 18.0)) if a_dd.size > 0 else 0.0
        if skin_sc < 10.5 and (above_dark_frac < 0.36 or above_diff_frac < 0.25):
            return False, skin_sc

        # Unconditional live dark mouse torso/belly presence directly above the fault line
        # so warm cardboard/acrylic reflections triggering skin_sc >= 10.5 never bypass mouse verification.
        ty1_t = max(0, yf_int - 52)
        ty2_t = max(ty1_t + 1, min(fh, yf_int - 12))
        tx1_t = max(0, gx - 18)
        tx2_t = min(fw, gx + 19)
        t_g = gray[ty1_t:ty2_t, tx1_t:tx2_t]
        ty1_tl = max(0, ty1_t - crop_y1)
        ty2_tl = min(diff_dark.shape[0], ty2_t - crop_y1)
        tx1_tl = max(0, tx1_t - crop_x1)
        tx2_tl = min(diff_dark.shape[1], tx2_t - crop_x1)
        t_dd = diff_dark[ty1_tl:ty2_tl, tx1_tl:tx2_tl]
        torso_dark_frac = float(np.mean(t_g <= 108)) if t_g.size > 0 else 0.0
        torso_diff_frac = float(np.mean(t_dd >= 16.0)) if t_dd.size > 0 else 0.0
        if torso_dark_frac < 0.22 or torso_diff_frac < 0.14:
            return False, skin_sc

        # Reject trailing tail overhang behind hip unless clearly pink paw skin.
        if move_dir >= 0:
            rel_tmp = float(np.clip((gx - float(anatomy["torso_left_x"])) / max(24.0, float(anatomy["torso_width"])), 0.0, 1.0))
        else:
            rel_tmp = float(np.clip(((float(anatomy["torso_left_x"]) + float(anatomy["torso_width"])) - gx) / max(24.0, float(anatomy["torso_width"])), 0.0, 1.0))
        if skin_sc < 9.5:
            if rel_tmp < 0.22 and (bw_hint is None or bw_hint <= 16):
                return False, skin_sc
            if rel_tmp < 0.35:
                hy1 = max(0, yf_int - 42)
                hy2 = max(hy1 + 1, min(fh, yf_int - 8))
                hx1 = max(0, gx - 10)
                hx2 = min(fw, gx + 11)
                h_g = gray[hy1:hy2, hx1:hx2]
                hy1_l = max(0, hy1 - crop_y1)
                hy2_l = min(diff_dark.shape[0], hy2 - crop_y1)
                hx1_l = max(0, hx1 - crop_x1)
                hx2_l = min(diff_dark.shape[1], hx2 - crop_x1)
                h_dd = diff_dark[hy1_l:hy2_l, hx1_l:hx2_l]
                if h_g.size > 0 and h_dd.shape == h_g.shape:
                    haunch_fg = (h_dd >= 18.0) | (h_g <= 115)
                    if float(np.mean(haunch_fg)) < 0.24:
                        return False, skin_sc

        # Reject static overhanging steel ladder rungs on upward-tilted close-up cameras:
        # if BOTH left and right flanking bands at the exact same relative depth have dark rung tips
        # and tip shows no pink skin chroma, the protrusion matches surrounding rung overhang.
        depth_v = float(gy) - float(fy_ref)
        if skin_sc < 9.5 and 6.0 <= depth_v <= 24.0:
            flank_ok = 0
            for fx1, fx2 in (
                (max(0, gx - 125), max(0, gx - 28)),
                (min(fw, gx + 28), min(fw, gx + 125)),
            ):
                if (fx2 - fx1) < 25:
                    continue
                xm = 0.5 * float(fx1 + fx2)
                yf_k = int(round(float(rail_y_fn(xm)) + float(fault_offset_px) + depth_v))
                fy1 = max(0, yf_k - 2)
                fy2 = min(fh, yf_k + 3)
                if fy2 <= fy1:
                    continue
                f_band = gray[fy1:fy2, fx1:fx2]
                if f_band.size > 0 and float(np.percentile(f_band, 5)) <= 95.0:
                    flank_ok += 1
            if flank_ok == 2:
                return False, skin_sc

        return True, skin_sc

    # Signal 1: Pose keypoints dropping below curved fault line + verified against parallax-immune bg diff
    for k_name in ("fore_paw_pt", "hind_paw_pt", "nose_pt"):
        if k_name not in kpts:
            continue
        kc = float(kpts.get(k_name + "_conf", 0.0))
        if kc < 0.30:
            continue
        kx, ky = kpts[k_name]
        fy = rail_y_fn(float(kx)) + float(fault_offset_px)
        depth = float(ky) - fy
        if depth < min_depth_px or depth > min(68.0, max(48.0, 0.62 * float(bh))):
            continue
        ok_v, skin_sc = _verify_dip_candidate(kx, ky, fy, bw_hint=None)
        if not ok_v:
            continue
        candidates.append((kx, ky, depth, skin_sc, 1.0, k_name))

    # Signal 2: Connected BG-subtracted foreground blob descending through the ladder fault line
    rx1_g = max(crop_x1, bx + int(bw * 0.12))
    rx2_g = min(crop_x2, bx + int(bw * 0.92))
    lx1, lx2 = rx1_g - crop_x1, rx2_g - crop_x1
    fy_mid = int(round(rail_y_fn(bx + 0.5 * bw) + float(fault_offset_px)))
    ry1_g = max(crop_y1, fy_mid - 20)
    ry2_g = min(crop_y2, fy_mid + 76)
    ly1, ly2 = ry1_g - crop_y1, ry2_g - crop_y1

    if lx2 > lx1 + 10 and ly2 > ly1 + 16:
        sub_dd = diff_dark[ly1:ly2, lx1:lx2]
        sub_dr = diff_robust[ly1:ly2, lx1:lx2]
        sub_dc = diff_col[ly1:ly2, lx1:lx2]
        sub_g = live_g[ly1:ly2, lx1:lx2]
        sub_val = bg_val[ly1:ly2, lx1:lx2]

        fg = sub_val & (sub_dd >= 20.0) & (sub_g < 108)
        sub_sc = None
        if skin_crop is not None:
            sub_sc = skin_crop[ly1:ly2, lx1:lx2]
            fg = fg | (sub_val & (sub_dc >= 18.0) & (sub_sc >= 10.0))

        fg_u8 = fg.astype(np.uint8) * 255
        fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

        fault_vals_sub = np.array(
            [rail_y_fn(float(rx1_g + xx)) + float(fault_offset_px) - float(ry1_g) for xx in range(lx2 - lx1)],
            dtype=np.float32,
        )
        rows_idx = np.arange(fg_u8.shape[0], dtype=np.float32)[:, None]
        below_mask = (rows_idx >= fault_vals_sub[None, :]).astype(np.uint8) * 255
        med_f_sub = int(round(float(np.median(fault_vals_sub))))
        ab1 = max(0, med_f_sub - 18)
        ab2 = min(fg_u8.shape[0], med_f_sub + 2)
        sub_sc_ab = sub_sc[ab1:ab2, :] if (sub_sc is not None and ab2 > ab1) else None

        num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)
        for lbl in range(1, num_lbl):
            if int(stats[lbl, cv2.CC_STAT_AREA]) < 36:
                continue
            comp = (labels == lbl).astype(np.uint8) * 255
            # Require continuous dark/skin bridge across the rail line (eliminates detached rim & static-rung shadows)
            if ab2 <= ab1 or cv2.countNonZero(comp[ab1:ab2, :]) < 6:
                continue
            robust_bridge = (comp[ab1:ab2, :] > 0) & (sub_dr[ab1:ab2, :] >= 12.0)
            if sub_sc_ab is not None:
                robust_bridge = robust_bridge | ((comp[ab1:ab2, :] > 0) & (sub_sc_ab >= 10.0))
            if int(np.count_nonzero(robust_bridge)) < 6:
                continue
            comp_below = cv2.bitwise_and(comp, below_mask)
            n_below = cv2.countNonZero(comp_below)
            if n_below < 22:
                continue

            ys_b, xs_b = np.where(comp_below > 0)
            depths_b = (ry1_g + ys_b) - np.array(
                [rail_y_fn(float(rx1_g + int(xx))) + float(fault_offset_px) for xx in xs_b],
                dtype=np.float32,
            )
            max_i = int(np.argmax(depths_b))
            depth_b = float(depths_b[max_i])
            if depth_b < min_depth_px or depth_b > min(62.0, max(44.0, 0.56 * float(bh))):
                continue

            dip_gx = rx1_g + int(xs_b[max_i])
            dip_gy = ry1_g + int(ys_b[max_i])
            # The pose bbox often stops at the belly and leaves out a leg hanging through the ladder
            # (a test recording: hind leg ~15 px below the fault line was rejected here), so
            # the "too far below the mouse" guard is relative to the fault line as well (depth <= 62 px).
            if dip_gy > max(by + bh + 52, rail_y_fn(float(dip_gx)) + float(fault_offset_px) + 62.0):
                continue
            bw_b = max(1, int(xs_b.max() - xs_b.min() + 1))
            bh_b = max(1, int(ys_b.max() - ys_b.min() + 1))
            if bw_b > 54 or (bw_b > bh_b * 2.2 and depth_b < 16.0):
                continue

            # Must lie horizontally close to an anatomical limb/snout keypoint
            if limb_pts:
                near_kp = min(limb_pts, key=lambda pt: abs(dip_gx - pt[0]))
                if abs(dip_gx - near_kp[0]) > 34:
                    continue

            y_ref_f = float(rail_y_fn(float(dip_gx))) + float(fault_offset_px)
            ok_v, skin_sc = _verify_dip_candidate(dip_gx, dip_gy, y_ref_f, bw_hint=bw_b)
            if not ok_v:
                continue

            aspect_b = float(bw_b) / float(bh_b)
            candidates.append((dip_gx, dip_gy, depth_b, skin_sc, aspect_b, "pano_blob"))

    if not candidates:
        return False, 0, 0, 1.0, 0.0, {}

    t_left = float(anatomy["torso_left_x"])
    t_width = max(24.0, float(anatomy["torso_width"]))
    best_score = -1e9
    best_res = None

    for dx, dy, depth, skin_sc, aspect, src_tag in candidates:
        if move_dir >= 0:
            rel_pos_norm = float(np.clip((dx - t_left) / t_width, 0.0, 1.0))
        else:
            rel_pos_norm = float(np.clip(((t_left + t_width) - dx) / t_width, 0.0, 1.0))

        # Prefer YOLO pose anatomical hints if available for classifying FOREPAW / HINDPAW / NOSE
        if src_tag == "fore_paw_pt":
            part_label, part_code = "MELLSŐ LÁB (Lábhiba)", "PAW"
            subcode = "FOREPAW"
        elif src_tag == "hind_paw_pt":
            part_label, part_code = "HÁTSÓ LÁB (Lábhiba)", "PAW"
            subcode = "HINDPAW"
        elif src_tag == "nose_pt":
            part_label, part_code = "ORR (Exploráció)", "NOSE"
            subcode = "NOSE"
        elif classify_fn is not None:
            part_label, part_code = classify_fn(
                dx, dy, anatomy, rel_pos_norm, aspect, depth, skin_sc, anatomy["head_pitch_down"], move_dir
            )
            subcode = _resolve_subcode(part_code, part_label)
        else:
            part_label, part_code = _fallback_classify_dip(
                dx, dy, anatomy, rel_pos_norm, aspect, depth, skin_sc, move_dir
            )
            subcode = _resolve_subcode(part_code, part_label)

        # A panorama-diff blob far below a confidently tracked nose is a limb hanging through the
        # ladder, not a nose poke (a test recording: forepaw 150 px below the nose was
        # labelled "ORR (Exploráció)" because it lay at the nose's x position).
        nose_kp = kpts.get("nose_pt")
        if (
            src_tag == "pano_blob"
            and part_code == "NOSE"
            and nose_kp is not None
            and float(kpts.get("nose_pt_conf", 0.0)) >= 0.5
            and float(dy) - float(nose_kp[1]) > 45.0
        ):
            part_label, part_code, subcode = "MELLSŐ LÁB (Lábhiba)", "PAW", "FOREPAW"

        # Refine FOREPAW vs HINDPAW by keypoint X proximity when blob came from panorama diff
        if part_code == "PAW" and src_tag == "pano_blob":
            fp = kpts.get("fore_paw_pt")
            hp = kpts.get("hind_paw_pt")
            nose_p = kpts.get("nose_pt")
            if (
                nose_p is not None and abs(dx - nose_p[0]) <= 24 and rel_pos_norm >= 0.78 and skin_sc < 9.5
                and float(dy) - float(nose_p[1]) <= 45.0
            ):
                part_label, part_code, subcode = "ORR (Exploráció)", "NOSE", "NOSE"
            elif fp is not None and hp is not None:
                if abs(dx - hp[0]) + 6 < abs(dx - fp[0]):
                    part_label, subcode = "HÁTSÓ LÁB (Lábhiba)", "HINDPAW"
                else:
                    part_label, subcode = "MELLSŐ LÁB (Lábhiba)", "FOREPAW"

        type_bonus = (30.0 if depth < 14.0 else 65.0) if part_code == "PAW" else (12.0 if part_code == "NOSE" else 0.0)
        sig_bonus = 10.0 if src_tag in ("fore_paw_pt", "hind_paw_pt") else 0.0
        sc = type_bonus + sig_bonus + depth + 0.18 * skin_sc
        if sc > best_score:
            best_score = sc
            fy_dip = float(rail_y_fn(float(dx)) + float(fault_offset_px))
            meta = {
                "dlc_part": part_label,
                "dlc_code": part_code,
                "dlc_subcode": subcode,
                "rel_pos_norm": rel_pos_norm,
                "paw_skin_score": skin_sc,
                "head_pitch_down": anatomy["head_pitch_down"],
                "torso_left_x": int(t_left),
                "torso_width": int(t_width),
                "move_dir": move_dir,
                "anatomy": anatomy,
                "fault_y_at_dip": fy_dip,
                "fault_curve_poly": poly_approx,
            }
            best_res = (True, int(dx), int(dy), float(aspect), float(depth), meta)

    return best_res if best_res is not None else (False, 0, 0, 1.0, 0.0, {})


def _resolve_subcode(part_code: str, part_label: str) -> str:
    cu = str(part_code or "").upper()
    if cu == "NOSE":
        return "NOSE"
    if cu == "HIND_TAIL":
        return "HIND_TAIL"
    pu = str(part_label or "").upper()
    if any(t in pu for t in ("HÁTSÓ", "HATSO", "HIND")):
        return "HINDPAW"
    if any(t in pu for t in ("MELLSŐ", "MELLSO", "FORE")):
        return "FOREPAW"
    return "FOREPAW" if cu == "PAW" else "UNKNOWN"


def _fallback_classify_dip(dx, dy, anatomy, rel_pos_norm, aspect, depth, skin_sc, move_dir):
    nose_pt = anatomy.get("nose_pt")
    if nose_pt is not None and abs(dx - nose_pt[0]) <= 22 and abs(dy - nose_pt[1]) <= 35:
        if rel_pos_norm >= 0.75 or anatomy.get("head_pitch_down"):
            return "ORR (Exploráció)", "NOSE"
    is_deep_pink = depth >= 18.0 and (skin_sc >= 10.5 or aspect <= 0.85)
    if not is_deep_pink and rel_pos_norm < 0.18:
        return "FAROK (Billenés)", "HIND_TAIL"
    if rel_pos_norm >= 0.85:
        return "ORR (Exploráció)", "NOSE"
    if rel_pos_norm < 0.50:
        return "HÁTSÓ LÁB (Lábhiba)", "PAW"
    return "MELLSŐ LÁB (Lábhiba)", "PAW"


def _compute_run_kinematics(world_traj: list[tuple[float, float, float]], px_per_cm: float, stride: int):
    """
    Computes MouseAnalyzer's exact kinematic metrics on a world-space trajectory
    [(world_x, world_y, sec), ...].
    """
    n_pts = len(world_traj)
    if n_pts < 2:
        return {
            "path_len_px": 0.0,
            "path_len_cm": 0.0,
            "avg_speed_px_s": 0.0,
            "avg_speed_cm_s": 0.0,
            "max_speed_px_s": 0.0,
            "max_speed_cm_s": 0.0,
            "vel_cv": 0.0,
            "jerk_score": 0.0,
            "postural_sway_px": 0.0,
            "freezes": [],
            "micro_hesitations": [],
        }

    raw_xs = np.array([pt[0] for pt in world_traj], dtype=np.float64)
    raw_ys = np.array([pt[1] for pt in world_traj], dtype=np.float64)
    raw_ts = np.array([pt[2] for pt in world_traj], dtype=np.float64)
    transit_time = max(0.001, float(raw_ts[-1] - raw_ts[0]))

    if n_pts >= 5:
        g_kernel = np.array([0.06, 0.24, 0.40, 0.24, 0.06], dtype=np.float64)
        sm_xs = np.convolve(np.pad(raw_xs, (2, 2), mode="edge"), g_kernel, mode="valid")
        sm_ys = np.convolve(np.pad(raw_ys, (2, 2), mode="edge"), g_kernel, mode="valid")
    else:
        sm_xs, sm_ys = raw_xs, raw_ys

    path_len_px = 0.0
    max_speed_px_s = 0.0
    step_speeds_cm_s = []
    step_dts = []
    eff_scale = max(0.01, float(px_per_cm))

    for i in range(1, n_pts):
        step_d = float(np.hypot(sm_xs[i] - sm_xs[i - 1], sm_ys[i] - sm_ys[i - 1]))
        step_t = float(raw_ts[i] - raw_ts[i - 1])
        if step_t > 0.001:
            max_step_d = 45.0 * eff_scale * step_t
            if step_d > max_step_d:
                step_d = max_step_d
            path_len_px += step_d
            spd = step_d / step_t
            if spd > max_speed_px_s:
                max_speed_px_s = spd
            step_speeds_cm_s.append(spd / eff_scale)
            step_dts.append(step_t)
        else:
            path_len_px += step_d

    if len(step_speeds_cm_s) >= 5:
        vel_arr = np.convolve(
            np.pad(step_speeds_cm_s, (1, 1), mode="edge"),
            np.array([0.25, 0.50, 0.25]),
            mode="valid",
        )
    else:
        vel_arr = np.array(step_speeds_cm_s, dtype=np.float64)

    avg_speed_px_s = path_len_px / transit_time
    path_len_cm = path_len_px / eff_scale
    avg_speed_cm_s = avg_speed_px_s / eff_scale
    max_speed_cm_s = max_speed_px_s / eff_scale

    if len(vel_arr) >= 4:
        vel_mean = float(np.mean(vel_arr))
        vel_std = float(np.std(vel_arr))
        vel_cv = float(vel_std / max(1e-4, vel_mean))
    else:
        vel_cv = 0.0

    if len(vel_arr) >= 6:
        accels = []
        for k in range(1, len(vel_arr)):
            dt_a = 0.5 * (step_dts[k - 1] + step_dts[k])
            if dt_a > 1e-4:
                accels.append(((vel_arr[k] - vel_arr[k - 1]) / dt_a, dt_a))
        jerks = []
        for k in range(1, len(accels)):
            a_curr, dt_curr = accels[k]
            a_prev, dt_prev = accels[k - 1]
            dt_j = 0.5 * (dt_curr + dt_prev)
            if dt_j > 1e-4:
                jerks.append(abs(a_curr - a_prev) / dt_j)
        ref_jerk = max(100.0, float(np.mean(vel_arr) * 80.0))
        mean_jerk = float(np.median(jerks)) if jerks else 0.0
        jerk_score = float(np.clip((mean_jerk / ref_jerk) * 35.0, 0.0, 100.0))
    else:
        jerk_score = 0.0

    if n_pts >= 5:
        half_w = min(3, (n_pts - 1) // 2)
        win_k = 2 * half_w + 1
        ys_pad = np.pad(raw_ys, (half_w, half_w), mode="edge")
        smooth_y = np.convolve(ys_pad, np.ones(win_k, dtype=np.float64) / win_k, mode="valid")
        postural_sway_px = float(np.std(raw_ys - smooth_y[:n_pts]))
    else:
        postural_sway_px = 0.0

    # Stillness & micro-hesitation detector in world-X coordinates
    freezes = []
    micro_hes = []
    still_thresh_px = 2.5 * max(1, stride) * (eff_scale / 30.0)
    still_sec = 0.0
    in_freeze = False
    f_start_sec = float(raw_ts[0])
    f_x = float(raw_xs[0])
    f_y = float(raw_ys[0])

    for i in range(1, n_pts):
        step_dt = float(raw_ts[i] - raw_ts[i - 1])
        if abs(raw_xs[i] - raw_xs[i - 1]) < still_thresh_px:
            if still_sec == 0.0:
                f_start_sec = float(raw_ts[i - 1])
                f_x = float(raw_xs[i])
                f_y = float(raw_ys[i])
            still_sec += step_dt
            if still_sec >= 0.30 and not in_freeze:
                in_freeze = True
        else:
            if in_freeze:
                freezes.append((f_start_sec, float(raw_ts[i]), float(raw_ts[i]) - f_start_sec, f_x, f_y))
            elif 0.08 <= still_sec < 0.30:
                micro_hes.append((f_start_sec, float(raw_ts[i]), still_sec, f_x, f_y))
            still_sec = 0.0
            in_freeze = False

    if in_freeze:
        freezes.append((f_start_sec, float(raw_ts[-1]), float(raw_ts[-1]) - f_start_sec, f_x, f_y))

    return {
        "path_len_px": path_len_px,
        "path_len_cm": path_len_cm,
        "avg_speed_px_s": avg_speed_px_s,
        "avg_speed_cm_s": avg_speed_cm_s,
        "max_speed_px_s": max_speed_px_s,
        "max_speed_cm_s": max_speed_cm_s,
        "vel_cv": vel_cv,
        "jerk_score": jerk_score,
        "postural_sway_px": postural_sway_px,
        "freezes": freezes,
        "micro_hesitations": micro_hes,
    }


def _make_schematic_faded_bg(fw: int = 1440, fh: int = 1080, lg: int = 120, rg: int = 1320) -> np.ndarray:
    """Builds a clean schematic ladder backdrop for world-normalized moving-camera summaries."""
    bg = np.full((fh, fw, 3), 248, dtype=np.uint8)
    rail_y = int(fh * 0.58)
    cv2.line(bg, (lg, rail_y), (rg, rail_y), (185, 195, 205), 3)
    for rx in range(lg, rg + 1, 24):
        cv2.line(bg, (rx, rail_y - 18), (rx, rail_y + 12), (205, 212, 220), 2)
    cv2.line(bg, (lg, int(fh * 0.22)), (lg, int(fh * 0.85)), (170, 225, 170), 2)
    cv2.line(bg, (rg, int(fh * 0.22)), (rg, int(fh * 0.85)), (170, 170, 230), 2)
    return bg


def _draw_run_summary_canvas(
    fw: int,
    fh: int,
    norm_traj: list[tuple[int, int, float]],
    dips: list[dict],
) -> np.ndarray:
    """Draws the color-coded world-normalized trajectory on a white canvas for _export_worker."""
    canvas = np.full((fh, fw, 3), 255, dtype=np.uint8)
    for i in range(1, len(norm_traj)):
        p1 = (int(norm_traj[i - 1][0]), int(norm_traj[i - 1][1]))
        p2 = (int(norm_traj[i][0]), int(norm_traj[i][1]))
        cv2.line(canvas, p1, p2, (40, 120, 220), 3, cv2.LINE_AA)
    for d in dips:
        if d.get("valid", True):
            zx = int(d.get("zone_x", d["x"]))
            zy = int(d.get("summary_y", int(fh * 0.62)))
            cv2.circle(canvas, (zx, zy), 8, (0, 0, 255), -1)
    return canvas


# Same numbers as MouseTracker.SAME_LIMB_MERGE_S / SAME_DIP_DX_REF_PX (this module does not import MouseTracker).
SAME_LIMB_MERGE_S = 0.30
SAME_DIP_DX_REF_PX = 30.0
SAME_DIP_FRAME_GAP_S = 0.12  # per-frame dip records this close to each other are one continuous lowering


def _merge_dips_in_run(
    dip_records: list[dict],
    dip_cooldown_sec: float = 0.50,
    dip_min_dist_px: int = 30,
    px_per_cm: Optional[float] = None,
) -> list[dict]:
    """Merges consecutive per-frame dip detections into peak events.

    Detections of one continuous lowering (frame after frame, within ``SAME_DIP_DX_REF_PX`` of each other) are one event
    whatever limb label each frame got: the event gets the majority label. A later dip of the same limb continues an
    event only when the paw was away for less than ``SAME_LIMB_MERGE_S`` (0.3 s, never longer than the cooldown); a paw
    that came up and went down again is a new fault. The distance limit is a physical size: it is given for 20 px/cm and
    follows ``px_per_cm`` (factor 0.25 - 4). ``dip_min_dist_px`` is kept for callers but no longer used (the distance rule is gone)."""
    if not dip_records:
        return []
    merged = []
    try:
        k_len = float(np.clip(float(px_per_cm) / 20.0, 0.25, 4.0)) if px_per_cm else 1.0
    except (TypeError, ValueError):
        k_len = 1.0
    if k_len != k_len:
        k_len = 1.0
    eff_cd = max(0.32, float(dip_cooldown_sec))
    last_sec_by_limb: dict[str, float] = {}
    cont_idx: Optional[int] = None
    cont_x = 0.0
    last_rec_sec = -999.0
    votes_by_event: dict[int, dict[str, int]] = {}
    first_by_event: dict[int, str] = {}

    for cand in dip_records:
        cur_sec = float(cand["sec"])
        wx = float(cand.get("world_x", cand["x"]))
        peak_score = (
            (60.0 if cand.get("dlc_code") == "PAW" else (10.0 if cand.get("dlc_code") == "NOSE" else 0.0))
            + float(cand.get("dip_depth", 0.0))
            + 0.15 * float(cand.get("paw_skin_score", 0.0))
        )
        cand["_peak_score"] = peak_score

        # Only dips of the same limb merge: a fore and a hind paw at one rung are two faults
        limb = str(cand.get("dlc_subcode") or cand.get("dlc_code") or "")
        if (cont_idx is not None and cur_sec - last_rec_sec <= SAME_DIP_FRAME_GAP_S
                and abs(wx - cont_x) / k_len <= SAME_DIP_DX_REF_PX):
            # one lowering, whatever the label of this frame: vote for the event's label
            ev = merged[cont_idx]
            votes = votes_by_event.setdefault(cont_idx, {str(ev.get("dlc_subcode") or ev.get("dlc_code") or ""): 1})
            first = first_by_event.setdefault(cont_idx, str(ev.get("dlc_subcode") or ev.get("dlc_code") or ""))
            votes[limb] = votes.get(limb, 0) + 1
            best = max(votes.values())
            winner = first if votes.get(first, 0) == best else next(k for k, v in votes.items() if v == best)
            if peak_score > ev.get("_peak_score", -999.0):
                merged[cont_idx] = ev = cand
            if str(ev.get("dlc_subcode") or ev.get("dlc_code") or "") != winner:
                ev["dlc_subcode"] = winner
            last_sec_by_limb[winner] = cur_sec
            last_sec_by_limb[limb] = cur_sec
            cont_x, last_rec_sec = wx, cur_sec
            continue
        prev_idx = next((i for i in range(len(merged) - 1, -1, -1)
                         if str(merged[i].get("dlc_subcode") or merged[i].get("dlc_code") or "") == limb), None)
        if prev_idx is not None:
            prev = merged[prev_idx]
            dt_active = cur_sec - last_sec_by_limb.get(limb, -999.0)
            if dt_active < min(eff_cd, SAME_LIMB_MERGE_S):
                last_sec_by_limb[limb] = cur_sec
                if peak_score > prev.get("_peak_score", -999.0):
                    merged[prev_idx] = cand
                cont_idx, cont_x, last_rec_sec = prev_idx, wx, cur_sec
                continue

        last_sec_by_limb[limb] = cur_sec
        merged.append(cand)
        cont_idx, cont_x, last_rec_sec = len(merged) - 1, wx, cur_sec

    return merged


def _det_nose_x(det: dict, move_sign: float, min_conf: float = 0.30) -> Optional[float]:
    """Nose x (1x cylindrical frame px): pose keypoint when confident, else the leading bbox edge."""
    if det is None:
        return None
    kp = det.get("keypoints") or {}
    pt = kp.get("nose_pt")
    if pt is not None and float(kp.get("nose_pt_conf", 1.0)) >= min_conf:
        return float(pt[0])
    bx, _by, bw, _bh = det["bbox"]
    return float(bx + bw) if move_sign >= 0 else float(bx)


def estimate_nose_trajectory_extent_u_s(
    frame_records: list[dict], runs: list[dict], pad_s: float = 4.0
) -> Optional[tuple[float, float, float]]:
    """Typical nose extent along the half-scale panorama u axis over the detected runs.

    Returns (lo, hi, direction) with lo/hi = median over runs of the 3rd / 97th nose-u percentile and
    direction = +1 when the mouse travels toward larger u. Used as an independent prior for the
    ladder_model.json registration (start gate ~ trajectory start, goal gate inside the span).
    """
    los: list[float] = []
    his: list[float] = []
    dirs: list[float] = []
    for run in runs:
        t_lo = float(run["start_time"]) - pad_s
        t_hi = float(run["end_time"]) + pad_s
        recs = [r for r in frame_records if r.get("det") is not None and t_lo <= float(r["sec"]) <= t_hi]
        if len(recs) < 8:
            continue
        cu = np.array([float(r["ox_s"]) + 0.5 * float(r["det"]["center"][0]) for r in recs], dtype=np.float64)
        n_q = max(2, len(cu) // 5)
        d = 1.0 if float(np.median(cu[-n_q:])) >= float(np.median(cu[:n_q])) else -1.0
        nu = []
        for r in recs:
            nx = _det_nose_x(r["det"], d)
            if nx is not None:
                nu.append(float(r["ox_s"]) + 0.5 * nx)
        if len(nu) < 8:
            continue
        los.append(float(np.percentile(nu, 3)))
        his.append(float(np.percentile(nu, 97)))
        dirs.append(d)
    if not los:
        return None
    direction = 1.0 if sum(dirs) >= 0 else -1.0
    return float(np.median(los)), float(np.median(his)), direction


def compute_ladder_gate_timing(
    frame_records: list[dict],
    reg: dict,
    run: dict,
    pad_s: float = 4.0,
) -> Optional[dict]:
    """
    Uniform, calibrated crossing timing from ladder_model.json:
      start  = last time the NOSE crosses the start gate (x = start_gate_x_mm) before the finish,
      finish = first time the NOSE crosses the goal gate (x = end_gate_x_mm).
    Crossing times are linearly interpolated between sampled frames. Works for either travel
    direction in ladder millimetres (the registration already handles a flipped panorama).
    Returns None when the registration is invalid or the nose never covers the gate span.
    """
    if lg_mod is None or not reg or not reg.get("valid"):
        return None
    t_lo = float(run["start_time"]) - pad_s
    t_hi = float(run["end_time"]) + pad_s
    recs = [r for r in frame_records if r.get("det") is not None and t_lo <= float(r["sec"]) <= t_hi]
    if len(recs) < 6:
        return None

    # Travel direction in ladder millimetres from body centres
    def _x_mm(rec: dict, x_frame: float) -> float:
        return float(lg_mod.u_s_to_x_mm(reg, float(rec["ox_s"]) + 0.5 * float(x_frame)))

    c_mm = np.array([_x_mm(r, r["det"]["center"][0]) for r in recs], dtype=np.float64)
    n_q = max(2, len(c_mm) // 5)
    dir_mm = 1.0 if float(np.median(c_mm[-n_q:])) >= float(np.median(c_mm[:n_q])) else -1.0
    # Frame-x direction that corresponds to +mm travel (nose is the leading edge)
    probe = recs[len(recs) // 2]
    dx_sign = 1.0 if _x_mm(probe, 800.0) >= _x_mm(probe, 600.0) else -1.0
    move_sign_frame = dir_mm * dx_sign

    secs = np.array([float(r["sec"]) for r in recs], dtype=np.float64)
    nose_mm = np.array(
        [_x_mm(r, _det_nose_x(r["det"], move_sign_frame)) for r in recs], dtype=np.float64
    )
    # 3-sample median removes single-frame detector/localisation teleports
    if len(nose_mm) >= 3:
        med = nose_mm.copy()
        med[1:-1] = np.median(np.stack([nose_mm[:-2], nose_mm[1:-1], nose_mm[2:]]), axis=0)
        nose_mm = med

    g_a = float(reg["start_gate_x_mm"])
    g_b = float(reg["end_gate_x_mm"])
    near_g, far_g = (g_a, g_b) if dir_mm > 0 else (g_b, g_a)
    prog = (nose_mm - near_g) * dir_mm          # >= 0 : past the start gate
    goal = (nose_mm - far_g) * dir_mm           # >= 0 : past the goal gate

    def _interp_cross(vals: np.ndarray, k: int) -> float:
        # Linear crossing between k-1 (<0) and k (>=0). Across a detection gap (mouse hidden at the
        # start-box exit) this is an estimate; the gap length is reported as start/finish_bracket_s.
        # (Speed-based extrapolation was tested on real runs and was less accurate.)
        v0, v1 = float(vals[k - 1]), float(vals[k])
        t0, t1 = float(secs[k - 1]), float(secs[k])
        w = 0.0 if v1 == v0 else float(np.clip(-v0 / (v1 - v0), 0.0, 1.0))
        return float(t0 + w * (t1 - t0))

    fin_k = next((k for k in range(1, len(goal)) if goal[k] >= 0.0 and goal[k - 1] < 0.0), None)
    finish_src = "NOSE_GOAL"
    if fin_k is None:
        # Goal line never crossed inside the window (e.g. the mouse stops at the goal box edge)
        if float(np.max(goal)) >= -15.0:
            fin_k = int(np.argmax(goal))
            finish_src = "NOSE_MAX_NEAR_GOAL"
        else:
            return None
    t_finish = _interp_cross(goal, fin_k) if finish_src == "NOSE_GOAL" else float(secs[fin_k])

    st_k = None
    for k in range(min(fin_k, len(prog) - 1), 0, -1):
        if prog[k] >= 0.0 and prog[k - 1] < 0.0:
            st_k = k
            break
    start_src = "NOSE_START"
    if st_k is None:
        if prog[0] >= 0.0 and float(secs[0]) > t_lo + 0.5:
            return None  # mouse already past the start when first detected: undefined
        if prog[0] >= 0.0:
            st_k, start_src = 0, "NOSE_FIRST_SEEN"
        else:
            return None
    t_start = _interp_cross(prog, st_k) if start_src == "NOSE_START" else float(secs[0])
    if t_finish <= t_start + 0.3:
        return None

    all_win = [r for r in frame_records if t_lo <= float(r["sec"]) <= t_hi] or recs
    frame_of = lambda t: int(min(all_win, key=lambda r: abs(float(r["sec"]) - t))["frame_idx"])
    st_gap = float(secs[st_k] - secs[st_k - 1]) if (start_src == "NOSE_START" and st_k > 0) else 0.0
    fin_gap = float(secs[fin_k] - secs[fin_k - 1]) if (finish_src == "NOSE_GOAL" and fin_k > 0) else 0.0
    return {
        "start_time": t_start,
        "end_time": t_finish,
        "transit_time": t_finish - t_start,
        "start_frame": frame_of(t_start),
        "end_frame": frame_of(t_finish),
        "direction_mm": "+" if dir_mm > 0 else "-",
        "timing_source": f"LADDER_{start_src}+{finish_src}",
        "gate_span_mm": abs(g_b - g_a),
        "start_gate_wx": 2.0 * float(lg_mod.x_mm_to_u_s(reg, near_g)),
        "finish_gate_wx": 2.0 * float(lg_mod.x_mm_to_u_s(reg, far_g)),
        "nose_track": [(round(float(t), 3), round(float(x), 1)) for t, x in zip(secs, nose_mm, strict=False)],
        # Detection gap bracketing each crossing: > ~0.3 s means the crossing time is interpolated
        # across frames where the mouse was not detected (lower timing precision).
        "start_bracket_s": round(st_gap, 3),
        "finish_bracket_s": round(fin_gap, 3),
        "window_frames": sorted(
            {int(r["frame_idx"]) for r in recs if t_start - 0.2 <= float(r["sec"]) <= t_finish + 0.2}
            | {frame_of(t_start), frame_of(t_finish)}
        ),
    }


def segment_and_score_runs(
    frame_records: list[dict],
    fps: float,
    gate_dist_cm: float = 60.0,
    target_runs: int = 3,
    lock_lr: bool = True,
    bidirectional: bool = False,
    dip_cooldown_sec: float = 0.50,
    dip_min_dist_px: int = 30,
    frame_shape: tuple[int, int] = (1080, 1440),
    stride: int = 2,
    encode_fn: Optional[Callable[[np.ndarray], object]] = None,
) -> dict:
    """
    Segments panning-camera frame records into valid ladder crossings using camera-rewind
    detection, self-calibrates px/cm from median crossing span, and computes full kinematics
    plus export-ready run dicts.

    Each element of `frame_records` has:
      - sec (float), cam_x (float), cam_y (float)
      - det (dict or None): center (cx, cy), bbox (x, y, w, h)
      - rel_y (float, optional): mouse_y - rail_y
      - dip (dict or None): pre-built candidate dip dict with frame_buf & frame coordinates
    """
    fh, fw = int(frame_shape[0]), int(frame_shape[1])
    lg_norm = int(round(fw * (120.0 / 1440.0)))
    rg_norm = int(round(fw * (1320.0 / 1440.0)))

    det_recs = [r for r in frame_records if r.get("det") is not None]
    if not det_recs:
        return {"runs": [], "px_per_cm": 40.0, "scale_source": SCALE_SOURCE_FALLBACK, "session_trajectory": [],
                "left_gate_x": lg_norm, "right_gate_x": rg_norm}

    # 1. Camera-rewind-aware segmentation
    segments: list[list[dict]] = []
    cur_seg: list[dict] = []
    max_cam_in_seg = -1e12
    min_cam_in_seg = 1e12

    for idx_r, rec in enumerate(det_recs):
        cx_cam = float(rec["cam_x"])
        sec = float(rec["sec"])
        if not cur_seg:
            cur_seg = [rec]
            max_cam_in_seg = cx_cam
            min_cam_in_seg = cx_cam
            continue

        prev_rec = cur_seg[-1]
        dt = sec - float(prev_rec["sec"])
        d_cam = cx_cam - float(prev_rec["cam_x"])

        # Detect camera rewind opposite to travel direction (requiring sustained rewind so single-frame pan glitches don't split runs)
        raw_rewound_lr = cx_cam < (max_cam_in_seg - 550.0)
        sustained_lr = dt > 1.5 or sum(
            1 for nxt in det_recs[idx_r : idx_r + 4] if float(nxt["cam_x"]) < (max_cam_in_seg - 550.0)
        ) >= 3
        if raw_rewound_lr and not sustained_lr:
            continue
        rewound_lr = raw_rewound_lr and sustained_lr
        rewound_rl = (not lock_lr and bidirectional) and (cx_cam > (min_cam_in_seg + 550.0)) and ((cur_seg[-1]["cam_x"] - cur_seg[0]["cam_x"]) < -400.0)
        long_gap_rewind = (dt > 6.5 and abs(d_cam) > 250.0 and d_cam * (prev_rec["cam_x"] - cur_seg[0]["cam_x"] + 1e-6) < 0)
        very_long_gap = dt > 12.0

        if rewound_lr or rewound_rl or long_gap_rewind or very_long_gap:
            segments.append(cur_seg)
            cur_seg = [rec]
            max_cam_in_seg = cx_cam
            min_cam_in_seg = cx_cam
        else:
            cur_seg.append(rec)
            if cx_cam > max_cam_in_seg:
                max_cam_in_seg = cx_cam
            if cx_cam < min_cam_in_seg:
                min_cam_in_seg = cx_cam

    if cur_seg:
        segments.append(cur_seg)

    # 2. Filter valid crossings and trim to Red Start/Finish lines (or plateau fallback)
    valid_segments = []
    for seg in segments:
        if len(seg) < 8:
            continue
        wxs = [float(r["cam_x"]) + float(r["det"]["center"][0]) for r in seg]
        dur = float(seg[-1]["sec"]) - float(seg[0]["sec"])
        span = max(wxs) - min(wxs)
        net_dx = wxs[-1] - wxs[0]

        if dur <= 1.0 or span < 800.0:
            continue
        if lock_lr or not bidirectional:
            if net_dx < 650.0:
                continue
        else:
            if abs(net_dx) < 650.0:
                continue

        forward = net_dx >= 0
        lo_wx = min(wxs)
        hi_wx = max(wxs)

        # Check for vertical red Start and Finish marker lines inside this crossing
        mid_wx = 0.5 * (lo_wx + hi_wx)
        start_band_hi = lo_wx + 0.45 * span
        finish_band_lo = hi_wx - 0.45 * span
        start_red_wxs = []
        finish_red_wxs = []
        for r in seg:
            rx_val = r.get("red_x")
            if rx_val is None:
                continue
            r_wx = float(r["cam_x"]) + float(rx_val)
            if r_wx <= start_band_hi and r_wx < mid_wx:
                start_red_wxs.append(r_wx)
            elif r_wx >= finish_band_lo and r_wx > mid_wx:
                finish_red_wxs.append(r_wx)

        def _cluster_red_wx(vals: list[float]) -> Optional[float]:
            if len(vals) < 2:
                return None
            med = float(np.median(vals))
            inliers = [v for v in vals if abs(v - med) <= 75.0]
            return float(np.median(inliers)) if len(inliers) >= 2 else None

        start_red_wx = _cluster_red_wx(start_red_wxs)
        finish_red_wx = _cluster_red_wx(finish_red_wxs)
        if start_red_wx is not None and finish_red_wx is not None:
            if (finish_red_wx - start_red_wx) < 500.0:
                # Reject conflicting red gates that are too close
                start_red_wx = None
                finish_red_wx = None

        margin = 0.03 * span
        start_idx = 0
        if start_red_wx is not None:
            for i in range(len(seg) - 1):
                bx_i, _by_i, bw_i, _bh_i = seg[i]["det"]["bbox"]
                w_front = float(seg[i]["cam_x"]) + float(bx_i + bw_i if forward else bx_i)
                w_ctr = wxs[i]
                crossed = (w_ctr >= start_red_wx - 15.0 or w_front >= start_red_wx + 10.0) if forward else (w_ctr <= start_red_wx + 15.0 or w_front <= start_red_wx - 10.0)
                if crossed:
                    start_idx = i
                    break
        else:
            for i in range(len(seg) - 1):
                prog = (wxs[i] - lo_wx) if forward else (hi_wx - wxs[i])
                if prog >= margin:
                    start_idx = max(0, i - 1)
                    break

        end_idx = len(seg) - 1
        if finish_red_wx is not None:
            for i in range(start_idx + 1, len(seg)):
                bx_i, _by_i, bw_i, _bh_i = seg[i]["det"]["bbox"]
                w_front = float(seg[i]["cam_x"]) + float(bx_i + bw_i if forward else bx_i)
                w_ctr = wxs[i]
                reached = (w_front >= finish_red_wx - 10.0 or w_ctr >= finish_red_wx - 20.0) if forward else (w_front <= finish_red_wx + 10.0 or w_ctr <= finish_red_wx + 20.0)
                if reached:
                    end_idx = i
                    break
        else:
            for i in range(len(seg) - 1, start_idx, -1):
                rem = (hi_wx - wxs[i]) if forward else (wxs[i] - lo_wx)
                if rem >= margin:
                    end_idx = min(len(seg) - 1, i + 1)
                    break
            # Also trim extended goal-box waiting (once mouse reaches >= 94% of span and doesn't advance further)
            prog_94 = 0.94 * span
            for i in range(start_idx + 1, end_idx + 1):
                prog = (wxs[i] - lo_wx) if forward else (hi_wx - wxs[i])
                if prog >= prog_94:
                    rem_t = float(seg[end_idx]["sec"]) - float(seg[i]["sec"])
                    if rem_t > 1.2:
                        end_idx = i
                    break

        if start_red_wx is not None and finish_red_wx is not None:
            gate_source = "RED_START+FINISH"
        elif start_red_wx is not None:
            gate_source = "RED_START"
        elif finish_red_wx is not None:
            gate_source = "RED_FINISH"
        else:
            gate_source = "AUTO_FALLBACK"

        trimmed = seg[start_idx : end_idx + 1]
        # Suppress isolated single-frame panoramic localization/detector teleports before speed/path scoring
        if len(trimmed) >= 6:
            wxs_raw = [float(r["cam_x"]) + float(r["det"]["center"][0]) for r in trimmed]
            keep_mask = [True] * len(trimmed)
            for k in range(1, len(trimmed) - 1):
                if (
                    abs(wxs_raw[k] - wxs_raw[k - 1]) > 260.0
                    and abs(wxs_raw[k + 1] - wxs_raw[k]) > 260.0
                    and abs(wxs_raw[k + 1] - wxs_raw[k - 1]) < 160.0
                ):
                    keep_mask[k] = False
            trimmed = [r for r, kp in zip(trimmed, keep_mask, strict=False) if kp]
            for _ in range(3):
                if len(trimmed) < 5:
                    break
                wx0 = float(trimmed[0]["cam_x"]) + float(trimmed[0]["det"]["center"][0])
                wx1 = float(trimmed[1]["cam_x"]) + float(trimmed[1]["det"]["center"][0])
                jmp0 = abs(wx1 - wx0)
                if jmp0 > 300.0 or (jmp0 > 220.0 and (float(trimmed[1]["sec"]) - float(trimmed[0]["sec"])) <= 1.50):
                    trimmed = trimmed[1:]
                else:
                    break
            for _ in range(3):
                if len(trimmed) < 5:
                    break
                wx_l = float(trimmed[-1]["cam_x"]) + float(trimmed[-1]["det"]["center"][0])
                wx_p = float(trimmed[-2]["cam_x"]) + float(trimmed[-2]["det"]["center"][0])
                jmp_l = abs(wx_l - wx_p)
                if jmp_l > 300.0 or (jmp_l > 220.0 and (float(trimmed[-1]["sec"]) - float(trimmed[-2]["sec"])) <= 1.50):
                    trimmed = trimmed[:-1]
                else:
                    break

        if len(trimmed) >= 6:
            cam_xs_tr = [float(r["cam_x"]) for r in trimmed]
            med_cam_xs = [
                float(np.median(cam_xs_tr[max(0, k - 2) : min(len(cam_xs_tr), k + 3)]))
                for k in range(len(cam_xs_tr))
            ]
            t_wxs = [med_cam_xs[k] + float(trimmed[k]["det"]["center"][0]) for k in range(len(trimmed))]
            trim_dur = float(trimmed[-1]["sec"]) - float(trimmed[0]["sec"])
            trim_span = max(t_wxs) - min(t_wxs)
            if trim_dur < 1.0 or trim_span < 650.0:
                continue
            # Perspective-compensated cumulative progress s_norm = sum(d_world_x / local_pitch_px)
            pitches = [float(r["pitch_px"]) for r in trimmed if r.get("pitch_px") is not None and 20.0 <= float(r["pitch_px"]) <= 95.0]
            fallback_pitch = float(np.median(pitches)) if pitches else 45.0
            s_norm = [0.0]
            for k in range(1, len(trimmed)):
                pk = trimmed[k].get("pitch_px")
                pk_prev = trimmed[k - 1].get("pitch_px")
                v_curr = float(pk) if (pk is not None and 20.0 <= float(pk) <= 95.0) else fallback_pitch
                v_prev = float(pk_prev) if (pk_prev is not None and 20.0 <= float(pk_prev) <= 95.0) else fallback_pitch
                p_val = float(np.clip(0.5 * (v_curr + v_prev), 0.75 * fallback_pitch, 1.35 * fallback_pitch))
                s_norm.append(s_norm[-1] + (t_wxs[k] - t_wxs[k - 1]) / max(10.0, p_val))
            s_span = max(0.5, max(s_norm) - min(s_norm))
            valid_segments.append({
                "seg": trimmed,
                "wx_span": trim_span,
                "forward": forward,
                "start_red_wx": start_red_wx,
                "finish_red_wx": finish_red_wx,
                "gate_source": gate_source,
                "s_norm": s_norm,
                "s_span": s_span,
                "med_pitch": fallback_pitch,
            })

    if target_runs and len(valid_segments) > int(target_runs):
        max_wx_span = max(float(v["wx_span"]) for v in valid_segments)
        full_spans = [v for v in valid_segments if float(v["wx_span"]) >= 0.65 * max_wx_span]
        pool = full_spans if len(full_spans) >= int(target_runs) else valid_segments
        pool_sorted = sorted(
            pool,
            key=lambda v: (1 if v["gate_source"] == "RED_START+FINISH" else 0, float(v["wx_span"])),
            reverse=True,
        )
        valid_segments = pool_sorted[: int(target_runs)]
    valid_segments.sort(key=lambda item: float(item["seg"][0]["sec"]))

    # 3. Self-calibrate physical scale (prefer red-gate runs when available)
    if valid_segments:
        red_both = [v for v in valid_segments if v["gate_source"] == "RED_START+FINISH"]
        ref_list = red_both if red_both else valid_segments
        max_ref_span = max(float(v["wx_span"]) for v in ref_list)
        full_ref = [v for v in ref_list if float(v["wx_span"]) >= 0.70 * max_ref_span]
        scale_pool = full_ref if full_ref else ref_list
        med_wx_span = float(np.median([v["wx_span"] for v in scale_pool]))
        px_per_cm = float(np.clip(med_wx_span / max(1.0, float(gate_dist_cm)), 10.0, 120.0))
        med_pitch_global = float(np.median([v["med_pitch"] for v in scale_pool]))
        eff_s_px_per_cm = px_per_cm
        scale_source = SCALE_SOURCE_GATE
    else:
        scale_source = SCALE_SOURCE_FALLBACK
        logger.warning("[MovingCam] no valid run to measure the scale from: a fixed 40 px/cm is assumed (cm values unreliable)")
        px_per_cm = 40.0
        med_pitch_global = 45.0
        eff_s_px_per_cm = 40.0

    # 4. Compute kinematics & build export-ready runs
    runs = []
    session_traj = []
    mid_y = int(round(fh * 0.50))

    for run_idx, v_item in enumerate(valid_segments, start=1):
        seg = v_item["seg"]
        forward = v_item["forward"]
        start_red_wx = v_item["start_red_wx"]
        finish_red_wx = v_item["finish_red_wx"]
        gate_source = v_item["gate_source"]
        s_norm = v_item["s_norm"]

        wxs = [float(r["cam_x"]) + float(r["det"]["center"][0]) for r in seg]
        run_pitch = float(v_item.get("med_pitch") or med_pitch_global)
        s_px_list = [sn * run_pitch for sn in s_norm]
        # Use relative height above curved rail so postural sway reflects body bounce, not camera tilt
        wys = [
            float(r["rel_y"]) if r.get("rel_y") is not None else (float(r["cam_y"]) + float(r["det"]["center"][1]))
            for r in seg
        ]
        ts = [float(r["sec"]) for r in seg]
        persp_traj = list(zip(s_px_list, wys, ts, strict=False))
        world_traj = list(zip(wxs, wys, ts, strict=False))

        # For RED_START+FINISH runs, each crossing covers exact gate_dist_cm; otherwise use global calibrated scale
        run_scale = (
            float(np.clip(v_item["wx_span"] / max(1.0, float(gate_dist_cm)), 10.0, 120.0))
            if gate_source == "RED_START+FINISH"
            else eff_s_px_per_cm
        )
        kin = _compute_run_kinematics(persp_traj, px_per_cm=run_scale, stride=stride)

        wx_min = start_red_wx if start_red_wx is not None else min(wxs)
        wx_max = finish_red_wx if finish_red_wx is not None else max(wxs)
        wx_span = max(1.0, wx_max - wx_min)
        norm_traj = []
        for wx, wy, t_s in world_traj:
            frac = float(np.clip((wx - wx_min) / wx_span, 0.0, 1.0))
            nx = int(np.clip(round(lg_norm + frac * (rg_norm - lg_norm)), 0, fw - 1))
            ny = int(np.clip(round(mid_y + (wy - float(np.median(wys)))), int(fh * 0.15), int(fh * 0.85)))
            norm_traj.append((nx, ny, t_s))
        session_traj.extend(norm_traj)

        # Zone moving times
        z1_wx = wx_min + wx_span / 3.0
        z2_wx = wx_min + 2.0 * wx_span / 3.0
        zone_times = [0.0, 0.0, 0.0]
        for i in range(1, len(world_traj)):
            dt = world_traj[i][2] - world_traj[i - 1][2]
            if 0.0 <= dt < 0.5:
                wx_c = world_traj[i][0]
                if wx_c < z1_wx:
                    zone_times[0] += dt
                elif wx_c < z2_wx:
                    zone_times[1] += dt
                else:
                    zone_times[2] += dt

        # Collect and merge dips strictly inside Start..Finish gates
        raw_dips = []
        for r in seg:
            d = r.get("dip")
            if d is not None:
                d_copy = dict(d)
                wx_d = float(r["cam_x"]) + float(d_copy["x"])
                if start_red_wx is not None and wx_d < start_red_wx + 15.0:
                    continue
                if finish_red_wx is not None and wx_d > finish_red_wx - 15.0:
                    continue
                d_copy["world_x"] = wx_d
                frac_d = float(np.clip((wx_d - wx_min) / wx_span, 0.0, 1.0))
                d_copy["zone_x"] = int(np.clip(round(lg_norm + frac_d * (rg_norm - lg_norm)), 0, fw - 1))
                d_copy["summary_y"] = int(np.clip(round(mid_y + 60 + d_copy.get("dip_depth", 14.0)), 0, fh - 1))
                raw_dips.append(d_copy)

        merged_dips = _merge_dips_in_run(raw_dips, dip_cooldown_sec=dip_cooldown_sec, dip_min_dist_px=dip_min_dist_px,
                                         px_per_cm=eff_s_px_per_cm)

        # Map freeze coordinates onto normalized summary canvas (convert s_px back to fraction via persp span)
        s_min = min(s_px_list)
        s_px_span = max(1.0, max(s_px_list) - s_min)
        norm_freezes = []
        for fs, fe, fd, fx_s, _fy_w in kin["freezes"]:
            frac_f = float(np.clip((fx_s - s_min) / s_px_span, 0.0, 1.0))
            nx_f = int(np.clip(round(lg_norm + frac_f * (rg_norm - lg_norm)), 0, fw - 1))
            norm_freezes.append((fs, fe, fd, nx_f, int(np.clip(round(mid_y - 40), 0, fh - 1))))

        norm_hes = []
        for fs, fe, fd, fx_s, _fy_w in kin["micro_hesitations"]:
            frac_h = float(np.clip((fx_s - s_min) / s_px_span, 0.0, 1.0))
            nx_h = int(np.clip(round(lg_norm + frac_h * (rg_norm - lg_norm)), 0, fw - 1))
            norm_hes.append((fs, fe, fd, nx_h, int(np.clip(round(mid_y - 40), 0, fh - 1))))

        clean_canvas = _draw_run_summary_canvas(fw, fh, norm_traj, merged_dips)
        clean_buf = encode_fn(clean_canvas) if encode_fn is not None else clean_canvas

        runs.append({
            "run_num": run_idx,
            "direction": "FORWARD" if forward else "REVERSE",
            "gate_source": gate_source,
            "start_red_wx": start_red_wx,
            "finish_red_wx": finish_red_wx,
            "start_frame": int(seg[0].get("frame_idx", 0)),
            "end_frame": int(seg[-1].get("frame_idx", 0)),
            "seg_frames": [int(r.get("frame_idx", -1)) for r in seg],
            "start_time": float(seg[0]["sec"]),
            "end_time": float(seg[-1]["sec"]),
            "transit_time": float(seg[-1]["sec"]) - float(seg[0]["sec"]),
            "clean_canvas_buf": clean_buf,
            "clean_canvas_img": clean_canvas,
            "dips": merged_dips,
            "freezes": norm_freezes,
            "micro_hesitations": norm_hes,
            "vel_cv": kin["vel_cv"],
            "jerk_score": kin["jerk_score"],
            "postural_sway_px": kin["postural_sway_px"],
            "trajectory": norm_traj,
            "world_trajectory": world_traj,
            "zone_times": zone_times,
            "path_len_px": kin["path_len_px"],
            "avg_speed_px_s": kin["avg_speed_px_s"],
            "max_speed_px_s": kin["max_speed_px_s"],
            "path_len_cm": kin["path_len_cm"],
            "avg_speed_cm_s": kin["avg_speed_cm_s"],
            "max_speed_cm_s": kin["max_speed_cm_s"],
        })

    return {
        "runs": runs,
        "px_per_cm": px_per_cm,
        "scale_source": scale_source,
        "session_trajectory": session_traj,
        "left_gate_x": lg_norm,
        "right_gate_x": rg_norm,
    }


def _recompute_run_metrics_in_gate_window(
    run: dict,
    run_recs: list[dict],
    reg: dict,
    px_per_cm: float,
    stride: int,
    s_w2v: float,
    pw_vis: int,
    ph_vis: int,
) -> bool:
    """
    After calibrated nose-gate timing, recompute every time/space metric on exactly the same
    [start, goal] window: path length, average/max speed, net moving time inputs (freezes,
    micro-hesitations), velocity CV, jerk, postural sway, zone thirds and the plotted trajectory.
    Without this they still described the longer heuristic window (e.g. 7.3 s transit with
    16 s of zone time and 77 cm path on a 53 cm ladder). Distances use the ladder millimetre
    axis of the registration, so they no longer depend on the panorama pixel scale.
    """
    t0, t1 = float(run["start_time"]), float(run["end_time"])
    win = [rf for rf in run_recs if t0 - 1e-6 <= float(rf["sec"]) <= t1 + 1e-6]
    if len(win) < 3 or px_per_cm <= 0:
        return False
    ox_vals = [float(rf["ox_s"]) for rf in win]
    med_oxs = [float(np.median(ox_vals[max(0, k - 2): min(len(ox_vals), k + 3)])) for k in range(len(ox_vals))]
    g_a, g_b = float(reg["start_gate_x_mm"]), float(reg["end_gate_x_mm"])

    x_mm, traj_px, pano_traj = [], [], []
    for k, rf in enumerate(win):
        cx, cy = rf["det"]["center"]
        u_s = med_oxs[k] + 0.5 * float(cx)
        xm = float(lg_mod.u_s_to_x_mm(reg, u_s))
        x_mm.append(xm)
        y_px = 2.0 * float(rf["oy_s"]) + float(cy)
        traj_px.append((xm / 10.0 * px_per_cm, y_px, float(rf["sec"])))
        pano_traj.append((
            int(np.clip(round(2.0 * u_s * s_w2v), 0, pw_vis - 1)),
            int(np.clip(round(y_px * s_w2v), 0, ph_vis - 1)),
            float(rf["sec"]),
        ))
    dir_mm = 1.0 if x_mm[-1] >= x_mm[0] else -1.0
    near_g, far_g = (g_a, g_b) if dir_mm > 0 else (g_b, g_a)
    span = max(1.0, abs(far_g - near_g))

    kin = _compute_run_kinematics(traj_px, px_per_cm=px_per_cm, stride=stride)

    zone_times = [0.0, 0.0, 0.0]
    for i in range(1, len(traj_px)):
        dt = traj_px[i][2] - traj_px[i - 1][2]
        if 0.0 <= dt < 0.5:
            frac = float(np.clip((x_mm[i] - near_g) * dir_mm / span, 0.0, 1.0))
            zone_times[min(2, int(frac * 3.0))] += dt
    # the window edges are interpolated crossings: attribute the remainder so zones sum to transit
    missing = (t1 - t0) - sum(zone_times)
    if missing > 0:
        zone_times[0] += max(0.0, float(win[0]["sec"]) - t0)
        zone_times[2] += max(0.0, t1 - float(win[-1]["sec"]))

    def _to_vis(x_px: float) -> int:
        xm = x_px / px_per_cm * 10.0
        return int(np.clip(round(2.0 * float(lg_mod.x_mm_to_u_s(reg, xm)) * s_w2v), 0, pw_vis - 1))

    y_mark = int(np.clip(round(float(np.median([p[1] for p in pano_traj])) - 40), 0, ph_vis - 1))
    run["freezes"] = [(fs, fe, fd, _to_vis(fx), y_mark) for fs, fe, fd, fx, _fy in kin["freezes"]]
    run["micro_hesitations"] = [(fs, fe, fd, _to_vis(fx), y_mark) for fs, fe, fd, fx, _fy in kin["micro_hesitations"]]
    run["trajectory"] = pano_traj
    run["world_trajectory"] = traj_px
    run["zone_times"] = zone_times
    for key in ("vel_cv", "jerk_score", "postural_sway_px", "path_len_px", "avg_speed_px_s",
                "max_speed_px_s", "path_len_cm", "avg_speed_cm_s", "max_speed_cm_s"):
        run[key] = kin[key]
    run["metrics_window"] = "LADDER_GATES"
    return True


def _save_gate_crossing_snapshots(run: dict, out_path: str) -> bool:
    """Side-by-side START / CEL audit frames: calibrated gate line (green/red) + nose position."""
    tiles = []
    for label, t_key, snap_key, g_key, col in (
        ("START", "start_time", "_gate_snap_start", "start_red_wx", (40, 200, 40)),
        ("CEL", "end_time", "_gate_snap_end", "finish_red_wx", (40, 40, 230)),
    ):
        snap = run.get(snap_key)
        if snap is None:
            continue
        cyl, ox_s, det = snap
        cyl = cyl.copy()
        h, w = cyl.shape[:2]
        if run.get(g_key) is not None:
            gx = int(round(float(run[g_key]) - 2.0 * float(ox_s)))
            if 0 <= gx < w:
                cv2.line(cyl, (gx, int(0.05 * h)), (gx, int(0.95 * h)), col, 3, cv2.LINE_AA)
        if det is not None:
            kp = det.get("keypoints") or {}
            if kp.get("nose_pt") is not None:
                cv2.circle(cyl, tuple(int(v) for v in kp["nose_pt"]), 9, (0, 255, 255), 2, cv2.LINE_AA)
            bx, by, bw, bh = det["bbox"]
            cv2.rectangle(cyl, (int(bx), int(by)), (int(bx + bw), int(by + bh)), (255, 200, 0), 2)
        cv2.putText(cyl, f"R{run['run_num']} {label} t={float(run[t_key]):.2f}s", (24, 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3, col, 3, cv2.LINE_AA)
        tiles.append(cv2.resize(cyl, (w // 2, h // 2), interpolation=cv2.INTER_AREA))
    if not tiles:
        return False
    if len(tiles) == 2 and tiles[0].shape != tiles[1].shape:
        tiles[1] = cv2.resize(tiles[1], (tiles[0].shape[1], tiles[0].shape[0]))
    return save_image_unicode(out_path, np.hstack(tiles) if len(tiles) == 2 else tiles[0], quality=88)


# Where along the body (0 = tail end, 1 = snout) each kind of fault is expected, as in the anatomical classifier.
_ZONES = {"HIND_TAIL": (0.0, 0.24), "HINDPAW": (0.15, 0.55), "FOREPAW": (0.45, 0.88), "NOSE": (0.80, 1.0)}


def dip_confidence(d: dict) -> float:
    """How clearly a fault meets the criteria it was detected by, 0..1 (a ranking for the review, not a probability).

    Three equally plausible signs, weighted 0.4 / 0.3 / 0.3: how deep the dip is (6 px or less = 0, 20 px or more = 1),
    how paw-coloured the spot is (the skin score; 12 or more = 1), and whether the spot lies where along the body the
    classifier expects that kind of fault. A missing sign counts as neutral (0.5), so partly described dips are neither
    rewarded nor punished. The weights are a judgement, not fitted to annotated data; compare it with reviewers'
    confirm / reject decisions before relying on it for more than ordering the events.
    """
    def _num(key):
        try:
            v = float(d.get(key))
        except (TypeError, ValueError):
            return None
        return v if v == v else None  # NaN -> missing

    depth, skin, rel = _num("dip_depth"), _num("paw_skin_score"), _num("rel_pos_norm")
    depth_t = 0.5 if depth is None else min(1.0, max(0.0, (depth - 6.0) / 14.0))
    skin_t = 0.5 if skin is None else min(1.0, max(0.0, skin / 12.0))
    zone = _ZONES.get(str(d.get("dlc_subcode") or "").upper())
    zone_t = 0.5 if rel is None or zone is None else (1.0 if zone[0] <= rel <= zone[1] else 0.2)
    return round(0.4 * depth_t + 0.3 * skin_t + 0.3 * zone_t, 3)


def write_moving_fault_timestamps_csv(runs: list[dict], out_path: str, animal_id: str, video_name: str) -> str:
    """
    One row per run boundary and per fault with exact timestamps (semicolon CSV, UTF-8 BOM):
    START / CEL rows (nose gate crossings) and every fault with video time, time since start,
    rung id and ladder position.
    """
    import csv as _csv

    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    header = [
        "Egyed_ID", "Video_Fajl", "Futas", "Esemeny", "Sorszam", "Tipus_Kod", "Tipus",
        "Video_Ido_mp", "Starttol_mp", "Letrafok_ID", "Pozicio_mm", "Fok_Tavolsag_mm",
        "Melyseg_px", "Idozites_Forras", "Atlepes_Mintavetel_Res_mp", "Megbizhatosag",
        "Szures_Muvelet", "Szures_Ok",
    ]
    rows = []
    for r in runs:
        src = r.get("timing_source", "")
        st = float(r["start_time"])
        rows.append([animal_id, video_name, r["run_num"], "START", "", "", "Orr átlépi a startvonalat",
                     f"{st:.3f}", "0.000", "", "", "", "", src, r.get("start_bracket_s", ""), "", "", ""])
        for d in r.get("dips", []):
            # a candidate the quality filter excluded stays in the file as a KIZART row (never counted, can be restored)
            kind = "HIBA" if d.get("valid", True) else "KIZART"
            rows.append([
                animal_id, video_name, r["run_num"], kind, d.get("fault_num", ""),
                d.get("dlc_subcode", d.get("dlc_code", "")), d.get("dlc_part", ""),
                f"{float(d['sec']):.3f}", f"{float(d['sec']) - st:.3f}",
                d.get("rung_id", ""), d.get("x_mm", ""), d.get("dist_to_rung_mm", ""),
                f"{float(d.get('dip_depth', 0.0)):.1f}", src, "", f"{dip_confidence(d):.3f}",
                d.get("filter_action", ""), d.get("filter_reason", ""),
            ])
        en = float(r["end_time"])
        rows.append([animal_id, video_name, r["run_num"], "CEL", "", "", "Orr átlépi a célvonalat",
                     f"{en:.3f}", f"{en - st:.3f}", "", "", "", "", src, r.get("finish_bracket_s", ""), "", "", ""])
    with open(out_path, "w", newline="", encoding="utf-8-sig") as fh:
        w = _csv.writer(fh, delimiter=";")
        w.writerow(header)
        w.writerows(rows)
    return out_path


def analyze_moving_camera_video(
    video_path: str,
    animal_id: str,
    output_dir: str,
    roi_cfg=None,
    yolo_engine=None,
    uid: str = "vid_0",
    log_cb: Callable[[str], None] = print,
    status_cb: Optional[Callable[[str], None]] = None,
    stop_check: Optional[Callable[[], bool]] = None,
    save_audit_overlay: bool = False,
    audit_dir: Optional[str] = None,
    skin_fn: Optional[Callable[[np.ndarray], Optional[np.ndarray]]] = None,
    classify_fn: Optional[Callable] = None,
    encode_fn: Optional[Callable[[np.ndarray], object]] = None,
    ladder_model_path: Optional[str] = None,
) -> Optional[dict]:
    """
    Two-pass panorama moving-camera pipeline for panning side-view videos (.MTS/.MOV):
      Pass 1: Cylindrical warp, mouse pose detection, vertical red Start/Finish line detection,
              and drift-free optical-flow + loop-closed SIFT localization to stitch a clean
              mouse-free ladder panorama and fit its global curved rail contour.
      Pass 2: Re-visits ONLY active trimmed crossing runs, performs sub-pixel background alignment,
              and runs panorama background-subtracted + pose-fused paw-slip detection.
    """
    video_name = os.path.basename(video_path)
    safe_id = "".join(c for c in str(animal_id) if c.isalnum() or c in ("-", "_")) or "1"

    gate_dist_cm = float(getattr(roi_cfg, "gate_dist_cm", 60.0)) if roi_cfg is not None else 60.0
    stride = int(getattr(roi_cfg, "frame_stride", 2)) if roi_cfg is not None else 2
    if stride <= 0:
        # 0 = time-based: about 60 analysed frames per second
        _probe = cv2.VideoCapture(video_path)
        try:
            _fps = float(_probe.get(cv2.CAP_PROP_FPS) or 0.0)
        finally:
            _probe.release()
        stride = max(1, int(round(_fps / 60.0))) if _fps > 0 else 1
    target_runs = int(getattr(roi_cfg, "target_runs", 3)) if roi_cfg is not None else 3
    lock_lr = bool(getattr(roi_cfg, "lock_lr", True)) if roi_cfg is not None else True
    bidirectional = bool(getattr(roi_cfg, "bidirectional", False)) if roi_cfg is not None else False
    dip_cooldown_sec = float(getattr(roi_cfg, "dip_cooldown_sec", 0.50)) if roi_cfg is not None else 0.50
    dip_min_dist_px = int(getattr(roi_cfg, "dip_min_dist_px", 30)) if roi_cfg is not None else 30

    if encode_fn is None:
        def encode_fn(img):
            if img is None:
                return None
            ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            return buf if ok else None

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        log_cb(f"❌ [MovingCam] Could not open video: {video_path}")
        return None

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    fps_source = "container"
    if fps <= 0 or not np.isfinite(fps):
        fps = 25.0
        fps_source = "default_25"
        logger.warning("[MovingCam] %s: the frame rate is unreadable, 25 fps assumed", video_name)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    do_deinterlace = needs_deinterlace(video_path)

    est_focal_px = None
    if lg_mod is not None:
        est_focal_px = lg_mod.estimate_video_focal_length(video_path, do_deinterlace=do_deinterlace)
        if est_focal_px is not None:
            log_cb(f"   [MovingCam] Auto-estimated camcorder focal length: f1x={est_focal_px:.1f} px")

    detector = MovingCameraMouseDetector(yolo_engine=yolo_engine)
    rail_est: Optional[DynamicLadderLineEstimator] = None
    pano_builder: Optional[CylindricalPanoramaBuilder] = None

    first_frame = None
    raw_records = []
    positions_05: list[tuple[float, float]] = []
    rail_world_hints: list[tuple[float, float]] = []
    prev_world_x = None
    prev_det_sec = -999.0
    local_pitch_px = None
    fh, fw = 1080, 1440

    if status_cb:
        status_cb("MovingCam Pass 1 (Panorama & Tracking)...")

    frame_idx = 0
    try:
        while True:
            if stop_check is not None and stop_check():
                return None
            if stride > 1 and (frame_idx % stride != 0):
                if not cap.grab():
                    break
                frame_idx += 1
                continue

            ret, raw_frame = cap.read()
            if not ret or raw_frame is None:
                break

            frame = deinterlace_frame(raw_frame) if do_deinterlace else raw_frame
            if first_frame is None:
                first_frame = frame.copy()
                fh, fw = frame.shape[:2]
                rail_est = DynamicLadderLineEstimator(fh, fw)
                pano_builder = CylindricalPanoramaBuilder(fh, fw, focal_px=est_focal_px, ps=0.5)

            cyl = pano_builder.warp_frame_1x(frame)
            gray_c = cv2.cvtColor(cyl, cv2.COLOR_BGR2GRAY)
            hsv_c = cv2.cvtColor(cyl, cv2.COLOR_BGR2HSV)
            sec = frame_idx / fps

            det = detector.detect(
                cyl,
                gray=gray_c,
                hsv=hsv_c,
                rail_estimator=rail_est,
                prev_world_x=prev_world_x,
                cum_cam_x=2.0 * pano_builder.cur_x_s,
                dt_since_prev=sec - prev_det_sec,
            )
            mouse_bbox = det["bbox"] if det is not None else None
            rail_est.update(gray_c, mouse_bbox=mouse_bbox)
            local_pitch_px = estimate_local_rung_pitch(gray_c, rail_est, mouse_bbox=mouse_bbox, prev_pitch=local_pitch_px)
            red_hit = detect_vertical_red_line(cyl)
            red_x = red_hit[0] if red_hit is not None else None

            px_s, py_s = pano_builder.localize_and_add(cyl, mouse_bbox_1x=mouse_bbox)
            positions_05.append((px_s, py_s))

            if det is not None:
                prev_world_x = 2.0 * px_s + det["center"][0]
                prev_det_sec = sec
                if rail_est.initialized:
                    mcx_d = float(det["center"][0])
                    rail_world_hints.append((px_s + 0.5 * mcx_d, py_s + 0.5 * float(rail_est.rail_y_at(mcx_d))))

            raw_records.append({
                "frame_idx": frame_idx,
                "sec": sec,
                "px_s": px_s,
                "py_s": py_s,
                "det": det,
                "rel_y": (det["center"][1] - rail_est.rail_y_at(det["center"][0])) if det is not None else None,
                "pitch_px": local_pitch_px,
                "red_x": red_x,
            })

            if status_cb and total_frames > 0 and (frame_idx % (stride * 25) == 0):
                pct = min(65, int(round(65.0 * frame_idx / total_frames)))
                status_cb(f"MovingCam {pct}%")

            frame_idx += 1
    finally:
        cap.release()

    if first_frame is None or pano_builder is None:
        return None

    # Build clean mouse-free panorama & global rail curve anchored to Pass-1 rung observations
    pano_info = pano_builder.build_panorama(positions_05, rail_world_hints=rail_world_hints)
    min_x_s = float(pano_info["min_x_s"])
    min_y_s = float(pano_info["min_y_s"])
    pw_s = int(pano_info["pw_s"])
    ph_s = int(pano_info["ph_s"])
    rail_y_s = pano_info["rail_y_s"]
    xs_u_s = np.arange(pw_s, dtype=np.float64)

    frame_records = []
    rec_by_fidx = {}
    for rec in raw_records:
        cam_x = 2.0 * (rec["px_s"] - min_x_s)
        cam_y = 2.0 * (rec["py_s"] - min_y_s)
        det_r = rec["det"]
        rel_y_r = rec["rel_y"]
        if det_r is not None:
            u_s = (rec["px_s"] - min_x_s) + 0.5 * det_r["center"][0]
            y_rail_g = 2.0 * (float(np.interp(u_s, xs_u_s, rail_y_s)) - (rec["py_s"] - min_y_s))
            rel_y_r = det_r["center"][1] - y_rail_g
        fr_item = {
            "frame_idx": rec["frame_idx"],
            "sec": rec["sec"],
            "cam_x": cam_x,
            "cam_y": cam_y,
            "ox_s": rec["px_s"] - min_x_s,
            "oy_s": rec["py_s"] - min_y_s,
            "det": det_r,
            "rel_y": rel_y_r,
            "dip": None,
            "pitch_px": rec["pitch_px"],
            "red_x": rec["red_x"],
        }
        frame_records.append(fr_item)
        rec_by_fidx[rec["frame_idx"]] = fr_item

    scored = segment_and_score_runs(
        frame_records,
        fps=fps,
        gate_dist_cm=gate_dist_cm,
        target_runs=target_runs,
        lock_lr=lock_lr,
        bidirectional=bidirectional,
        dip_cooldown_sec=dip_cooldown_sec,
        dip_min_dist_px=dip_min_dist_px,
        frame_shape=(fh, fw),
        stride=stride,
        encode_fn=encode_fn,
    )
    runs = scored["runs"]
    px_per_cm = scored["px_per_cm"]

    # Register calibrated ladder_model.json onto the stitched panorama (using detected red-gate span hint when available)
    ladder_reg = None
    cfg_model_path = ladder_model_path or (getattr(roi_cfg, "ladder_model_path", None) if roi_cfg is not None else None)
    if lg_mod is not None:
        ladder_model = lg_mod.load_ladder_model(cfg_model_path, video_path=video_path)
        if ladder_model is not None:
            log_cb(
                f"   [LadderModel] Source: {os.path.basename(ladder_model.source_path)} "
                f"({len(ladder_model.rungs_mm)} rungs, {ladder_model.length_mm:.1f} mm)"
            )
            rs_vals = [float(r["start_red_wx"]) for r in runs if r.get("start_red_wx") is not None]
            rf_vals = [float(r["finish_red_wx"]) for r in runs if r.get("finish_red_wx") is not None]
            gate_hint = None
            if rs_vals and rf_vals:
                g_lo = 0.5 * min(float(np.median(rs_vals)), float(np.median(rf_vals)))
                g_hi = 0.5 * max(float(np.median(rs_vals)), float(np.median(rf_vals)))
                if g_hi - g_lo >= 0.25 * pw_s:
                    gate_hint = (g_lo, g_hi)
            traj = estimate_nose_trajectory_extent_u_s(frame_records, runs)
            pref_flip = getattr(roi_cfg, "ladder_flipped", False) if roi_cfg is not None else False
            ladder_reg = lg_mod.register_ladder_model_to_panorama(
                pano_info["pano_gray_s"],
                pano_info["pano_valid_s"],
                rail_y_s,
                pano_builder.focal_s,
                ladder_model,
                ps=0.5,
                gate_hint_u_s=gate_hint,
                trajectory_u_s=(traj[0], traj[1]) if traj is not None else None,
                trajectory_dir=traj[2] if traj is not None else 1.0,
                preferred_flipped=pref_flip,
            )
            if traj is not None:
                log_cb(
                    f"   [LadderModel] trajectory prior u_s={traj[0]:.0f}..{traj[1]:.0f} (dir {traj[2]:+.0f}) | "
                    f"gates u_s={ladder_reg.get('u_start_s', 0.0):.0f}..{ladder_reg.get('u_end_s', 0.0):.0f} | "
                    f"dev={ladder_reg.get('trajectory_dev')} | margin={ladder_reg.get('candidate_margin')}"
                )
            log_cb(
                f"   [LadderModel] valid={ladder_reg['valid']} | rungs={ladder_reg.get('matched_rungs', 0)}/{ladder_reg.get('total_rungs', 0)} | "
                f"empty={ladder_reg.get('clean_empties', 0)}/{ladder_reg.get('total_empties', 0)} | "
                f"flipped={ladder_reg.get('flipped', False)} | res={ladder_reg.get('median_residual_mm', 99.9):.2f}mm | "
                f"conf={ladder_reg.get('confidence', 0.0):.3f}"
            )

    # Uniform calibrated timing: nose crossing of the ladder_model.json start / goal gates.
    # Overrides the red-tape / plateau heuristics so every run of every video is scored the same way.
    if ladder_reg is not None and ladder_reg.get("valid"):
        for r in runs:
            gt = compute_ladder_gate_timing(frame_records, ladder_reg, r)
            if gt is None:
                r["timing_source"] = f"HEURISTIC_{r.get('gate_source', 'AUTO')}"
                continue
            r["start_time_heuristic"] = r["start_time"]
            r["end_time_heuristic"] = r["end_time"]
            r["start_time"] = gt["start_time"]
            r["end_time"] = gt["end_time"]
            r["transit_time"] = gt["transit_time"]
            r["start_frame"] = gt["start_frame"]
            r["end_frame"] = gt["end_frame"]
            r["timing_source"] = gt["timing_source"]
            r["start_bracket_s"] = gt["start_bracket_s"]
            r["finish_bracket_s"] = gt["finish_bracket_s"]
            r["nose_track_mm"] = gt["nose_track"]
            r["ladder_span_mm"] = gt["gate_span_mm"]
            r["ladder_speed_cm_s"] = (gt["gate_span_mm"] / 10.0) / max(1e-3, gt["transit_time"])
            # Pass 2 fault gating uses the calibrated gate columns, and also visits frames between
            # the nose gates that the heuristic trimming may have cut off.
            r["start_red_wx"] = gt["start_gate_wx"]
            r["finish_red_wx"] = gt["finish_gate_wx"]
            seg_set = set(int(f) for f in r.get("seg_frames", []))
            seg_set.update(gt["window_frames"])
            r["seg_frames"] = sorted(seg_set)
            log_cb(
                f"   [LadderTiming] Run #{r['run_num']}: nose {gt['start_time']:.2f}s -> {gt['end_time']:.2f}s "
                f"= {gt['transit_time']:.2f}s ({gt['timing_source']}; heuristic was "
                f"{r['start_time_heuristic']:.2f}->{r['end_time_heuristic']:.2f}s)"
            )
    else:
        for r in runs:
            r["timing_source"] = f"HEURISTIC_{r.get('gate_source', 'AUTO')}"

    # Map active-run frame indices for fast Pass 2 background-subtracted paw-slip analysis
    fidx_to_run = {}
    for r in runs:
        for fi in r.get("seg_frames", []):
            if fi >= 0:
                fidx_to_run[int(fi)] = r

    run_raw_dips: dict[int, list[dict]] = {r["run_num"]: [] for r in runs}

    if fidx_to_run:
        if status_cb:
            status_cb("MovingCam Pass 2 (Panorama BG-Diff Paw Faults)...")
        max_active_f = max(fidx_to_run.keys())
        cap2 = cv2.VideoCapture(video_path)
        audit_writer = None
        if cap2.isOpened():
            try:
                pano_bg_s = pano_info["pano_bg_s"]
                pano_gray_s = pano_info["pano_gray_s"]
                pano_valid_s = pano_info["pano_valid_s"]
                valid_1x_s = pano_builder.valid_s
                ws_s, hs_s = pano_builder.ws, pano_builder.hs
                xs_poly_sample = np.linspace(0.0, float(fw - 1), 32, dtype=np.float64)
                xn_poly_sample = (xs_poly_sample - 0.5 * fw) / max(1.0, 0.5 * fw)

                cur_f = 0
                while cur_f <= max_active_f:
                    if stop_check is not None and stop_check():
                        break
                    if cur_f not in fidx_to_run:
                        if not cap2.grab():
                            break
                        cur_f += 1
                        continue

                    ret2, raw2 = cap2.read()
                    if not ret2 or raw2 is None:
                        break

                    frame_f = cur_f
                    cur_f += 1
                    rec2 = rec_by_fidx.get(frame_f)
                    run_obj = fidx_to_run[frame_f]
                    if rec2 is None:
                        continue
                    # Keep the exact (sequentially decoded) gate-crossing frames for the audit image;
                    # random seeking in .MTS streams is unreliable.
                    snap_keys = [
                        k for k, fk in (("_gate_snap_start", "start_frame"), ("_gate_snap_end", "end_frame"))
                        if frame_f == run_obj.get(fk) and str(run_obj.get("timing_source", "")).startswith("LADDER_")
                    ]
                    if snap_keys:
                        cyl_snap = pano_builder.warp_frame_1x(deinterlace_frame(raw2) if do_deinterlace else raw2)
                        for k in snap_keys:
                            run_obj[k] = (cyl_snap, float(rec2["ox_s"]), rec2.get("det"))
                    if rec2.get("det") is None:
                        continue

                    fr2 = deinterlace_frame(raw2) if do_deinterlace else raw2
                    cyl2 = pano_builder.warp_frame_1x(fr2)
                    gray2 = cv2.cvtColor(cyl2, cv2.COLOR_BGR2GRAY)
                    cyl2_s = cv2.resize(cyl2, (ws_s, hs_s), interpolation=cv2.INTER_AREA)
                    gray2_s = cv2.cvtColor(cyl2_s, cv2.COLOR_BGR2GRAY)
                    det2 = rec2["det"]

                    ox_ref, oy_ref = refine_frame_in_panorama(
                        gray2_s, pano_gray_s, pano_valid_s, valid_1x_s,
                        rec2["ox_s"], rec2["oy_s"], mouse_bbox_1x=det2["bbox"], ps=0.5,
                    )
                    rec2["ox_s"] = ox_ref
                    rec2["oy_s"] = oy_ref

                    def _rail_y_frame(x_1x: float, ox=ox_ref, oy=oy_ref) -> float:
                        u_s = float(np.clip(ox + 0.5 * float(x_1x), 0.0, float(pw_s - 1)))
                        return 2.0 * (float(np.interp(u_s, xs_u_s, rail_y_s)) - oy)

                    # Local quadratic approximation of the global panorama rail for snapshot/audit rendering
                    ys_poly_sample = np.array([_rail_y_frame(float(xp)) for xp in xs_poly_sample], dtype=np.float64)
                    c_frame = np.polyfit(xn_poly_sample, ys_poly_sample, 2)
                    scale_mult = float(np.clip(px_per_cm / 24.0, 1.0, 1.5))
                    fault_offset_pano = 4.0 * scale_mult
                    min_depth_pano = 8.0 * scale_mult
                    poly_approx = [float(c_frame[0]), float(c_frame[1]), float(c_frame[2]), 0.0, fault_offset_pano, float(fw)]

                    # Upsample ONLY the mouse local crop + clean border margin from panorama background
                    bx, by, bw, bh = det2["bbox"]
                    crop_x1 = max(0, bx - 36)
                    crop_y1 = max(0, by - 24)
                    crop_x2 = min(fw, bx + bw + 36)
                    crop_y2 = min(fh, by + bh + 110)

                    cx1_s = max(0, int(np.floor(ox_ref + 0.5 * crop_x1)))
                    cy1_s = max(0, int(np.floor(oy_ref + 0.5 * crop_y1)))
                    cx2_s = min(pw_s, int(np.ceil(ox_ref + 0.5 * crop_x2)))
                    cy2_s = min(ph_s, int(np.ceil(oy_ref + 0.5 * crop_y2)))
                    out_cw = crop_x2 - crop_x1
                    out_ch = crop_y2 - crop_y1

                    dip_cand = None
                    if (cx2_s > cx1_s + 4) and (cy2_s > cy1_s + 4) and out_cw > 20 and out_ch > 20:
                        # Use affine map from 0.5x panorama patch -> 1x frame crop for sub-pixel background alignment
                        M_bg = np.array(
                            [[2.0, 0.0, 2.0 * (cx1_s - ox_ref) - crop_x1], [0.0, 2.0, 2.0 * (cy1_s - oy_ref) - crop_y1]],
                            dtype=np.float32,
                        )
                        bg_bgr_crop = cv2.warpAffine(
                            pano_bg_s[cy1_s:cy2_s, cx1_s:cx2_s], M_bg, (out_cw, out_ch), flags=cv2.INTER_LINEAR
                        )
                        bg_gray_crop = cv2.cvtColor(bg_bgr_crop, cv2.COLOR_BGR2GRAY)
                        bg_valid_crop = cv2.warpAffine(
                            pano_valid_s[cy1_s:cy2_s, cx1_s:cx2_s], M_bg, (out_cw, out_ch), flags=cv2.INTER_NEAREST
                        )

                        is_dip, dx, dy, aspect, depth, meta = detect_panorama_bg_dip(
                            cyl2,
                            gray2,
                            bg_bgr_crop,
                            bg_gray_crop,
                            bg_valid_crop,
                            (crop_x1, crop_y1),
                            det2,
                            _rail_y_frame,
                            skin_fn=skin_fn,
                            fault_offset_px=fault_offset_pano,
                            min_depth_px=min_depth_pano,
                            classify_fn=classify_fn,
                            poly_approx=poly_approx,
                        )
                    else:
                        is_dip, dx, dy, aspect, depth, meta = False, 0, 0, 1.0, 0.0, {}

                    if is_dip:
                        wx_d = 2.0 * ox_ref + float(dx)
                        wy_d = 2.0 * oy_ref + float(dy)
                        sr_wx = run_obj.get("start_red_wx")
                        fr_wx = run_obj.get("finish_red_wx")
                        wtraj = run_obj.get("world_trajectory") or []
                        in_gates = True
                        if sr_wx is not None:
                            if wx_d < float(sr_wx) + 25.0:
                                in_gates = False
                        elif wtraj:
                            min_run_wx = min(float(pt[0]) for pt in wtraj)
                            if wx_d < min_run_wx + 45.0 * scale_mult:
                                in_gates = False
                        if fr_wx is not None:
                            if wx_d > float(fr_wx) - 25.0:
                                in_gates = False
                        elif wtraj:
                            max_run_wx = max(float(pt[0]) for pt in wtraj)
                            if wx_d > max_run_wx - 45.0 * scale_mult:
                                in_gates = False

                        # Suppress static overhanging metal rung tips & tag exact millimeter rung metadata
                        rung_tag = {}
                        if in_gates and ladder_reg is not None and ladder_reg.get("valid") and lg_mod is not None:
                            u_d_s = 0.5 * wx_d
                            x_mm_d = float(lg_mod.u_s_to_x_mm(ladder_reg, u_d_s))
                            r_info = lg_mod.nearest_rung_info(ladder_reg, x_mm_d)
                            frame_rungs = lg_mod.project_rungs_to_frame(ladder_reg, ox_ref, oy_ref, fw, fh, rail_y_s)
                            dy_below = max(0.0, float(dy) - float(_rail_y_frame(dx)))
                            near_overhang = any(
                                abs(float(dx) - (fr["frame_x_1x"] - fr["slant_dx_per_px"] * dy_below)) <= 5.0
                                for fr in frame_rungs
                            )
                            if near_overhang and float(meta.get("paw_skin_score", 0.0)) < 0.08 and float(depth) < 14.0:
                                in_gates = False
                            elif r_info is not None:
                                rung_tag = {
                                    "x_mm": round(x_mm_d, 2),
                                    "rung_id": r_info["rung_id"],
                                    "rung_x_mm": r_info["rung_x_mm"],
                                    "gap_from_prev_mm": r_info["gap_from_prev_mm"],
                                    "dist_to_rung_mm": r_info["dist_mm"],
                                }

                        if in_gates:
                            dip_cand = {
                                "x": int(dx),
                                "y": int(dy),
                                "world_x": float(wx_d),
                                "world_y": float(wy_d),
                                "sec": float(rec2["sec"]),
                                "dip_aspect": float(aspect),
                                "dip_depth": float(depth),
                                "body_left_x": int(bx),
                                "body_width": max(25, int(bw)),
                                "torso_left_x": int(meta.get("torso_left_x", bx)),
                                "torso_width": max(22, int(meta.get("torso_width", bw))),
                                "rel_pos_norm": float(meta.get("rel_pos_norm", 0.5)),
                                "paw_skin_score": float(meta.get("paw_skin_score", 0.0)),
                                "head_pitch_down": bool(meta.get("head_pitch_down", False)),
                                "move_dir": float(meta.get("move_dir", 1.0)),
                                "anatomy": meta.get("anatomy"),
                                "roi_offset": (0, 0),
                                "fault_y_at_dip": float(meta.get("fault_y_at_dip", _rail_y_frame(dx) + fault_offset_pano)),
                                "fault_curve_poly": poly_approx,
                                "frame_buf": encode_fn(cyl2),
                                "valid": True,
                                "save_crop": True,
                                "dlc_part": meta.get("dlc_part", "MELLSŐ LÁB (Lábhiba)"),
                                "dlc_code": meta.get("dlc_code", "PAW"),
                                "dlc_subcode": meta.get("dlc_subcode", "FOREPAW"),
                                **rung_tag,
                            }
                            run_raw_dips[run_obj["run_num"]].append(dip_cand)

                    if save_audit_overlay and audit_dir:
                        vis = cyl2.copy()
                        xs_ov = np.linspace(0, fw - 1, 72, dtype=np.int32)
                        rail_pts = np.array([[int(x), int(round(_rail_y_frame(float(x))))] for x in xs_ov], dtype=np.int32)
                        fault_pts = np.array([[int(x), int(round(_rail_y_frame(float(x)) + fault_offset_pano))] for x in xs_ov], dtype=np.int32)
                        cv2.polylines(vis, [rail_pts.reshape(-1, 1, 2)], False, (255, 190, 0), 2, cv2.LINE_AA)
                        cv2.polylines(vis, [fault_pts.reshape(-1, 1, 2)], False, (0, 0, 255), 2, cv2.LINE_AA)
                        if ladder_reg is not None and ladder_reg.get("valid") and lg_mod is not None:
                            for fr in lg_mod.project_rungs_to_frame(ladder_reg, ox_ref, oy_ref, fw, fh, rail_y_s):
                                rx_i = int(round(fr["frame_x_1x"]))
                                ry_i = int(round(fr["rail_y_1x"]))
                                if 4 <= rx_i < fw - 4:
                                    cv2.line(vis, (rx_i, ry_i - 16), (rx_i, ry_i + 6), (255, 220, 60), 1, cv2.LINE_AA)
                                    cv2.putText(vis, f"{fr['id']}", (rx_i - 8, ry_i + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 220, 60), 1)
                        red_x = rec2.get("red_x")
                        if red_x is not None:
                            cv2.line(vis, (int(red_x), int(fh * 0.08)), (int(red_x), int(fh * 0.72)), (0, 255, 255), 2)
                            cv2.putText(vis, f"RED GATE x={red_x}", (max(10, int(red_x) - 65), int(fh * 0.07)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                        cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)
                        for k_name, pt in (det2.get("keypoints") or {}).items():
                            if not k_name.endswith("_conf") and isinstance(pt, tuple):
                                cv2.circle(vis, pt, 4, (0, 255, 255), -1)
                        wx_now = 2.0 * ox_ref + det2["center"][0]
                        p_px = rec2.get("pitch_px")
                        p_str = f"{p_px:.1f}px" if p_px else "-"
                        cv2.putText(vis, f"R{run_obj['run_num']} t={rec2['sec']:.2f}s panoX={wx_now:.0f} pitch={p_str}",
                                    (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
                        if dip_cand is not None:
                            cv2.circle(vis, (dip_cand["x"], dip_cand["y"]), 16, (0, 0, 255), 3)
                            cv2.putText(vis, f"DIP {dip_cand['dlc_subcode']} ({dip_cand['dip_depth']:.0f}px)",
                                        (dip_cand["x"] - 45, dip_cand["y"] + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
                        vis_s = cv2.resize(vis, (960, 720))
                        if audit_writer is None:
                            os.makedirs(audit_dir, exist_ok=True)
                            ov_path = os.path.join(audit_dir, f"{safe_id}_moving_audit.mp4")
                            audit_writer = cv2.VideoWriter(ov_path, cv2.VideoWriter_fourcc(*"mp4v"), fps / stride, (960, 720))
                        audit_writer.write(vis_s)
            finally:
                cap2.release()
                if audit_writer is not None:
                    audit_writer.release()

    # Project all runs, heatmaps & dip markers directly onto the real stitched panorama
    pw_vis = int(pano_info["pw_vis"])
    ph_vis = int(pano_info["ph_vis"])
    vis_scale = float(pano_info["vis_scale"])
    s_w2v = 0.5 * vis_scale
    pano_vis = pano_info["pano_vis"].copy()
    pano_faded = pano_info["pano_faded"].copy()

    # Determine panoramic Start/Finish gate columns (preserve red tape gates when detected; apply calibrated px_per_cm)
    red_starts = [float(r["start_red_wx"]) for r in runs if r.get("start_red_wx") is not None]
    red_finishes = [float(r["finish_red_wx"]) for r in runs if r.get("finish_red_wx") is not None]
    if ladder_reg is not None and ladder_reg.get("valid"):
        cal_span_1x = abs(float(ladder_reg["end_gate_u_s"]) - float(ladder_reg["start_gate_u_s"])) * 2.0
        cal_len_cm = max(1.0, abs(float(ladder_reg["end_gate_x_mm"]) - float(ladder_reg["start_gate_x_mm"])) / 10.0)
        px_per_cm = cal_span_1x / cal_len_cm

    if red_starts and red_finishes:
        lg_pano = int(np.clip(round(float(np.median(red_starts)) * s_w2v), 12, pw_vis - 60))
        rg_pano = int(np.clip(round(float(np.median(red_finishes)) * s_w2v), lg_pano + 45, pw_vis - 12))
    elif ladder_reg is not None and ladder_reg.get("valid"):
        u_sg_vis = float(ladder_reg["start_gate_u_s"]) * vis_scale
        u_eg_vis = float(ladder_reg["end_gate_u_s"]) * vis_scale
        lg_pano = int(np.clip(round(min(u_sg_vis, u_eg_vis)), 12, pw_vis - 60))
        rg_pano = int(np.clip(round(max(u_sg_vis, u_eg_vis)), lg_pano + 45, pw_vis - 12))
    else:
        all_wx_starts = [r["world_trajectory"][0][0] for r in runs if r.get("world_trajectory")]
        all_wx_ends = [r["world_trajectory"][-1][0] for r in runs if r.get("world_trajectory")]
        if all_wx_starts and all_wx_ends:
            lo_wx = min(float(np.median(all_wx_starts)), float(np.median(all_wx_ends)))
            hi_wx = max(float(np.median(all_wx_starts)), float(np.median(all_wx_ends)))
            lg_pano = int(np.clip(round(lo_wx * s_w2v), 12, pw_vis - 60))
            rg_pano = int(np.clip(round(hi_wx * s_w2v), lg_pano + 45, pw_vis - 12))
        else:
            lg_pano = int(round(pw_vis * 0.12))
            rg_pano = int(round(pw_vis * 0.88))

    # Draw global curved rail & curved red fault line + calibrated rungs + Start/Finish gate markers
    xs_v = np.arange(pw_vis, dtype=np.int32)
    rail_ys_v = np.clip(
        np.round(np.interp(xs_v / max(0.05, vis_scale), xs_u_s, rail_y_s) * vis_scale), 4, ph_vis - 4
    ).astype(np.int32)
    fault_ys_v = np.clip(np.round(rail_ys_v + 4.0 * vis_scale), 4, ph_vis - 4).astype(np.int32)
    pts_rail_v = np.stack([xs_v, rail_ys_v], axis=1).reshape(-1, 1, 2)
    pts_fault_v = np.stack([xs_v, fault_ys_v], axis=1).reshape(-1, 1, 2)
    cv2.polylines(pano_vis, [pts_rail_v], False, (255, 200, 0), 1, cv2.LINE_AA)
    cv2.polylines(pano_vis, [pts_fault_v], False, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.polylines(pano_faded, [pts_rail_v], False, (190, 205, 220), 2, cv2.LINE_AA)
    cv2.polylines(pano_faded, [pts_fault_v], False, (165, 165, 235), 2, cv2.LINE_AA)

    if ladder_reg is not None and ladder_reg.get("valid"):
        for rg in ladder_reg["rungs"]:
            vx_r = int(np.clip(round(float(rg["u_s"]) * vis_scale), 2, pw_vis - 3))
            vy_r = int(rail_ys_v[vx_r])
            tick_col = (0, 225, 255) if float(rg["hit_score"]) >= 0.22 else (140, 150, 170)
            cv2.line(pano_vis, (vx_r, max(4, vy_r - int(18 * vis_scale))), (vx_r, min(ph_vis - 4, vy_r + 6)), tick_col, 1, cv2.LINE_AA)
            lbl_y = min(ph_vis - 8, vy_r + (18 if (rg["id"] % 2 == 1) else 30))
            cv2.putText(pano_vis, f"{rg['id']}", (vx_r - 7, lbl_y), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (15, 35, 65), 1, cv2.LINE_AA)
            cv2.line(pano_faded, (vx_r, max(4, vy_r - int(12 * vis_scale))), (vx_r, min(ph_vis - 4, vy_r + 4)), (195, 210, 225), 1, cv2.LINE_AA)

    for img_p in (pano_vis, pano_faded):
        cv2.line(img_p, (lg_pano, int(ph_vis * 0.12)), (lg_pano, int(ph_vis * 0.88)), (60, 190, 60), 2, cv2.LINE_AA)
        cv2.line(img_p, (rg_pano, int(ph_vis * 0.12)), (rg_pano, int(ph_vis * 0.88)), (60, 60, 220), 2, cv2.LINE_AA)

    os.makedirs(output_dir, exist_ok=True)
    pano_out_path = os.path.join(output_dir, f"egyed_{safe_id}_panorama.jpg")
    save_image_unicode(pano_out_path, pano_vis)
    if audit_dir:
        os.makedirs(audit_dir, exist_ok=True)
        save_image_unicode(os.path.join(audit_dir, f"{safe_id}_panorama.jpg"), pano_vis)

    ortho_out_path = None
    ortho_info = None
    if ladder_reg is not None and ladder_reg.get("valid") and lg_mod is not None:
        ortho_info = lg_mod.build_orthographic_ladder_panorama(
            pano_info["pano_bg_s"],
            pano_info["pano_valid_s"],
            rail_y_s,
            ladder_reg,
            px_per_mm=4.0,
        )
        ortho_out_path = os.path.join(output_dir, f"egyed_{safe_id}_ladder_ortho.jpg")
        reg_json_path = os.path.join(output_dir, f"egyed_{safe_id}_ladder_registration.json")
        with open(reg_json_path, "w", encoding="utf-8") as rfh:
            json.dump(ladder_reg, rfh, indent=2, ensure_ascii=False)

    pano_vis_buf = encode_fn(pano_vis)
    pano_faded_buf = encode_fn(pano_faded)

    master_white = np.full((ph_vis, pw_vis, 3), 255, dtype=np.uint8)
    session_traj_pano = []
    for r in runs:
        # Build true-world trajectory onto the stitched panorama image (5-pt median smoothing on ox_s)
        run_recs = [
            rec_by_fidx[int(fi)]
            for fi in r.get("seg_frames", [])
            if int(fi) in rec_by_fidx and rec_by_fidx[int(fi)].get("det") is not None
        ]
        ox_vals = [float(rf["ox_s"]) for rf in run_recs]
        med_oxs = [
            float(np.median(ox_vals[max(0, k - 2) : min(len(ox_vals), k + 3)]))
            for k in range(len(ox_vals))
        ]
        pano_traj = []
        for k_rf, rec_f in enumerate(run_recs):
            cx_f, cy_f = rec_f["det"]["center"]
            wx_1x = 2.0 * med_oxs[k_rf] + cx_f
            wy_1x = 2.0 * rec_f["oy_s"] + cy_f
            vx = int(np.clip(round(wx_1x * s_w2v), 0, pw_vis - 1))
            vy = int(np.clip(round(wy_1x * s_w2v), 0, ph_vis - 1))
            pano_traj.append((vx, vy, float(rec_f["sec"])))

        if pano_traj:
            r["trajectory"] = pano_traj
            session_traj_pano.extend(pano_traj)

        merged_dips = _merge_dips_in_run(
            run_raw_dips.get(r["run_num"], []),
            dip_cooldown_sec=dip_cooldown_sec,
            dip_min_dist_px=dip_min_dist_px,
            px_per_cm=px_per_cm,
        )
        if str(r.get("timing_source", "")).startswith("LADDER_"):
            # Faults only between the calibrated nose start / goal crossings
            merged_dips = [
                d for d in merged_dips
                if float(r["start_time"]) - 0.05 <= float(d["sec"]) <= float(r["end_time"]) + 0.05
            ]
        for d_i, d in enumerate(merged_dips, start=1):
            d["zone_x"] = int(np.clip(round(d["world_x"] * s_w2v), 0, pw_vis - 1))
            d["summary_y"] = int(np.clip(round(d["world_y"] * s_w2v), 0, ph_vis - 1))
            d["fault_num"] = d_i
            d["rel_s"] = round(float(d["sec"]) - float(r["start_time"]), 3)
        r["dips"] = merged_dips

        ladder_kin_done = False
        if (
            str(r.get("timing_source", "")).startswith("LADDER_")
            and ladder_reg is not None and ladder_reg.get("valid") and lg_mod is not None
        ):
            ladder_kin_done = _recompute_run_metrics_in_gate_window(
                r, run_recs, ladder_reg, px_per_cm, stride, s_w2v, pw_vis, ph_vis
            )
            if ladder_kin_done and pano_traj:
                session_traj_pano = session_traj_pano[: -len(pano_traj)] + r["trajectory"]

        # Map freeze & hesitation X positions onto panorama gates
        r["freezes"] = r["freezes"] if ladder_kin_done else [
            (
                fs, fe, fd,
                int(np.clip(round(lg_pano + ((fx - scored["left_gate_x"]) / max(1, scored["right_gate_x"] - scored["left_gate_x"])) * (rg_pano - lg_pano)), 0, pw_vis - 1)),
                int(round(rail_ys_v[pw_vis // 2] - 40)),
            )
            for fs, fe, fd, fx, _fy in r.get("freezes", [])
        ]
        r["micro_hesitations"] = r["micro_hesitations"] if ladder_kin_done else [
            (
                fs, fe, fd,
                int(np.clip(round(lg_pano + ((fx - scored["left_gate_x"]) / max(1, scored["right_gate_x"] - scored["left_gate_x"])) * (rg_pano - lg_pano)), 0, pw_vis - 1)),
                int(round(rail_ys_v[pw_vis // 2] - 40)),
            )
            for fs, fe, fd, fx, _fy in r.get("micro_hesitations", [])
        ]

        clean_canvas = _draw_run_summary_canvas(pw_vis, ph_vis, r["trajectory"], merged_dips)
        np.minimum(master_white, clean_canvas, out=master_white)
        r["clean_canvas_buf"] = encode_fn(clean_canvas)
        r.pop("clean_canvas_img", None)
        r["first_frame_buf"] = pano_vis_buf
        r["faded_bg_buf"] = pano_faded_buf

    v_roi_data = (
        0, 0, pw_vis, ph_vis,
        lg_pano, rg_pano,
        135, 24, 132, 62,
        bool(getattr(roi_cfg, "z_active", True)) if roi_cfg is not None else True,
        bool(getattr(roi_cfg, "kin_active", True)) if roi_cfg is not None else True,
        dip_cooldown_sec,
        dip_min_dist_px,
        gate_dist_cm,
        px_per_cm,
        stride,
        bool(getattr(roi_cfg, "use_gpu", True)) if roi_cfg is not None else True,
        True,
        bidirectional,
        str(target_runs),
        lock_lr,
    )

    for r in runs:
        paw_n = sum(1 for d in r["dips"] if d.get("dlc_code") == "PAW")
        nose_n = sum(1 for d in r["dips"] if d.get("dlc_code") == "NOSE")
        log_cb(
            f"   ✔ [#{animal_id} MovingCam] Run #{r['run_num']} ({r['direction']}, {r.get('gate_source', 'AUTO')}): "
            f"Time={r['transit_time']:.2f}s ({r['start_time']:.2f}->{r['end_time']:.2f}s, {r.get('timing_source', '')}) | "
            f"Speed={r['avg_speed_cm_s']:.1f} cm/s | PawFaults={paw_n} | Nose={nose_n} | Scale={px_per_cm:.2f} px/cm"
        )

    if ortho_info is not None and ortho_out_path is not None:
        ortho_vis_out = ortho_info["ortho_vis"].copy()
        oh, ow = ortho_vis_out.shape[:2]
        o_rail_y = float(ortho_info["rail_y_px"])
        for r in runs:
            for d in r.get("dips", []):
                if d.get("x_mm") is not None:
                    ox_d = int(np.clip(round(lg_mod.x_mm_to_ortho_x(ortho_info, float(d["x_mm"]))), 4, ow - 5))
                    oy_d = int(np.clip(round(o_rail_y + max(10.0, float(d.get("dip_depth", 12.0))) * 0.65), 10, oh - 32))
                    cv2.circle(ortho_vis_out, (ox_d, oy_d), 7, (0, 0, 255), 2, cv2.LINE_AA)
                    if d.get("rung_id") is not None:
                        cv2.putText(
                            ortho_vis_out,
                            f"R{r['run_num']}:#{d['rung_id']}",
                            (max(4, ox_d - 20), min(oh - 34, oy_d + 16)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.38,
                            (0, 0, 210),
                            1,
                            cv2.LINE_AA,
                        )
        save_image_unicode(ortho_out_path, ortho_vis_out)
        if audit_dir:
            save_image_unicode(os.path.join(audit_dir, f"{safe_id}_ladder_ortho.jpg"), ortho_vis_out)

    # Visual audit: the frame at each nose start / goal crossing with the calibrated gate line
    for r in runs:
        if not str(r.get("timing_source", "")).startswith("LADDER_"):
            r.pop("_gate_snap_start", None)
            r.pop("_gate_snap_end", None)
            continue
        try:
            _save_gate_crossing_snapshots(
                r, os.path.join(output_dir, f"egyed_{safe_id}_futas_{r['run_num']}_start_cel.jpg")
            )
        except Exception as exc:  # noqa: BLE001 - audit image must never break the analysis
            log_cb(f"⚠️ [LadderTiming] Snapshot failed for run #{r['run_num']}: {exc}")
        finally:
            r.pop("_gate_snap_start", None)
            r.pop("_gate_snap_end", None)

    faults_csv_path = None
    try:
        faults_csv_path = write_moving_fault_timestamps_csv(
            runs, os.path.join(output_dir, f"egyed_{safe_id}_letra_hibak.csv"), animal_id, video_name
        )
    except OSError as exc:
        log_cb(f"⚠️ [MovingCam] Fault CSV write failed: {exc}")

    return {
        "uid": uid,
        "video_name": video_name,
        "faults_csv_path": faults_csv_path,
        "animal_id": str(animal_id),
        "safe_id": safe_id,
        "output_dir": output_dir,
        "moving_camera": True,
        "calib_source": "mozgo_kamera",
        "scale_source": scored.get("scale_source", SCALE_SOURCE_GATE),
        "fps_source": fps_source,
        "panorama_path": pano_out_path,
        "ortho_panorama_path": ortho_out_path,
        "ladder_registration": ladder_reg,
        "first_frame_buf": pano_vis_buf,
        "faded_bg_buf": pano_faded_buf,
        "master_white_buf": encode_fn(master_white),
        "roi_data": v_roi_data,
        "runs": runs,
        "session_trajectory": session_traj_pano or scored["session_trajectory"],
    }


class OverheadCorridorAnalyzer:
    """
    Perspective-rectified overhead corridor analyzer (*felulrol*.MOV) for measuring
    lateral drift (weaving, bias, max excursion, straightness) and forward speed.
    """

    def __init__(self, corridor_length_cm: float = 60.0, corridor_width_cm: float = 8.0):
        self.corridor_length_cm = float(corridor_length_cm)
        self.corridor_width_cm = float(corridor_width_cm)
        self.rect_w = 200  # 25 px/cm lateral for 8 cm width
        self.rect_h = 1200  # 20 px/cm longitudinal for 60 cm length
        self.px_per_cm_x = self.rect_w / max(1.0, self.corridor_width_cm)
        self.px_per_cm_y = self.rect_h / max(1.0, self.corridor_length_cm)

    @staticmethod
    def compute_median_bg(cap: cv2.VideoCapture, num_samples: int = 25) -> Optional[np.ndarray]:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        samples = []
        if total > 6:
            idxs = np.linspace(0, max(1, total - 2), min(num_samples, total), dtype=int)
            for idx in idxs:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ret, frm = cap.read()
                if ret and frm is not None:
                    samples.append(frm)
        else:
            for _ in range(num_samples):
                ret, frm = cap.read()
                if not ret or frm is None:
                    break
                samples.append(frm)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        if not samples:
            return None
        return np.median(np.stack(samples, axis=0), axis=0).astype(np.uint8)

    @staticmethod
    def auto_detect_corridor_quad(bg_bgr: np.ndarray) -> np.ndarray:
        """
        Detects the 4 inner corners [TL, TR, BR, BL] of the overhead perspective ladder corridor.
        Identifies the foreground shelf horizon and the two converging side plexiglass rails.
        """
        h, w = bg_bgr.shape[:2]
        gray = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2GRAY)

        # 1. Find the bottom shelf cutoff (beige horizontal occluder in lower ~30% of portrait view)
        y_bot = int(round(h * 0.70))
        row_grad = np.mean(np.abs(np.diff(gray[int(h * 0.55) : int(h * 0.85), :].astype(np.float32), axis=0)), axis=1)
        if row_grad.size > 10:
            # Smooth and find strongest horizontal edge corresponding to shelf top
            sm_g = np.convolve(row_grad, np.ones(7) / 7.0, mode="same")
            cand_y = int(h * 0.55) + int(np.argmax(sm_g))
            if int(h * 0.62) <= cand_y <= int(h * 0.78):
                y_bot = cand_y - 8

        y_top = int(round(h * 0.24))

        # Default calibrated fallback geometry matching overhead portrait filming setup
        fallback_tl_x = 0.48 * w
        fallback_tr_x = 0.69 * w
        fallback_bl_x = 0.12 * w
        fallback_br_x = 0.80 * w

        # Primary detector: translucent lavender/blue-gray plexiglass corridor rails
        def _fit_line_x_of_y(ys_arr, xs_arr):
            slopes = []
            for i in range(len(ys_arr)):
                for j in range(i + 1, len(ys_arr)):
                    dy_ij = ys_arr[j] - ys_arr[i]
                    if abs(dy_ij) >= 40.0:
                        slopes.append((xs_arr[j] - xs_arr[i]) / dy_ij)
            if not slopes:
                return None
            m = float(np.median(slopes))
            b = float(np.median(xs_arr - m * ys_arr))
            inl = np.abs((m * ys_arr + b) - xs_arr) < 18.0
            if int(np.count_nonzero(inl)) >= 4:
                poly = np.polyfit(ys_arr[inl], xs_arr[inl], 1)
                m, b = float(poly[0]), float(poly[1])
            return m, b

        def _refine_y_top(tl_x_in: float, tr_x_in: float, bl_x_in: float, br_x_in: float) -> np.ndarray:
            """Pushes y_top down past yellow wall cards and beige cardboard tunnel exits, or up on close-up views."""
            ml = (bl_x_in - tl_x_in) / max(1.0, float(y_bot - y_top))
            mr = (br_x_in - tr_x_in) / max(1.0, float(y_bot - y_top))
            y_top_new = y_top
            if bg_bgr.ndim == 3 and bg_bgr.shape[2] >= 3:
                b_c = bg_bgr[:, :, 0].astype(np.float32)
                g_c = bg_bgr[:, :, 1].astype(np.float32)
                r_c = bg_bgr[:, :, 2].astype(np.float32)
                warm = 0.5 * (r_c + g_c) - b_c

                def _warm_med_at(yy: int) -> float:
                    xl = int(np.clip(tl_x_in + ml * (yy - y_top), 0, w - 2))
                    xr = int(np.clip(tr_x_in + mr * (yy - y_top), xl + 2, w - 1))
                    cw = xr - xl
                    xl_in = xl + int(0.15 * cw)
                    xr_in = max(xl_in + 2, xr - int(0.15 * cw))
                    strip_w = warm[max(0, yy - 6) : min(h, yy + 7), xl_in:xr_in]
                    return float(np.median(strip_w)) if strip_w.size > 0 else 0.0

                warm_end = y_top
                found_mid_warm = False
                for frac in np.linspace(0.20, 0.48, 29):
                    yy = int(round(float(frac) * h))
                    if _warm_med_at(yy) > 16.0:
                        warm_end = max(warm_end, yy)
                        found_mid_warm = True
                if found_mid_warm:
                    cand_top = int(np.clip(max(y_top, warm_end + 8), int(round(0.22 * h)), int(round(0.48 * h))))
                else:
                    # Zoomed-in framing: cardboard exit sits high near top edge (0.03..0.20*h)
                    warm_hi = int(round(0.03 * h))
                    found_hi_warm = False
                    for frac in np.linspace(0.03, 0.20, 18):
                        yy = int(round(float(frac) * h))
                        if _warm_med_at(yy) > 12.0:
                            warm_hi = max(warm_hi, yy)
                            found_hi_warm = True
                    if found_hi_warm:
                        cand_top = int(np.clip(warm_hi + 6, int(round(0.05 * h)), y_top))
                    else:
                        cand_top = y_top
                if (y_bot - cand_top) >= int(0.25 * h):
                    y_top_new = cand_top
            tl_out = float(np.clip(tl_x_in + ml * (y_top_new - y_top), 0.0, w - 1.0))
            tr_out = float(np.clip(tr_x_in + mr * (y_top_new - y_top), 0.0, w - 1.0))
            if (tr_out - tl_out) < 0.035 * w or (br_x_in - bl_x_in) <= (tr_out - tl_out):
                y_top_new = y_top
                tl_out, tr_out = tl_x_in, tr_x_in
            return np.array(
                [
                    [tl_out, float(y_top_new)],
                    [tr_out, float(y_top_new)],
                    [br_x_in, float(y_bot)],
                    [bl_x_in, float(y_bot)],
                ],
                dtype=np.float32,
            )

        if bg_bgr.ndim == 3 and bg_bgr.shape[2] >= 3:
            b_ch = bg_bgr[:, :, 0].astype(np.float32)
            g_ch = bg_bgr[:, :, 1].astype(np.float32)
            r_ch = bg_bgr[:, :, 2].astype(np.float32)
            blue_tint = np.maximum(0.0, b_ch - 0.5 * (g_ch + r_ch))
            k15 = np.ones(15, dtype=np.float32) / 15.0

            def _scan_blue_rails(y_lo_s: int, y_hi_s: int, n_strips: int, peak_min: float) -> Optional[np.ndarray]:
                if y_hi_s <= y_lo_s + 50:
                    return None
                strip_ys = np.linspace(y_lo_s, y_hi_s, n_strips, dtype=int)
                pair_ys, pair_lxs, pair_rxs = [], [], []
                for sy in strip_ys:
                    sy1, sy2 = max(0, sy - 10), min(h, sy + 11)
                    col_bt = np.mean(blue_tint[sy1:sy2, :], axis=0)
                    col_sm = np.convolve(col_bt, k15, mode="same")
                    p1 = int(np.argmax(col_sm))
                    if float(col_sm[p1]) < peak_min:
                        continue
                    tmp = col_sm.copy()
                    tmp[max(0, p1 - 90) : min(w, p1 + 91)] = 0.0
                    p2 = int(np.argmax(tmp))
                    if float(tmp[p2]) < peak_min:
                        continue
                    if abs(p2 - p1) < 0.14 * w:
                        continue
                    pair_ys.append(float(sy))
                    pair_lxs.append(float(min(p1, p2)))
                    pair_rxs.append(float(max(p1, p2)))
                if len(pair_ys) < 5:
                    return None
                ys_a = np.asarray(pair_ys, dtype=np.float64)
                fit_l = _fit_line_x_of_y(ys_a, np.asarray(pair_lxs, dtype=np.float64))
                fit_r = _fit_line_x_of_y(ys_a, np.asarray(pair_rxs, dtype=np.float64))
                if fit_l is None or fit_r is None:
                    return None
                m_l, b_l = fit_l
                m_r, b_r = fit_r
                tl_bt = float(np.clip(m_l * y_top + b_l, 0.0, w - 1.0))
                tr_bt = float(np.clip(m_r * y_top + b_r, 0.0, w - 1.0))
                bl_bt = float(np.clip(m_l * y_bot + b_l, 0.0, w - 1.0))
                br_bt = float(np.clip(m_r * y_bot + b_r, 0.0, w - 1.0))
                if (tr_bt - tl_bt) >= 0.04 * w and (br_bt - bl_bt) >= 0.28 * w and (br_bt - bl_bt) > (tr_bt - tl_bt):
                    return _refine_y_top(tl_bt, tr_bt, bl_bt, br_bt)
                return None

            quad_bt = _scan_blue_rails(int(round(h * 0.34)), min(y_bot - 12, int(round(h * 0.68))), 12, 4.0)
            if quad_bt is None:
                # Close-up tripod fallback: left lavender rail may exit frame above 0.35*h
                quad_bt = _scan_blue_rails(int(round(h * 0.08)), min(y_bot - 12, int(round(h * 0.72))), 18, 3.2)
            if quad_bt is not None:
                return quad_bt

        # 2. Fallback: Detect straight rail edges via Canny + HoughLinesP inside [y_top, y_bot]
        roi = gray[y_top:y_bot, :]
        blur = cv2.GaussianBlur(roi, (5, 5), 0)
        edges = cv2.Canny(blur, 35, 110)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=60, minLineLength=max(80, int(h * 0.10)), maxLineGap=30)

        left_cands = []
        right_cands = []
        if lines is not None:
            for ln in np.asarray(lines).reshape(-1, 4):
                x1, yy1, x2, yy2 = [float(v) for v in ln]
                y1_g, y2_g = yy1 + y_top, yy2 + y_top
                dy = y2_g - y1_g
                if abs(dy) < 60:
                    continue
                if dy < 0:
                    x1, y1_g, x2, y2_g = x2, y2_g, x1, y1_g
                    dy = -dy
                dx = x2 - x1
                slope_x_per_y = dx / dy
                x_at_top = x1 + slope_x_per_y * (y_top - y1_g)
                x_at_bot = x1 + slope_x_per_y * (y_bot - y1_g)
                length = float(np.hypot(dx, dy))

                # Left rail leans left going downward (negative dx/dy)
                if -0.95 <= slope_x_per_y <= -0.15 and 0.02 * w <= x_at_bot <= 0.45 * w and 0.25 * w <= x_at_top <= 0.65 * w:
                    left_cands.append((x_at_top, x_at_bot, length))
                # Right rail can be nearly vertical or lean slightly right depending on camera pan
                elif -0.12 <= slope_x_per_y <= 0.55 and 0.45 * w <= x_at_bot <= 0.94 * w and 0.42 * w <= x_at_top <= 0.85 * w:
                    right_cands.append((x_at_top, x_at_bot, length))

        # Horizontal Sobel gradient highlights ladder rungs inside the corridor
        rung_map = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))

        def _score_pair(l_cand, r_cand):
            tlx, blx, l_len = l_cand
            trx, brx, r_len = r_cand
            top_w = trx - tlx
            bot_w = brx - blx
            # Physical perspective ratio: bottom corridor width is ~2x-8x top width
            if not (0.035 * w <= top_w <= 0.28 * w):
                return -1e9
            if not (0.28 * w <= bot_w <= 0.78 * w):
                return -1e9
            ratio = bot_w / max(1.0, top_w)
            if ratio < 1.8 or ratio > 8.5:
                return -1e9
            # Sample rung energy strictly inside [xL(y), xR(y)] across 12 rows
            ys = np.linspace(y_top + 20, y_bot - 20, 12)
            inside_e = []
            for yv in ys:
                frac = (yv - y_top) / max(1.0, float(y_bot - y_top))
                xl = int(np.clip(round(tlx + frac * (blx - tlx) + 6), 0, w - 2))
                xr = int(np.clip(round(trx + frac * (brx - trx) - 6), xl + 1, w - 1))
                inside_e.append(float(np.mean(rung_map[int(yv) - 2 : int(yv) + 3, xl:xr])))
            # High mean rung density inside the corridor (empty table outside dilutes mean)
            return float(np.mean(inside_e)) + 0.005 * (l_len + r_len) - 0.03 * (bot_w / w * 100.0)

        best_pair = None
        best_sc = -1e9
        if left_cands and right_cands:
            left_top = sorted(left_cands, key=lambda c: -c[2])[:12]
            right_top = sorted(right_cands, key=lambda c: -c[2])[:12]
            for lc in left_top:
                for rc in right_top:
                    sc = _score_pair(lc, rc)
                    if sc > best_sc:
                        best_sc = sc
                        best_pair = (lc, rc)

        if best_pair is not None and best_sc > -1e6:
            tl_x, bl_x, _ = best_pair[0]
            tr_x, br_x, _ = best_pair[1]
        else:
            if left_cands:
                left_cands.sort(key=lambda c: -c[2])
                top_k = left_cands[: max(1, min(6, len(left_cands)))]
                tl_x = float(np.median([c[0] for c in top_k]))
                bl_x = float(np.median([c[1] for c in top_k]))
            else:
                tl_x, bl_x = fallback_tl_x, fallback_bl_x

            if right_cands:
                right_cands.sort(key=lambda c: -c[2])
                top_k = right_cands[: max(1, min(6, len(right_cands)))]
                tr_x = float(np.median([c[0] for c in top_k]))
                br_x = float(np.median([c[1] for c in top_k]))
            else:
                tr_x, br_x = fallback_tr_x, fallback_br_x

        # Sanity validation: ensure non-degenerate outward-flaring trapezoid
        if (tr_x - tl_x) < 0.035 * w or (br_x - bl_x) < 0.28 * w or (br_x - bl_x) <= (tr_x - tl_x):
            tl_x, tr_x, br_x, bl_x = fallback_tl_x, fallback_tr_x, fallback_br_x, fallback_bl_x

        return _refine_y_top(tl_x, tr_x, bl_x, br_x)

    def analyze_overhead_video(
        self,
        video_path: str,
        subject_id: str,
        stride: int = 2,
        quad: Optional[np.ndarray] = None,
        audit_dir: Optional[str] = None,
    ) -> dict:
        """
        Analyzes an overhead perspective recording (*felulrol.MOV) to compute per-run
        forward speed and lateral drift metrics in centimeters.
        """
        safe_id = "".join(c for c in str(subject_id) if c.isalnum() or c in ("-", "_")) or "1"
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return {"subject_id": subject_id, "video_name": os.path.basename(video_path), "runs": []}

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        if fps <= 0:
            fps = 30.0

        bg_bgr = self.compute_median_bg(cap, num_samples=25)
        if bg_bgr is None:
            cap.release()
            return {"subject_id": subject_id, "video_name": os.path.basename(video_path), "runs": []}

        src_quad = np.asarray(quad, dtype=np.float32) if quad is not None else self.auto_detect_corridor_quad(bg_bgr)
        dst_rect = np.array(
            [[0, 0], [self.rect_w - 1, 0], [self.rect_w - 1, self.rect_h - 1], [0, self.rect_h - 1]],
            dtype=np.float32,
        )
        H_mat = cv2.getPerspectiveTransform(src_quad, dst_rect)

        bg_rect = cv2.warpPerspective(bg_bgr, H_mat, (self.rect_w, self.rect_h))
        bg_rect_gray = cv2.cvtColor(bg_rect, cv2.COLOR_BGR2GRAY)

        # Mask outer 10% left/right walls to exclude plexiglass mirror reflections completely
        wall_margin = max(12, int(round(self.rect_w * 0.10)))
        k_open = np.ones((5, 5), np.uint8)
        k_close = np.ones((9, 9), np.uint8)

        samples = []  # (sec, u_px, v_px)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        fidx = 0
        try:
            while True:
                if stride > 1 and (fidx % stride != 0):
                    if not cap.grab():
                        break
                    fidx += 1
                    continue
                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                rect = cv2.warpPerspective(frame, H_mat, (self.rect_w, self.rect_h))
                rect_g = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
                rect_hsv = cv2.cvtColor(rect, cv2.COLOR_BGR2HSV)

                # Dark mouse relative to static corridor background, excluding blue gloves / colored hands
                fg = (cv2.subtract(bg_rect_gray, rect_g) > 28) & (rect_g < 105) & (rect_hsv[:, :, 1] < 85)
                fg[:, :wall_margin] = False
                fg[:, self.rect_w - wall_margin :] = False

                fg_u8 = fg.astype(np.uint8) * 255
                fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_OPEN, k_open)
                fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, k_close)

                contours, _ = cv2.findContours(fg_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                best_pt = None
                best_score = -1e9
                mid_u = self.rect_w * 0.5
                for c in contours:
                    area = cv2.contourArea(c)
                    if area < 350 or area > 40000:
                        continue
                    M = cv2.moments(c)
                    if M["m00"] <= 0:
                        continue
                    cu = float(M["m10"] / M["m00"])
                    cv_y = float(M["m01"] / M["m00"])
                    # Prefer large, centrally located contours (reject side reflections)
                    center_bonus = 1.0 - min(1.0, abs(cu - mid_u) / (0.5 * self.rect_w))
                    sc = np.log1p(area) + 2.5 * center_bonus
                    if sc > best_score:
                        best_score = sc
                        best_pt = (cu, cv_y)

                if best_pt is not None:
                    samples.append((fidx / fps, best_pt[0], best_pt[1]))
                fidx += 1
        finally:
            cap.release()

        # Segment crossings along longitudinal coordinate v (top tube -> bottom exit or vice versa)
        runs = self._segment_overhead_runs(samples)

        if audit_dir:
            os.makedirs(audit_dir, exist_ok=True)
            # 1. Calibration quad overlay on original bg
            vis_cal = bg_bgr.copy()
            pts_q = src_quad.reshape(-1, 1, 2).astype(np.int32)
            cv2.polylines(vis_cal, [pts_q], True, (0, 255, 0), 4)
            for _idx_q, (qx, qy) in enumerate(src_quad):
                cv2.circle(vis_cal, (int(qx), int(qy)), 10, (0, 0, 255), -1)
            cv2.putText(vis_cal, f"ID #{subject_id} Overhead Quad", (30, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
            scale_vis = min(1.0, 1000.0 / max(vis_cal.shape[:2]))
            save_image_unicode(
                os.path.join(audit_dir, f"{safe_id}_felulrol_calib.jpg"),
                cv2.resize(vis_cal, (int(vis_cal.shape[1] * scale_vis), int(vis_cal.shape[0] * scale_vis))),
            )

            # 2. Bird's-eye rectified drift visualization
            vis_rect = bg_rect.copy()
            cv2.line(vis_rect, (self.rect_w // 2, 0), (self.rect_w // 2, self.rect_h - 1), (0, 220, 255), 1, cv2.LINE_AA)
            cv2.line(vis_rect, (wall_margin, 0), (wall_margin, self.rect_h - 1), (180, 180, 180), 1)
            cv2.line(vis_rect, (self.rect_w - wall_margin, 0), (self.rect_w - wall_margin, self.rect_h - 1), (180, 180, 180), 1)
            palette = [(0, 255, 0), (0, 165, 255), (255, 0, 255), (255, 255, 0)]
            for r_i, run in enumerate(runs):
                col = palette[r_i % len(palette)]
                pts_r = run["rect_pts"]
                for j in range(1, len(pts_r)):
                    cv2.line(
                        vis_rect,
                        (int(round(pts_r[j - 1][0])), int(round(pts_r[j - 1][1]))),
                        (int(round(pts_r[j][0])), int(round(pts_r[j][1]))),
                        col,
                        2,
                        cv2.LINE_AA,
                    )
            # Expand horizontally into a readable panel with legend
            panel = np.full((self.rect_h, 540, 3), 24, dtype=np.uint8)
            panel[:, : self.rect_w] = vis_rect
            cv2.putText(panel, f"ID #{subject_id} Overhead Drift", (220, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            for r_i, run in enumerate(runs):
                col = palette[r_i % len(palette)]
                y_txt = 95 + r_i * 75
                cv2.putText(
                    panel,
                    f"Run #{run['run_num']}: {run['transit_time_s']:.2f}s | {run['avg_speed_cm_s']:.1f} cm/s",
                    (220, y_txt),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    col,
                    1,
                )
                cv2.putText(
                    panel,
                    f"Drift SD={run['lateral_drift_sd_cm']:.2f}cm Max={run['lateral_drift_max_cm']:.2f}cm Bias={run['lateral_bias_cm']:+.2f}cm",
                    (220, y_txt + 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (220, 220, 220),
                    1,
                )
            save_image_unicode(os.path.join(audit_dir, f"{safe_id}_felulrol_drift.jpg"), panel)

        return {
            "subject_id": str(subject_id),
            "video_name": os.path.basename(video_path),
            "quad": src_quad.tolist(),
            "runs": runs,
        }

    def _segment_overhead_runs(self, samples: list[tuple[float, float, float]]) -> list[dict]:
        if len(samples) < 10:
            return []

        def _speed_cm_s(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
            dt_ab = max(1e-3, b[0] - a[0])
            dist_cm = float(np.hypot((b[1] - a[1]) / self.px_per_cm_x, (b[2] - a[2]) / self.px_per_cm_y))
            return dist_cm / dt_ab

        # Suppress single-frame contour teleport spikes (shadow/hand reflections)
        cleaned: list[tuple[float, float, float]] = []
        for idx_s, smp in enumerate(samples):
            if not cleaned:
                cleaned.append(smp)
                continue
            spd_prev = _speed_cm_s(cleaned[-1], smp)
            if spd_prev > 65.0:
                nxt_ok = any(
                    _speed_cm_s(cleaned[-1], nxt) <= 45.0
                    for nxt in samples[idx_s + 1 : idx_s + 3]
                )
                if nxt_ok:
                    continue
            cleaned.append(smp)
        if len(cleaned) < 10:
            return []

        # Group contiguous presence (gap < 2.0s and no huge teleport discontinuity > 85 cm/s)
        segs = []
        cur = [cleaned[0]]
        for s in cleaned[1:]:
            if (s[0] - cur[-1][0]) > 2.0 or _speed_cm_s(cur[-1], s) > 85.0:
                segs.append(cur)
                cur = [s]
            else:
                cur.append(s)
        segs.append(cur)

        # Score candidate runs and filter out non-crossing / reflection / return artifacts
        runs = []
        v_lo_thresh = 0.25 * self.rect_h
        v_hi_thresh = 0.78 * self.rect_h
        min_v_span = 0.45 * self.rect_h

        for seg in segs:
            vs = [p[2] for p in seg]
            if (max(vs) - min(vs)) < min_v_span or len(seg) < 8:
                continue

            # Trim waiting plateaus at start/end of corridor
            v_start_val = seg[0][2]
            v_end_val = seg[-1][2]
            forward = v_end_val >= v_start_val
            lo_v, hi_v = min(vs), max(vs)
            margin = 0.04 * (hi_v - lo_v)

            i0 = 0
            for i in range(len(seg) - 1):
                prog = (seg[i][2] - lo_v) if forward else (hi_v - seg[i][2])
                if prog >= margin:
                    i0 = max(0, i - 1)
                    break
            i1 = len(seg) - 1
            for i in range(len(seg) - 1, i0, -1):
                rem = (hi_v - seg[i][2]) if forward else (seg[i][2] - lo_v)
                if rem >= margin:
                    i1 = min(len(seg) - 1, i + 1)
                    break

            sub = seg[i0 : i1 + 1]
            if len(sub) < 6:
                continue
            sub_vs = [p[2] for p in sub]
            if (max(sub_vs) - min(sub_vs)) < min_v_span:
                continue
            # Ensure crossing traverses into opposite ends (from <0.35*H to >0.65*H)
            if min(sub_vs) > v_lo_thresh + 0.12 * self.rect_h or max(sub_vs) < v_hi_thresh - 0.14 * self.rect_h:
                continue

            t0, t1 = float(sub[0][0]), float(sub[-1][0])
            dur = max(0.01, t1 - t0)

            us_px = np.array([p[1] for p in sub], dtype=np.float64)
            vs_px = np.array([p[2] for p in sub], dtype=np.float64)
            ts = np.array([p[0] for p in sub], dtype=np.float64)

            # Smooth slightly (3-point) against segmentation jitter
            if len(us_px) >= 5:
                k = np.array([0.25, 0.50, 0.25])
                sm_u = np.convolve(np.pad(us_px, (1, 1), mode="edge"), k, mode="valid")
                sm_v = np.convolve(np.pad(vs_px, (1, 1), mode="edge"), k, mode="valid")
            else:
                sm_u, sm_v = us_px, vs_px

            x_cm = (sm_u - 0.5 * self.rect_w) / self.px_per_cm_x
            y_cm = sm_v / self.px_per_cm_y

            dx_cm = np.diff(x_cm)
            dy_cm = np.diff(y_cm)
            dt_s = np.maximum(1e-3, np.diff(ts))
            step_dist_cm = np.hypot(dx_cm, dy_cm)
            path_len_cm = float(np.sum(step_dist_cm))
            avg_speed_cm_s = path_len_cm / dur
            max_speed_cm_s = float(np.max(step_dist_cm / dt_s)) if step_dist_cm.size > 0 else 0.0

            # Lateral drift relative to corridor centerline (x_cm = 0) AND relative to linear trend
            lat_mean_abs = float(np.mean(np.abs(x_cm)))
            lat_sd = float(np.std(x_cm))
            lat_max = float(np.max(np.abs(x_cm)))
            lat_bias = float(np.mean(x_cm))
            lat_total_travel = float(np.sum(np.abs(dx_cm)))
            net_disp_cm = float(np.hypot(x_cm[-1] - x_cm[0], y_cm[-1] - y_cm[0]))
            straightness = float(np.clip(net_disp_cm / max(1e-3, path_len_cm), 0.0, 1.0))

            if dur < 1.8 or avg_speed_cm_s > 28.0 or path_len_cm > 150.0 or straightness < 0.35:
                continue

            runs.append({
                "run_num": 0,
                "direction": "FORWARD" if forward else "REVERSE",
                "start_time_s": t0,
                "end_time_s": t1,
                "transit_time_s": dur,
                "path_len_cm": path_len_cm,
                "avg_speed_cm_s": avg_speed_cm_s,
                "max_speed_cm_s": max_speed_cm_s,
                "lateral_drift_mean_abs_cm": lat_mean_abs,
                "lateral_drift_sd_cm": lat_sd,
                "lateral_drift_max_cm": lat_max,
                "lateral_bias_cm": lat_bias,
                "lateral_total_travel_cm": lat_total_travel,
                "straightness_index": straightness,
                "rect_pts": list(zip(sm_u.tolist(), sm_v.tolist(), strict=False)),
            })

        fwd_runs = [r for r in runs if r["direction"] == "FORWARD"]
        if fwd_runs:
            runs = fwd_runs
        for i_rn, r_obj in enumerate(runs, start=1):
            r_obj["run_num"] = i_rn
        return runs
