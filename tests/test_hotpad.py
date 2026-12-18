import csv
import os
import tempfile
import unittest

import cv2
import numpy as np

try:
    import tkinter as tk

    import MouseTrackerGUI as gui
except ImportError:  # no tkinter (e.g. a minimal Linux Python): the GUI tests skip, the engine tests still run
    gui = None

    class tk:  # noqa: N801 - minimal stand-in so the skip path (``except tk.TclError``) keeps working
        class TclError(Exception):
            pass

        @staticmethod
        def Tk():
            raise tk.TclError("tkinter is not installed")
import hotpad_engine as hpe


def _make_synthetic_bg(w=360, h=640):
    bg = np.full((h, w, 3), (145, 195, 225), dtype=np.uint8)  # tan cardboard walls
    # Rectangular black hotpad plate
    cv2.rectangle(bg, (55, 20), (w - 55, h - 30), (38, 38, 40), -1)
    # Center specular glare spot (low saturation, bright)
    cv2.circle(bg, (w // 2, h // 2), 45, (195, 195, 198), -1)
    # Top cardboard tube occluder
    cv2.circle(bg, (w // 2, 18), 38, (150, 198, 225), -1)
    return bg


def _draw_synthetic_mouse(frame, cx, cy, length=70, width=32, angle_deg=90.0):
    rad = np.radians(angle_deg)
    ax1 = int(round(length * 0.5))
    ax2 = int(round(width * 0.5))
    cv2.ellipse(frame, (int(cx), int(cy)), (ax1, ax2), angle_deg, 0, 360, (120, 120, 125), -1)
    # Tail
    tx = int(round(cx - np.cos(rad) * (ax1 + 35)))
    ty = int(round(cy - np.sin(rad) * (ax1 + 35)))
    cv2.line(frame, (int(cx), int(cy)), (tx, ty), (180, 165, 185), 3)


def _make_kp_row(nose, neck, mid, tail_base, le, re, lh, rh, mb2):
    row = np.full((len(hpe.HOTPAD_BODYPARTS), 3), -1.0, dtype=np.float32)
    mapping = {
        "nose": nose,
        "head_midpoint": (0.5 * (nose[0] + neck[0]), 0.5 * (nose[1] + neck[1])),
        "neck": neck,
        "mid_back": mid,
        "mouse_center": mid,
        "mid_backend": mb2,
        "mid_backend2": mb2,
        "mid_backend3": tail_base,
        "tail_base": tail_base,
        "left_ear": le,
        "right_ear": re,
        "left_hip": lh,
        "right_hip": rh,
    }
    for name, (x, y) in mapping.items():
        row[hpe.BP_IDX[name]] = [float(x), float(y), 0.95]
    return row


class TestHotpadEngine(unittest.TestCase):
    def test_detect_hotpad_plate_roi_excludes_walls_and_fills_glare(self):
        bg = _make_synthetic_bg()
        info = hpe.detect_hotpad_plate_roi(bg)
        px, py, pw, ph = info["bbox"]
        self.assertGreater(pw, 180)
        self.assertGreater(ph, 450)
        self.assertGreater(px, 35)
        # Center glare must remain walkable inside plate_mask
        self.assertEqual(int(info["plate_mask"][320, 180]), 255)
        # Tan wall outside plate must be masked out
        self.assertEqual(int(info["plate_mask"][320, 15]), 0)

    def test_presence_scan_delays_t0_for_dropin_and_detects_glove_and_cutoff(self):
        bg = _make_synthetic_bg()
        pi = hpe.detect_hotpad_plate_roi(bg)
        fps = 20.0

        with tempfile.TemporaryDirectory() as tmp:
            # Case A: empty 0..1s, drop-in at top 1..2s, settled 2..8s, blue glove at 8.0s
            vid_a = os.path.join(tmp, "early_remove.mp4")
            wr = cv2.VideoWriter(vid_a, cv2.VideoWriter_fourcc(*"mp4v"), fps, (360, 640))
            for i in range(int(10 * fps)):
                t = i / fps
                fr = bg.copy()
                if 1.0 <= t < 2.0:
                    # Drop-in near top edge (touching top strip)
                    cv2.rectangle(fr, (110, 0), (250, 85), (190, 210, 220), -1)
                    _draw_synthetic_mouse(fr, 180, 95)
                elif 2.0 <= t < 8.0:
                    _draw_synthetic_mouse(fr, 180, 280)
                elif t >= 8.0:
                    _draw_synthetic_mouse(fr, 180, 280)
                    # Blue nitrile glove
                    cv2.circle(fr, (190, 270), 75, (210, 130, 40), -1)
                wr.write(fr)
            wr.release()

            cap = cv2.VideoCapture(vid_a)
            pres_a = hpe.scan_video_presence(cap, bg, pi, cutoff_sec=30.0)
            cap.release()
            self.assertGreaterEqual(pres_a["t0_sec"], 1.9)
            self.assertLessEqual(pres_a["t0_sec"], 2.4)
            self.assertFalse(pres_a["cutoff_reached"])
            self.assertGreaterEqual(pres_a["t_end_sec"], 7.8)
            self.assertLessEqual(pres_a["t_end_sec"], 8.3)

            # Case B: Cutoff reached cleanly at 5.0s (with cutoff_sec=5.0)
            vid_b = os.path.join(tmp, "cutoff_test.mp4")
            wr = cv2.VideoWriter(vid_b, cv2.VideoWriter_fourcc(*"mp4v"), fps, (360, 640))
            for i in range(int(8 * fps)):
                t = i / fps
                fr = bg.copy()
                if t >= 1.0:
                    _draw_synthetic_mouse(fr, 180, 300)
                wr.write(fr)
            wr.release()

            cap = cv2.VideoCapture(vid_b)
            pres_b = hpe.scan_video_presence(cap, bg, pi, cutoff_sec=5.0)
            cap.release()
            self.assertTrue(pres_b["cutoff_reached"])
            self.assertAlmostEqual(pres_b["t_end_sec"] - pres_b["t0_sec"], 5.0, delta=0.25)

    def test_event_detection_distinguishes_flat_rearing_licking_and_jump(self):
        bg = _make_synthetic_bg()
        pi = hpe.detect_hotpad_plate_roi(bg)
        fps = 20.0
        n_frames = int(12.0 * fps)
        records = []
        kps = []

        for i in range(n_frames):
            t = i / fps
            # Default: flat 4-paw posture in plate center (180, 320), body_len = 120 px
            cx, cy = 180.0, 320.0
            bl = 120.0
            torso_maj = 110.0
            torso_asp = 2.0
            ed = 30.0
            nose = (cx, cy - 60.0)
            neck = (cx, cy - 35.0)
            mid = (cx, cy)
            mb2 = (cx, cy + 35.0)
            tail = (cx, cy + 60.0)
            le = (cx - ed * 0.5, cy - 42.0)
            re = (cx + ed * 0.5, cy - 42.0)
            lh = (cx - 18.0, cy + 32.0)
            rh = (cx + 18.0, cy + 32.0)

            if 2.0 <= t < 3.5:
                # REARING against left wall (x=62) -> foreshortened + near wall + facing outward + wider ears
                cx, cy = 95.0, 320.0
                bl = 68.0
                torso_maj = 66.0
                torso_asp = 1.25
                ed = 38.0
                nose = (64.0, cy)
                neck = (78.0, cy)
                mid = (cx, cy)
                mb2 = (cx + 20.0, cy)
                tail = (cx + 34.0, cy)
                le = (74.0, cy - ed * 0.5)
                re = (74.0, cy + ed * 0.5)
                lh = (cx + 16.0, cy - 16.0)
                rh = (cx + 16.0, cy + 16.0)
            elif 5.0 <= t < 7.0:
                # PAW LICKING in plate center: strongly curled nose back toward left hip
                torso_maj = 72.0
                torso_asp = 1.22
                mid = (cx, cy)
                mb2 = (cx, cy + 28.0)
                tail = (cx, cy + 44.0)
                lh = (cx - 18.0, cy + 20.0)
                rh = (cx + 18.0, cy + 20.0)
                nose = (cx - 14.0, cy + 12.0)
                neck = (cx - 6.0, cy - 12.0)
                le = (cx - 22.0, cy - 4.0)
                re = (cx + 2.0, cy - 4.0)
            elif 9.0 <= t <= 9.25:
                # Sudden rapid jump displacement across plate
                frac = (t - 9.0) / 0.25
                cy = 320.0 + 180.0 * frac
                nose = (cx, cy - 60.0)
                neck = (cx, cy - 35.0)
                mid = (cx, cy)
                mb2 = (cx, cy + 35.0)
                tail = (cx, cy + 60.0)
                le = (cx - ed * 0.5, cy - 42.0)
                re = (cx + ed * 0.5, cy - 42.0)
                lh = (cx - 18.0, cy + 32.0)
                rh = (cx + 18.0, cy + 32.0)
            elif t > 9.25:
                cy = 500.0
                nose = (cx, cy - 60.0)
                neck = (cx, cy - 35.0)
                mid = (cx, cy)
                mb2 = (cx, cy + 35.0)
                tail = (cx, cy + 60.0)
                le = (cx - ed * 0.5, cy - 42.0)
                re = (cx + ed * 0.5, cy - 42.0)
                lh = (cx - 18.0, cy + 32.0)
                rh = (cx + 18.0, cy + 32.0)

            records.append({
                "frame_idx": i,
                "sec": t,
                "hand_present": False,
                "mouse_present": True,
                "bbox": (int(cx - 25), int(cy - bl / 2), 50, int(bl)),
                "area": 3600.0,
                "centroid": (cx, cy),
                "touching_top": False,
                "aspect": torso_asp,
                "torso_major": torso_maj,
                "torso_aspect": torso_asp,
                "pink_paw_score": 0.02,
            })
            kps.append(_make_kp_row(nose, neck, mid, tail, le, re, lh, rh, mb2))

        feats = hpe.extract_hotpad_features(records, np.stack(kps, axis=0), pi, fps=fps, stride=1)
        events = hpe.detect_hotpad_events(feats, records, t0_sec=0.0, t_end_sec=11.95)
        codes = [e["type_code"] for e in events]
        self.assertIn(hpe.EVENT_REARING, codes)
        self.assertIn(hpe.EVENT_PAW_LICKING, codes)
        self.assertIn(hpe.EVENT_JUMP_FLINCH, codes)
        # Flat baseline 0..1.8s must not produce false anomalies
        self.assertTrue(all(e["start_rel_s"] >= 1.7 for e in events))

    def test_recompute_t0_and_export_csv_sanitization_and_comma(self):
        with tempfile.TemporaryDirectory() as tmp:
            dummy = np.zeros((240, 180, 3), dtype=np.uint8)
            buf = hpe.encode_frame_jpg(dummy)
            res = {
                "mode": "hotpad",
                "video_path": os.path.join(tmp, "dummy.mp4"),
                "video_name": "=CMD()test.mp4",
                "animal_id": "+EVIL_1",
                "safe_id": "EVIL_1",
                "output_dir": tmp,
                "fps": 30.0,
                "stride": 1,
                "duration_s": 40.0,
                "cutoff_sec": 30.0,
                "t0_sec": 5.0,
                "t_end_sec": 35.0,
                "removal_sec": None,
                "cutoff_reached": True,
                "pose_engine": "DLC SuperAnimal TopView (hrnet_w32)",
                "plate_bbox": (10, 10, 160, 220),
                "t0_frame_buf": buf,
                "t0_keypoints": None,
                "events": [
                    {
                        "event_id": 1,
                        "type_code": hpe.EVENT_REARING,
                        "type_label_hu": "Ágaskodás",
                        "type_label_en": "Rearing",
                        "start_video_s": 12.5,
                        "end_video_s": 14.0,
                        "peak_video_s": 13.2,
                        "start_rel_s": 7.5,
                        "end_rel_s": 9.0,
                        "peak_rel_s": 8.2,
                        "duration_s": 1.5,
                        "confidence": 0.88,
                        "valid": True,
                        "frame_buf": buf,
                        "keypoints": None,
                    }
                ],
                "timeline": {"secs": [5.0, 10.0, 35.0], "body_len_ratio": [1.0, 0.7, 1.0], "nose_hip_ratio": [0.6, 0.5, 0.6]},
            }
            hpe.recompute_hotpad_timings(res, new_t0_sec=6.0)
            self.assertAlmostEqual(res["events"][0]["start_rel_s"], 6.5, places=3)
            self.assertAlmostEqual(res["summary"]["first_anomaly_rel_s"], 6.5, places=3)

            sum_csv, ev_csv = hpe.export_hotpad_results([res], tmp, use_comma=True, save_audit_video=False)
            self.assertTrue(os.path.exists(sum_csv))
            self.assertTrue(os.path.exists(ev_csv))
            self.assertTrue(os.path.exists(os.path.join(tmp, "Egyed_EVIL_1_hotpad", "egyed_EVIL_1_esemenyek_attekinto.jpg")))

            with open(sum_csv, encoding="utf-8-sig") as f:
                rows = list(csv.reader(f, delimiter=";"))
            self.assertEqual(len(rows), 2)
            # CSV formula injection neutralized & comma decimals used
            self.assertEqual(rows[1][0], "'+EVIL_1")
            self.assertEqual(rows[1][1], "'=CMD()test.mp4")
            self.assertEqual(rows[1][3], "6,00")
            self.assertEqual(rows[1][7], "6,50")

    def test_mousetracker_hotpad_profile_and_mutual_exclusion(self):
        try:
            root = tk.Tk()
            root.withdraw()
        except tk.TclError:
            self.skipTest("Tk display unavailable in headless environment")
        try:
            app = gui.PerVideoIDTrackerGUI(root)
            app.var_moving_camera.set(True)
            self.assertTrue(app.var_moving_camera.get())
            self.assertFalse(app.var_hotpad_mode.get())

            app.var_hotpad_mode.set(True)
            self.assertTrue(app.var_hotpad_mode.get())
            self.assertFalse(app.var_moving_camera.get())

            app.var_hotpad_cutoff.set("45.0")
            app.var_hotpad_use_dlc.set(False)
            prof = app._build_profile_dict()
            self.assertTrue(prof["hotpad_mode"])
            self.assertAlmostEqual(prof["hotpad_cutoff_sec"], 45.0)
            self.assertFalse(prof["hotpad_use_dlc"])

            app.var_hotpad_mode.set(False)
            app.var_hotpad_cutoff.set("30.0")
            app._apply_profile_dict(prof)
            self.assertTrue(app.var_hotpad_mode.get())
            self.assertEqual(app.var_hotpad_cutoff.get(), "45.0")
        finally:
            root.destroy()

    def test_compute_clean_hotpad_bg_ignores_frame0_exposure_flash(self):
        bg = _make_synthetic_bg()
        fps = 20.0
        with tempfile.TemporaryDirectory() as tmp:
            vid = os.path.join(tmp, "flash_start.mp4")
            wr = cv2.VideoWriter(vid, cv2.VideoWriter_fourcc(*"mp4v"), fps, (360, 640))
            for i in range(100):
                if i < 5:
                    fr = np.full_like(bg, 248)  # frame-0 overexposure flash
                elif i < 40:
                    fr = bg.copy()
                else:
                    fr = bg.copy()
                    _draw_synthetic_mouse(fr, 180, 320)
                wr.write(fr)
            wr.release()

            cap = cv2.VideoCapture(vid)
            recovered = hpe.compute_clean_hotpad_bg(cap)
            cap.release()
            self.assertIsNotNone(recovered)
            # Recovered dark plate region must reflect bg, not the 248 white flash
            plate_patch_diff = np.abs(recovered[100:200, 100:260].astype(np.float32) - bg[100:200, 100:260].astype(np.float32))
            self.assertLess(float(np.mean(plate_patch_diff)), 12.0)

    def test_presence_scan_180deg_bottom_tube_climb_and_camera_pickup(self):
        bg = _make_synthetic_bg()
        pi = hpe.detect_hotpad_plate_roi(bg)
        fps = 20.0
        with tempfile.TemporaryDirectory() as tmp:
            vid = os.path.join(tmp, "rotated_180.mp4")
            wr = cv2.VideoWriter(vid, cv2.VideoWriter_fourcc(*"mp4v"), fps, (360, 640))
            for i in range(int(10.0 * fps)):
                t = i / fps
                fr = bg.copy()
                if 1.0 <= t < 2.2:
                    # 180-deg drop-in touching bottom strip
                    cv2.rectangle(fr, (110, 555), (250, 640), (190, 210, 220), -1)
                    _draw_synthetic_mouse(fr, 180, 540)
                elif 2.2 <= t < 5.0:
                    _draw_synthetic_mouse(fr, 180, 320)
                elif 5.0 <= t < 8.0:
                    # Mouse climbs onto bottom border/tube mid-trial -> border_entry must NOT end t_end
                    _draw_synthetic_mouse(fr, 180, 616, length=80, width=40, angle_deg=0.0)
                elif t >= 8.0:
                    # Global camera pickup shifts entire scene luminance/edges
                    fr[:] = (210, 215, 220)
                wr.write(fr)
            wr.release()

            cap = cv2.VideoCapture(vid)
            pres = hpe.scan_video_presence(cap, bg, pi, cutoff_sec=30.0)
            cap.release()
            self.assertGreaterEqual(pres["t0_sec"], 2.0)
            self.assertLessEqual(pres["t0_sec"], 2.6)
            self.assertGreaterEqual(pres["t_end_sec"], 7.7)
            self.assertLessEqual(pres["t_end_sec"], 8.3)
            self.assertFalse(pres["cutoff_reached"])

    def test_head_scale_enlargement_vs_hidden_head_and_glitched_nose(self):
        bg = _make_synthetic_bg()
        pi = hpe.detect_hotpad_plate_roi(bg)
        fps = 20.0
        n_frames = int(12.0 * fps)
        records = []
        kps = []

        for i in range(n_frames):
            t = i / fps
            cx, cy = 180.0, 320.0
            torso_maj = 110.0
            torso_asp = 2.0
            ed = 30.0
            nose = (cx, cy - 60.0)
            neck = (cx, cy - 35.0)
            mid = (cx, cy)
            mb2 = (cx, cy + 35.0)
            tail = (cx, cy + 60.0)
            le = (cx - ed * 0.5, cy - 42.0)
            re = (cx + ed * 0.5, cy - 42.0)
            lh = (cx - 18.0, cy + 32.0)
            rh = (cx + 18.0, cy + 32.0)
            contour_pts = np.array(
                [[cx - 20, cy - 64], [cx + 20, cy - 64], [cx + 22, cy + 56], [cx - 22, cy + 56]],
                dtype=np.int16,
            )
            over_wall = 0.0

            if 2.0 <= t < 3.6:
                # Wall rearing onto left cardboard wall (x=25..55 outside plate_mask) + enlarged ears
                cx, cy = 72.0, 320.0
                torso_maj = 76.0
                torso_asp = 1.35
                ed = 40.0
                nose = (34.0, cy)
                neck = (56.0, cy)
                mid = (cx, cy)
                mb2 = (cx + 22.0, cy)
                tail = (cx + 38.0, cy)
                le = (50.0, cy - ed * 0.5)
                re = (50.0, cy + ed * 0.5)
                lh = (cx + 16.0, cy - 16.0)
                rh = (cx + 16.0, cy + 16.0)
                contour_pts = np.array(
                    [[28, cy - 22], [110, cy - 22], [110, cy + 22], [28, cy + 22]],
                    dtype=np.int16,
                )
                over_wall = 0.28
            elif 4.5 <= t < 5.5:
                # Flat 4-paw frame where nose keypoint glitches posteriorly behind neck onto back:
                # head_midpoint/ears stay anterior so no false paw licking must fire.
                nose_glitched = (cx, cy + 10.0)
                row = _make_kp_row(nose_glitched, neck, mid, tail, le, re, lh, rh, mb2)
                row[hpe.BP_IDX["head_midpoint"]] = [cx, cy - 48.0, 0.92]
                kps.append(row)
                records.append({
                    "frame_idx": i,
                    "sec": t,
                    "hand_present": False,
                    "mouse_present": True,
                    "bbox": (int(cx - 22), int(cy - 64), 44, 120),
                    "area": 3600.0,
                    "centroid": (cx, cy),
                    "touching_top": False,
                    "aspect": torso_asp,
                    "torso_major": torso_maj,
                    "torso_aspect": torso_asp,
                    "over_wall_frac": over_wall,
                    "contour_pts": contour_pts,
                    "pink_paw_score": 0.02,
                })
                continue
            elif 7.0 <= t < 9.0:
                # Paw licking: compact rounded body, shrunk anterior silhouette & tucked nose
                torso_maj = 72.0
                torso_asp = 1.20
                mid = (cx, cy)
                mb2 = (cx, cy + 26.0)
                tail = (cx, cy + 40.0)
                lh = (cx - 18.0, cy + 18.0)
                rh = (cx + 18.0, cy + 18.0)
                nose = (cx - 10.0, cy - 16.0)
                neck = (cx, cy - 20.0)
                le = (cx - 11.0, cy - 18.0)
                re = (cx + 11.0, cy - 18.0)
                contour_pts = np.array(
                    [[cx - 24, cy - 22], [cx + 24, cy - 22], [cx + 26, cy + 40], [cx - 26, cy + 40]],
                    dtype=np.int16,
                )

            row = _make_kp_row(nose, neck, mid, tail, le, re, lh, rh, mb2)
            if 7.0 <= t < 9.0:
                row[hpe.BP_IDX["head_midpoint"]] = [cx - 5.0, cy - 18.0, 0.85]
            kps.append(row)
            records.append({
                "frame_idx": i,
                "sec": t,
                "hand_present": False,
                "mouse_present": True,
                "bbox": (int(cx - 22), int(cy - 64), 44, 120),
                "area": 3600.0,
                "centroid": (cx, cy),
                "touching_top": False,
                "aspect": torso_asp,
                "torso_major": torso_maj,
                "torso_aspect": torso_asp,
                "over_wall_frac": over_wall,
                "contour_pts": contour_pts,
                "pink_paw_score": 0.02,
            })

        feats = hpe.extract_hotpad_features(records, np.stack(kps, axis=0), pi, fps=fps, stride=1)
        events = hpe.detect_hotpad_events(feats, records, t0_sec=0.0, t_end_sec=11.95)
        rear_evs = [e for e in events if e["type_code"] == hpe.EVENT_REARING]
        lick_evs = [e for e in events if e["type_code"] == hpe.EVENT_PAW_LICKING]
        self.assertTrue(any(1.8 <= e["start_rel_s"] <= 3.5 for e in rear_evs))
        self.assertTrue(any(6.8 <= e["start_rel_s"] <= 8.5 for e in lick_evs))
        # Glitched posterior nose during flat 4-paw walking (4.5..5.5s) must NOT trigger PAW_LICKING
        self.assertFalse(any(4.0 <= e["peak_rel_s"] <= 6.2 for e in lick_evs))

    def test_vertical_rearing_vs_flat_wall_sniff_and_dlc_dropout(self):
        bg = _make_synthetic_bg()
        pi = hpe.detect_hotpad_plate_roi(bg)
        fps = 20.0
        n_frames = int(12.0 * fps)
        records = []
        kps = []

        for i in range(n_frames):
            t = i / fps
            cx, cy = 180.0, 320.0
            area = 4000.0
            torso_maj = 110.0
            torso_asp = 2.4
            ed = 30.0
            over_wall = 0.0
            bright_head_frac = 0.10
            nose = (cx, cy - 60.0)
            neck = (cx, cy - 35.0)
            mid = (cx, cy)
            mb2 = (cx, cy + 35.0)
            tail = (cx, cy + 60.0)
            le = (cx - ed * 0.5, cy - 42.0)
            re = (cx + ed * 0.5, cy - 42.0)
            lh = (cx - 18.0, cy + 32.0)
            rh = (cx + 18.0, cy + 32.0)
            contour_pts = np.array(
                [[cx - 20, cy - 64], [cx + 20, cy - 64], [cx + 22, cy + 56], [cx - 22, cy + 56]],
                dtype=np.int16,
            )

            if 2.0 <= t < 3.5:
                # (a) Upright vertical free-standing rearing in center: compact body + 3x bright upward ears
                area = 2300.0
                torso_maj = 50.0
                torso_asp = 1.20
                bright_head_frac = 0.34
                nose = (cx, cy - 16.0)
                neck = (cx, cy - 18.0)
                le = (cx - 10.0, cy - 16.0)
                re = (cx + 10.0, cy - 16.0)
                contour_pts = np.array(
                    [[cx - 22, cy - 22], [cx + 22, cy - 22], [cx + 22, cy + 38], [cx - 22, cy + 38]],
                    dtype=np.int16,
                )
            elif 5.0 <= t < 6.5:
                # (b) Flat elongated wall sniff (over_wall_frac=0.12 but torso_aspect=2.5, bl_r=1.0) -> NO rearing
                cx, cy = 75.0, 320.0
                torso_maj = 110.0
                torso_asp = 2.5
                over_wall = 0.12
                nose = (40.0, cy)
                neck = (65.0, cy)
                mid = (100.0, cy)
                mb2 = (135.0, cy)
                tail = (160.0, cy)
                le = (58.0, cy - 15.0)
                re = (58.0, cy + 15.0)
                lh = (132.0, cy - 18.0)
                rh = (132.0, cy + 18.0)
                contour_pts = np.array(
                    [[38, cy - 20], [160, cy - 20], [160, cy + 20], [38, cy + 20]],
                    dtype=np.int16,
                )
            elif 8.0 <= t < 9.5:
                # (c) DLC head dropout with visible bright ears (bright_head_frac >= baseline) -> NO false paw licking
                area = 3600.0
                torso_maj = 78.0
                torso_asp = 1.32
                bright_head_frac = 0.11
                row = np.full((len(hpe.HOTPAD_BODYPARTS), 3), -1.0, dtype=np.float32)
                row[hpe.BP_IDX["mid_back"]] = [cx, cy, 0.9]
                row[hpe.BP_IDX["tail_base"]] = [cx, cy + 38.0, 0.9]
                kps.append(row)
                records.append({
                    "frame_idx": i,
                    "sec": t,
                    "hand_present": False,
                    "mouse_present": True,
                    "bbox": (int(cx - 22), int(cy - 40), 44, 80),
                    "area": area,
                    "centroid": (cx, cy),
                    "touching_top": False,
                    "aspect": torso_asp,
                    "torso_major": torso_maj,
                    "torso_aspect": torso_asp,
                    "over_wall_frac": over_wall,
                    "bright_head_frac": bright_head_frac,
                    "contour_pts": contour_pts,
                    "pink_paw_score": 0.02,
                })
                continue

            row = _make_kp_row(nose, neck, mid, tail, le, re, lh, rh, mb2)
            kps.append(row)
            records.append({
                "frame_idx": i,
                "sec": t,
                "hand_present": False,
                "mouse_present": True,
                "bbox": (int(cx - 22), int(cy - 64), 44, 120),
                "area": area,
                "centroid": (cx, cy),
                "touching_top": False,
                "aspect": torso_asp,
                "torso_major": torso_maj,
                "torso_aspect": torso_asp,
                "over_wall_frac": over_wall,
                "bright_head_frac": bright_head_frac,
                "contour_pts": contour_pts,
                "pink_paw_score": 0.02,
            })

        feats = hpe.extract_hotpad_features(records, np.stack(kps, axis=0), pi, fps=fps, stride=1)
        events = hpe.detect_hotpad_events(feats, records, t0_sec=0.0, t_end_sec=11.95)
        rear_evs = [e for e in events if e["type_code"] == hpe.EVENT_REARING]
        lick_evs = [e for e in events if e["type_code"] == hpe.EVENT_PAW_LICKING]
        self.assertTrue(any(1.8 <= e["start_rel_s"] <= 3.5 for e in rear_evs))
        self.assertFalse(any(4.5 <= e["peak_rel_s"] <= 6.8 for e in rear_evs))
        self.assertEqual(len(lick_evs), 0)

    def test_hysteresis_segmentation_tail_head_anchors_and_light_bg_composite(self):
        bg = _make_synthetic_bg()
        pi = hpe.detect_hotpad_plate_roi(bg)
        fr = bg.copy()
        # Draw strong dark torso inside black plate (38, 38, 40) -> strong delta > 40
        cv2.ellipse(fr, (180, 320), (16, 38), 0.0, 0, 360, (125, 125, 130), -1)
        # Attached tail downward
        cv2.line(fr, (180, 355), (180, 415), (185, 170, 190), 5)
        # Connected faint dark-brown snout tip extending upward (delta ~16..18: weak threshold only)
        cv2.ellipse(fr, (180, 272), (10, 14), 0.0, 0, 360, (55, 55, 56), -1)
        # Isolated weak noise speck elsewhere on plate that must NOT join mouse
        cv2.rectangle(fr, (90, 120), (102, 132), (55, 55, 56), -1)

        det = hpe._detect_hand_and_mouse(fr, bg, pi)
        self.assertTrue(det["mouse_present"])
        self.assertIsNotNone(det["contour_pts"])
        self.assertIsNotNone(det["tail_base_ocv"])
        self.assertIsNotNone(det["head_tip_ocv"])
        # Hysteresis should include the dim connected snout (top_y < 275) while ignoring (90, 120)
        self.assertLess(det["top_y"], 275)
        self.assertGreater(det["bbox"][0], 130)
        # Tail attachment near y~355, opposite head tip near upper end y<305
        self.assertGreater(det["tail_base_ocv"][1], det["head_tip_ocv"][1] + 40.0)

        rgb = hpe._composite_mouse_on_light_bg(fr, det["contour_pts"], bg_val=215)
        self.assertEqual(rgb.shape, fr.shape)
        # Corner background outside mouse contour must become uniform light gray (~215)
        self.assertGreater(int(rgb[20, 20, 0]), 205)
        # Torso interior retains mouse appearance (much darker than 215)
        self.assertLess(int(rgb[320, 180, 0]), 185)

    def test_refine_skeleton_anatomical_flow_repairs_spikes_and_lk_gap(self):
        n = 10
        h, w = 240, 320
        frames = []
        records = []
        kps = np.full((n, len(hpe.HOTPAD_BODYPARTS), 3), -1.0, dtype=np.float32)

        for i in range(n):
            fr = np.full((h, w, 3), 40, dtype=np.uint8)
            cx = 90 + i * 6
            cy = 120
            # Textured body + ears + bright nose patch for realistic optical flow
            cv2.ellipse(fr, (cx, cy), (34, 18), 0.0, 0, 360, (120, 120, 125), -1)
            cv2.circle(fr, (cx + 22, cy - 10), 6, (215, 200, 205), -1)
            cv2.circle(fr, (cx + 22, cy + 10), 6, (215, 200, 205), -1)
            cv2.circle(fr, (cx + 34, cy), 4, (200, 190, 195), -1)
            frames.append(fr)

            nose = (float(cx + 34), float(cy))
            neck = (float(cx + 16), float(cy))
            mid = (float(cx), float(cy))
            tail = (float(cx - 32), float(cy))
            le = (float(cx + 22), float(cy - 10))
            re = (float(cx + 22), float(cy + 10))
            lh = (float(cx - 18), float(cy - 12))
            rh = (float(cx - 18), float(cy + 12))
            mb2 = (float(cx - 16), float(cy))
            kps[i] = _make_kp_row(nose, neck, mid, tail, le, re, lh, rh, mb2)
            records.append({
                "bbox": (cx - 40, cy - 26, 82, 52),
                "centroid": (float(cx), float(cy)),
                "torso_aspect": 1.9,
                "torso_major": 68.0,
                "tail_base_ocv": tail,
                "head_tip_ocv": nose,
            })

        # Frame 2: outlier ear jump (200 px away outside body) + Frame 4..6: nose swapped/flipped backward
        kps[2, hpe.BP_IDX["left_ear"]] = [float(w - 10), 10.0, 0.90]
        for g in (4, 5, 6):
            true_tail = kps[g, hpe.BP_IDX["tail_base"], :2].copy()
            kps[g, hpe.BP_IDX["nose"]] = [true_tail[0] - 5.0, true_tail[1], 0.85]

        ref = hpe._refine_skeleton_anatomical_flow(kps, frames, records)
        self.assertIsNotNone(ref)
        # Frame 2 outlier left_ear repaired back near cy - 10
        self.assertLess(abs(float(ref[2, hpe.BP_IDX["left_ear"], 1]) - 110.0), 8.0)
        # Frames 4..6 flipped nose repaired via LK flow within 6 px of true nose
        for g in (4, 5, 6):
            true_nx = 90 + g * 6 + 34
            err = float(np.hypot(ref[g, hpe.BP_IDX["nose"], 0] - true_nx, ref[g, hpe.BP_IDX["nose"], 1] - 120.0))
            self.assertLess(err, 6.0)

    def test_refine_records_with_sam_fallback_and_shadow_trim(self):
        bg = _make_synthetic_bg()
        pi = hpe.detect_hotpad_plate_roi(bg)
        fr = bg.copy()
        _draw_synthetic_mouse(fr, 180, 320, length=80, width=36, angle_deg=0.0)
        det = hpe._detect_hand_and_mouse(fr, bg, pi)
        # Expand OpenCV contour with an artificial shadow band on top
        pts_shadow = np.array([[135, 290], [225, 290], [225, 345], [135, 345]], dtype=np.int16)
        det_shadow = dict(det)
        det_shadow["contour_pts"] = pts_shadow
        det_shadow["bbox"] = (135, 290, 90, 55)
        det_shadow["area"] = float(90 * 55)

        # 1. Unavailable SAM returns records untouched
        out_none = hpe.refine_records_with_sam([fr], [det_shadow], pi, _model_override=(None, "cpu"))
        self.assertEqual(len(out_none), 1)
        self.assertAlmostEqual(out_none[0]["area"], float(90 * 55))

        # 2. Mocked SAM returning shadow-free tight mask inside crop refines contour & shrinks area
        class _FakeMasks:
            def __init__(self, arr):
                self.data = [arr]

        class _FakeRes:
            def __init__(self, arr):
                self.masks = _FakeMasks(arr)

        class _FakeSAM:
            def predict(self, crop, bboxes=None, points=None, labels=None, verbose=False, device="cpu"):
                ch, cw = crop.shape[:2]
                m = np.zeros((ch, cw), dtype=np.float32)
                # Smaller tight centered oval (~46% of det_shadow area) representing shadow removal
                cv2.ellipse(m, (cw // 2, ch // 2 + 5), (38, 19), 0.0, 0, 360, 1.0, -1)
                return [_FakeRes(m)]

        out_ref = hpe.refine_records_with_sam([fr], [det_shadow], pi, _model_override=(_FakeSAM(), "cpu"))
        self.assertEqual(len(out_ref), 1)
        self.assertLess(out_ref[0]["area"], det_shadow["area"] * 0.75)
        self.assertGreater(out_ref[0]["area"], det_shadow["area"] * 0.40)

    def test_map_yolo8_to_hotpad_kps_and_run_yolo_pose_override(self):
        # 8 keypoints: nose, left_ear, right_ear, neck, mid_back, left_hip, right_hip, tail_base
        kps8 = np.array([[
            [180.0, 120.0, 0.92],  # nose
            [168.0, 145.0, 0.88],  # left_ear
            [192.0, 145.0, 0.90],  # right_ear
            [180.0, 165.0, 0.91],  # neck
            [180.0, 220.0, 0.94],  # mid_back
            [162.0, 260.0, 0.86],  # left_hip
            [198.0, 260.0, 0.87],  # right_hip
            [180.0, 280.0, 0.93],  # tail_base
        ]], dtype=np.float32)
        kps27 = hpe.map_yolo8_to_hotpad_kps(kps8)
        self.assertEqual(kps27.shape, (1, len(hpe.HOTPAD_BODYPARTS), 3))
        self.assertAlmostEqual(float(kps27[0, hpe.BP_IDX["nose"], 1]), 120.0, places=2)
        self.assertAlmostEqual(float(kps27[0, hpe.BP_IDX["head_midpoint"], 0]), 180.0, places=2)
        self.assertAlmostEqual(float(kps27[0, hpe.BP_IDX["head_midpoint"], 1]), 145.0, places=2)
        self.assertAlmostEqual(float(kps27[0, hpe.BP_IDX["mouse_center"], 1]), 220.0, places=2)
        # Shoulders must remain unset so feature extraction relies directly on labeled neck
        self.assertEqual(float(kps27[0, hpe.BP_IDX["left_shoulder"], 2]), 0.0)
        self.assertEqual(float(kps27[0, hpe.BP_IDX["right_shoulder"], 2]), 0.0)

        canvas = np.zeros((400, 360, 3), dtype=np.uint8)
        hpe.draw_topview_skeleton(canvas, kps27[0])
        self.assertGreater(int(np.count_nonzero(canvas)), 100)

        class _FakeKps:
            def __init__(self, data):
                self.data = data

        class _FakeBoxes:
            def __init__(self, conf):
                self.conf = conf

        class _FakeRes:
            def __init__(self, data, conf):
                self.keypoints = _FakeKps(data)
                self.boxes = _FakeBoxes(conf)

        class _FakeYoloPose:
            def predict(self, frames, imgsz=640, conf=0.15, verbose=False, device="cpu"):
                # Two detections in one frame: pick highest-confidence box
                two = np.stack([np.zeros((8, 3), dtype=np.float32), kps8[0]], axis=0)
                confs = np.array([0.40, 0.91], dtype=np.float32)
                return [_FakeRes(two, confs) for _ in frames]

        frames = [np.zeros((400, 360, 3), dtype=np.uint8), np.zeros((400, 360, 3), dtype=np.uint8)]
        out_kps, bps, eng = hpe.run_yolo_hotpad_pose_on_frames(
            frames, model_path="hotpad_pose_ai.pt", _model_override=_FakeYoloPose()
        )
        self.assertEqual(len(bps), len(hpe.HOTPAD_BODYPARTS))
        self.assertIn("YOLO-Pose", eng)
        self.assertIsNotNone(out_kps)
        self.assertEqual(out_kps.shape, (2, len(hpe.HOTPAD_BODYPARTS), 3))
        self.assertAlmostEqual(float(out_kps[1, hpe.BP_IDX["tail_base"], 1]), 280.0, places=2)

        # Verify crop extraction + origin offset back-projection
        big_fr = np.zeros((960, 640, 3), dtype=np.uint8)
        crop, (ox, oy) = hpe.compute_hotpad_pose_crop(big_fr, (260, 420, 90, 120), pad_scale=2.2, min_side=240)
        self.assertEqual(crop.shape[0], crop.shape[1])
        self.assertGreaterEqual(crop.shape[0], 240)
        out_crop_kps, _, _ = hpe.run_yolo_hotpad_pose_on_frames(
            [big_fr],
            bboxes=[(260, 420, 90, 120)],
            model_path="hotpad_pose_ai.pt",
            _model_override=_FakeYoloPose(),
        )
        self.assertIsNotNone(out_crop_kps)
        self.assertAlmostEqual(float(out_crop_kps[0, hpe.BP_IDX["nose"], 0]), 180.0 + ox, places=2)
        self.assertAlmostEqual(float(out_crop_kps[0, hpe.BP_IDX["nose"], 1]), 120.0 + oy, places=2)

    def test_hotpad_pose_trainer_export_yolo_format(self):
        import json
        from scripts import hotpad_pose_trainer as hpt

        with tempfile.TemporaryDirectory() as tmpdir:
            img_dir = os.path.join(tmpdir, "images")
            os.makedirs(img_dir, exist_ok=True)
            recs = []
            for i in range(15):
                rel = os.path.join("images", f"sample_{i:02d}.jpg")
                fr = np.zeros((320, 240, 3), dtype=np.uint8)
                cv2.imwrite(os.path.join(tmpdir, rel), fr)
                recs.append({
                    "id": i + 1,
                    "image": rel,
                    "width": 240,
                    "height": 320,
                    "video": "v.mov",
                    "animal_id": "28",
                    "frame_idx": i * 5,
                    "sec": float(i),
                    "tag": "walk",
                    "bbox": [80.0, 90.0, 160.0, 230.0],
                    "keypoints": [
                        [120.0, 95.0, 2], [108.0, 110.0, 2], [132.0, 110.0, 2], [120.0, 125.0, 2],
                        [120.0, 165.0, 2], [104.0, 200.0, 2], [136.0, 200.0, 2], [120.0, 222.0, 2],
                    ],
                    "status": "verified" if i < 6 else "prelabeled",
                })
            with open(os.path.join(tmpdir, "annotations.json"), "w", encoding="utf-8") as fh:
                json.dump({"keypoints_names": hpt.KEYPOINT_NAMES, "flip_idx": hpt.FLIP_IDX, "records": recs}, fh)

            # Should refuse when < 12 verified frames exist
            with self.assertRaises(ValueError):
                hpt.export_yolo_pose_dataset(tmpdir, allow_prelabeled=False)

            # Mark 14 frames verified -> export succeeds with 4x discrete rotation expansion
            for i in range(14):
                recs[i]["status"] = "verified"
            with open(os.path.join(tmpdir, "annotations.json"), "w", encoding="utf-8") as fh:
                json.dump({"keypoints_names": hpt.KEYPOINT_NAMES, "flip_idx": hpt.FLIP_IDX, "records": recs}, fh)

            yaml_path, stats = hpt.export_yolo_pose_dataset(tmpdir, allow_prelabeled=False)
            self.assertEqual(stats["total"], 14)
            self.assertGreaterEqual(stats["train"], 8)
            self.assertGreaterEqual(stats["val"], 4)
            self.assertEqual(stats["train_exported"], stats["train"] * 4)
            self.assertEqual(stats["val_exported"], stats["val"])
            with open(yaml_path, encoding="utf-8") as yf:
                ytext = yf.read()
            self.assertIn("kpt_shape: [8, 3]", ytext)
            self.assertIn(f"flip_idx: {hpt.FLIP_IDX}", ytext)

            lbl_dir = os.path.join(os.path.dirname(yaml_path), "labels", "train")
            lbl_files = os.listdir(lbl_dir)
            self.assertTrue(len(lbl_files) > 0)
            with open(os.path.join(lbl_dir, lbl_files[0]), encoding="utf-8") as lf:
                cols = lf.read().strip().split()
            self.assertEqual(len(cols), 5 + 8 * 3)

    def test_downscaled_workspace_and_debris_rejection_for_t0(self):
        # 1. Full 1080x1920 frame uses downscaled workspace (~1/3) and maps coordinates back to 1080x1920
        bg_hd = _make_synthetic_bg(w=1080, h=1920)
        pi_hd = hpe.detect_hotpad_plate_roi(bg_hd)
        self.assertLess(pi_hd["work_scale"], 0.40)
        fr_hd = bg_hd.copy()
        _draw_synthetic_mouse(fr_hd, 540, 960, length=210, width=96, angle_deg=90.0)
        det_hd = hpe._detect_hand_and_mouse(fr_hd, bg_hd, pi_hd)
        self.assertTrue(det_hd["mouse_present"])
        self.assertIsNotNone(det_hd["bbox"])
        self.assertAlmostEqual(det_hd["centroid"][0], 540.0, delta=12.0)
        self.assertAlmostEqual(det_hd["centroid"][1], 960.0, delta=12.0)
        self.assertGreater(det_hd["area"], 15000.0)

        # 2. Border scenario: real mouse (even mostly near border) beats empty-plate bedding speck
        bg = _make_synthetic_bg(w=360, h=640)
        pi = hpe.detect_hotpad_plate_roi(bg)
        with tempfile.TemporaryDirectory() as tmpdir:
            vpath = os.path.join(tmpdir, "debris_t0.avi")
            fps = 15.0
            vw = cv2.VideoWriter(vpath, cv2.VideoWriter_fourcc(*"MJPG"), fps, (360, 640))
            for f_i in range(int(14 * fps)):
                sec = f_i / fps
                fr = bg.copy()
                if sec < 6.0:
                    # Real mouse walking near top edge / tube (often triggers border_entry)
                    _draw_synthetic_mouse(fr, 180, 65 if sec < 3.5 else 240, length=75, width=34, angle_deg=90.0)
                elif sec < 7.0:
                    # Hand pickup
                    cv2.rectangle(fr, (90, 80), (260, 380), (210, 120, 40), -1)
                else:
                    # Tiny ~320px^2 static bedding clump left behind on empty black plate
                    cv2.rectangle(fr, (165, 300), (185, 318), (210, 210, 210), -1)
                vw.write(fr)
            vw.release()

            cap = cv2.VideoCapture(vpath)
            pres = hpe.scan_video_presence(cap, bg, pi, cutoff_sec=30.0, stride=1)
            cap.release()
            self.assertLess(pres["t0_sec"], 5.0)
            self.assertLess(pres["t_end_sec"], 7.2)

    def test_behavior_ml_feature_matrix_and_classifier_fusion(self):
        n = 60
        secs = np.linspace(0.0, 4.0, n)
        recs = []
        kps = np.zeros((n, len(hpe.HOTPAD_BODYPARTS), 3), dtype=np.float32)
        bg = _make_synthetic_bg()
        pi = hpe.detect_hotpad_plate_roi(bg)
        for i in range(n):
            recs.append({
                "frame_idx": i * 2,
                "sec": float(secs[i]),
                "bbox": (150, 270, 60, 100),
                "dlc_bbox": (150, 270, 60, 100),
                "area": 3800.0,
                "centroid": (180.0, 320.0),
                "torso_major": 85.0,
                "torso_minor": 38.0,
                "torso_aspect": 1.35 if 18 <= i <= 36 else 2.1,
                "over_wall_frac": 0.0,
                "pink_paw_score": 0.01,
                "bright_head_frac": 0.02,
                "contour_pts": np.array([[155, 275], [205, 275], [205, 365], [155, 365]], dtype=np.int16),
            })
            # Stationary slightly hunched middle span (would not trigger extreme rule-only threshold cleanly)
            if 18 <= i <= 36:
                kps[i, hpe.BP_IDX["nose"]] = [180.0, 305.0, 0.9]
                kps[i, hpe.BP_IDX["neck"]] = [180.0, 290.0, 0.9]
                kps[i, hpe.BP_IDX["mid_back"]] = [180.0, 315.0, 0.9]
                kps[i, hpe.BP_IDX["tail_base"]] = [180.0, 350.0, 0.9]
                kps[i, hpe.BP_IDX["left_ear"]] = [168.0, 286.0, 0.9]
                kps[i, hpe.BP_IDX["right_ear"]] = [192.0, 286.0, 0.9]
            else:
                kps[i, hpe.BP_IDX["nose"]] = [180.0, 250.0, 0.9]
                kps[i, hpe.BP_IDX["neck"]] = [180.0, 275.0, 0.9]
                kps[i, hpe.BP_IDX["mid_back"]] = [180.0, 310.0, 0.9]
                kps[i, hpe.BP_IDX["tail_base"]] = [180.0, 360.0, 0.9]
                kps[i, hpe.BP_IDX["left_ear"]] = [170.0, 265.0, 0.9]
                kps[i, hpe.BP_IDX["right_ear"]] = [190.0, 265.0, 0.9]

        feats = hpe.extract_hotpad_features(recs, kps, pi, fps=15.0, stride=1)
        x_mat = hpe.build_behavior_feature_matrix(feats)
        self.assertEqual(x_mat.shape, (n, len(hpe.BEHAVIOR_FEATURE_NAMES)))
        self.assertTrue(np.all(np.isfinite(x_mat)))

        # 1. Always verify pure-NumPy portable .npz forest fusion without requiring sklearn
        nh_idx = hpe.BEHAVIOR_FEATURE_NAMES.index("nose_hip_ratio")
        with tempfile.TemporaryDirectory() as tmpdir:
            npz_path = os.path.join(tmpdir, "beh.npz")
            np.savez_compressed(
                npz_path,
                children_left=np.array([1, -1, -1], dtype=np.int32),
                children_right=np.array([2, -1, -1], dtype=np.int32),
                feature=np.array([nh_idx, -2, -2], dtype=np.int32),
                threshold=np.array([0.85, -2.0, -2.0], dtype=np.float64),
                leaf_probs=np.array([[0.5, 0.5], [0.02, 0.98], [0.98, 0.02]], dtype=np.float64),
                offsets=np.array([0, 3], dtype=np.int32),
                classes=np.array(["NONE", hpe.EVENT_PAW_LICKING]),
                feature_names=np.array(list(hpe.BEHAVIOR_FEATURE_NAMES)),
            )
            evs_npz = hpe.detect_hotpad_events(
                feats, recs, t0_sec=0.0, t_end_sec=4.0, kps=kps, use_ml_classifier=True, behavior_model_path=npz_path
            )
            self.assertTrue(any(e["type_code"] == hpe.EVENT_PAW_LICKING for e in evs_npz))

        # 2. If sklearn + joblib are installed, verify export_rf_to_npz & .joblib exact parity
        try:
            import joblib
            from sklearn.ensemble import RandomForestClassifier
            from scripts.train_hotpad_behavior import export_rf_to_npz
        except ImportError:
            return

        y = np.array([hpe.EVENT_PAW_LICKING if 18 <= i <= 36 else "NONE" for i in range(n)])
        clf = RandomForestClassifier(n_estimators=20, random_state=42).fit(x_mat, y)
        with tempfile.TemporaryDirectory() as tmpdir:
            jpath = os.path.join(tmpdir, "beh.joblib")
            npath = os.path.join(tmpdir, "beh.npz")
            joblib.dump(
                {"model": clf, "classes": list(clf.classes_), "feature_names": list(hpe.BEHAVIOR_FEATURE_NAMES)},
                jpath,
            )
            export_rf_to_npz(clf, hpe.BEHAVIOR_FEATURE_NAMES, npath)
            prf = hpe._PortableRandomForest.load_npz(npath)
            self.assertTrue(np.allclose(clf.predict_proba(x_mat), prf.predict_proba(x_mat), atol=1e-5))
            evs = hpe.detect_hotpad_events(
                feats, recs, t0_sec=0.0, t_end_sec=4.0, kps=kps, use_ml_classifier=True, behavior_model_path=jpath
            )
            self.assertTrue(any(e["type_code"] == hpe.EVENT_PAW_LICKING for e in evs))

    def test_score_pose_uncertainty_active_learning(self):
        from scripts import hotpad_pose_trainer as hpt

        rec_ok = {"over_wall_frac": 0.0, "torso_aspect": 1.9}
        # Missing row -> max uncertainty
        sc_miss, tag_miss = hpt.score_pose_uncertainty(None, rec_ok)
        self.assertEqual(tag_miss, "missed")
        self.assertGreaterEqual(sc_miss, 2.5)

        # Clean elongated pose -> low uncertainty
        kp_good = np.zeros((len(hpe.HOTPAD_BODYPARTS), 3), dtype=np.float32)
        for nm, (px, py) in [
            ("nose", (180, 120)), ("left_ear", (170, 140)), ("right_ear", (190, 140)),
            ("neck", (180, 155)), ("mid_back", (180, 200)),
            ("left_hip", (165, 240)), ("right_hip", (195, 240)), ("tail_base", (180, 260)),
        ]:
            kp_good[hpe.BP_IDX[nm]] = [px, py, 0.92]
        sc_good, _ = hpt.score_pose_uncertainty(kp_good, rec_ok)
        self.assertLess(sc_good, 0.4)

        # Flipped nose behind neck -> flagged anat_flip with high uncertainty
        kp_flip = kp_good.copy()
        kp_flip[hpe.BP_IDX["nose"]] = [180, 230, 0.80]
        sc_flip, tag_flip = hpt.score_pose_uncertainty(kp_flip, rec_ok)
        self.assertEqual(tag_flip, "anat_flip")
        self.assertGreater(sc_flip, sc_good + 1.0)

    def test_plate_roi_hull_fills_edge_leaking_glare_bay_and_cool_tint(self):
        # Real recordings: blue-white glare leaks to the plate edge, so the raw dark
        # contour has a deep bay; the plate mask must still cover the glare (convex hull).
        bg = np.full((640, 360, 3), (145, 195, 225), dtype=np.uint8)
        cv2.rectangle(bg, (55, 20), (305, 610), (70, 52, 40), -1)  # cool-tinted dark plate (B>R)
        cv2.ellipse(bg, (230, 300), (90, 70), 0, 0, 360, (255, 238, 222), -1)  # bluish glare
        cv2.rectangle(bg, (290, 270), (305, 330), (255, 238, 222), -1)  # glare touching edge
        info = hpe.detect_hotpad_plate_roi(bg)
        self.assertEqual(int(info["plate_mask"][300, 230]), 255)
        self.assertEqual(int(info["plate_mask"][300, 298]), 255)
        self.assertEqual(int(info["plate_mask"][320, 15]), 0)
        self.assertEqual(int(info["plate_mask"][320, 340]), 0)

    def test_glossy_fur_under_bluish_glare_is_not_a_glove(self):
        bg = _make_synthetic_bg()
        pi = hpe.detect_hotpad_plate_roi(bg)
        fr = bg.copy()
        # Mouse body whose back reflects the bluish glare (HSV ~ (104, 62, 175))
        cv2.ellipse(fr, (180, 400), (40, 17), 90, 0, 360, (175, 152, 132), -1)
        det = hpe._detect_hand_and_mouse(fr, bg, pi)
        self.assertFalse(det["hand_present"])
        self.assertTrue(det["mouse_present"])
        # A real saturated nitrile glove is still detected
        fr2 = fr.copy()
        cv2.circle(fr2, (190, 270), 75, (210, 130, 40), -1)
        self.assertTrue(hpe._detect_hand_and_mouse(fr2, bg, pi)["hand_present"])

    def test_presence_scan_ignores_single_frame_hand_flicker_and_area_outliers(self):
        bg = _make_synthetic_bg()
        pi = hpe.detect_hotpad_plate_roi(bg)
        fps = 20.0
        with tempfile.TemporaryDirectory() as tmp:
            vid = os.path.join(tmp, "flicker.mp4")
            wr = cv2.VideoWriter(vid, cv2.VideoWriter_fourcc(*"mp4v"), fps, (360, 640))
            for i in range(int(12 * fps)):
                t = i / fps
                fr = bg.copy()
                if 1.0 <= t < 10.0:
                    _draw_synthetic_mouse(fr, 180, 300)
                if abs(t - 4.0) < 0.5 / fps:
                    cv2.circle(fr, (100, 500), 40, (210, 130, 40), -1)  # 1-frame glove false hit
                if 5.0 <= t < 6.5:
                    # Stretched / wall-rearing posture: area far above the nominal band
                    _draw_synthetic_mouse(fr, 180, 300, length=150, width=60)
                if t >= 10.0:
                    cv2.circle(fr, (190, 300), 75, (210, 130, 40), -1)  # real pickup
                    _draw_synthetic_mouse(fr, 180, 300)
                wr.write(fr)
            wr.release()
            cap = cv2.VideoCapture(vid)
            pres = hpe.scan_video_presence(cap, bg, pi, cutoff_sec=30.0)
            cap.release()
            self.assertLessEqual(pres["t0_sec"], 1.5)
            self.assertGreaterEqual(pres["t_end_sec"], 9.7)
            self.assertLessEqual(pres["t_end_sec"], 10.3)

    def test_yolo_refine_keeps_full_cutoff_window_when_t0_moves_later(self):
        fps = 10.0
        secs = np.arange(0.0, 26.0, 1.0 / fps)
        recs = [{"sec": float(s)} for s in secs]
        kps = np.zeros((len(secs), len(hpe.HOTPAD_BODYPARTS), 3), dtype=np.float32)
        kps[secs >= 3.0, :, 2] = 0.9  # YOLO sees the mouse only from 3.0 s
        t0, t_end, changed = hpe._refine_t0_tend_with_yolo(recs, kps, 1.5, 21.5, cutoff_sec=20.0, cutoff_reached=True)
        self.assertTrue(changed)
        self.assertAlmostEqual(t0, 3.0, delta=0.11)
        self.assertAlmostEqual(t_end - t0, 20.0, delta=0.15)

    def test_summary_first_nociceptive_ignores_rearing(self):
        def ev(code, st):
            return {"type_code": code, "start_video_s": st, "end_video_s": st + 1.0, "peak_video_s": st + 0.5, "valid": True}
        res = {
            "t0_sec": 2.0, "t_end_sec": 20.0, "duration_s": 25.0, "cutoff_sec": 20.0, "cutoff_reached": False,
            "events": [ev(hpe.EVENT_REARING, 4.0), ev(hpe.EVENT_PAW_LICKING, 9.0), ev(hpe.EVENT_JUMP_FLINCH, 12.0)],
        }
        sm = hpe.recompute_hotpad_timings(res)["summary"]
        self.assertAlmostEqual(sm["first_anomaly_rel_s"], 2.0)
        self.assertAlmostEqual(sm["first_nociceptive_rel_s"], 7.0)
        self.assertEqual(sm["first_nociceptive_type"], hpe.EVENT_LABELS_HU[hpe.EVENT_PAW_LICKING])

    def test_animal_time_removal_vs_pre_removal_reaction_and_cutoff(self):
        def ev(code, st):
            return {"type_code": code, "start_video_s": st, "end_video_s": st + 0.8, "peak_video_s": st + 0.4, "valid": True}
        base = {
            "t0_sec": 2.0, "t_end_sec": 16.5, "duration_s": 25.0, "cutoff_sec": 30.0, "cutoff_reached": False,
            "events": [ev(hpe.EVENT_REARING, 5.0), ev(hpe.EVENT_PAW_LICKING, 15.2)],
        }
        sm = hpe.recompute_hotpad_timings(dict(base, latency_mode="removal"))["summary"]
        self.assertAlmostEqual(sm["animal_time_s"], 14.5)
        self.assertEqual(sm["animal_time_source"], "Kivétel")
        self.assertAlmostEqual(sm["pre_removal_reaction_rel_s"], 13.2)

        sm_r = hpe.recompute_hotpad_timings(dict(base, latency_mode="reaction"))["summary"]
        self.assertAlmostEqual(sm_r["animal_time_s"], 13.2)
        self.assertIn("Lábnyalogatás", sm_r["animal_time_source"])

        # No nociceptive reaction within the 3 s pre-removal window -> falls back to removal time
        far = dict(base, latency_mode="reaction", events=[ev(hpe.EVENT_REARING, 5.0)])
        self.assertAlmostEqual(hpe.recompute_hotpad_timings(far)["summary"]["animal_time_s"], 14.5)

        # Rearing never ends the latency, even when it is going on at the removal
        ongoing = dict(base, latency_mode="reaction", events=[
            {"type_code": hpe.EVENT_REARING, "start_video_s": 12.6, "end_video_s": 16.4, "peak_video_s": 14.0, "valid": True}])
        self.assertAlmostEqual(hpe.recompute_hotpad_timings(ongoing)["summary"]["animal_time_s"], 14.5)
        # A paw-licking bout that began 3.9 s before the removal and is still going on counts; a 12 s one does not
        ongoing_lick = dict(base, latency_mode="reaction", events=[
            {"type_code": hpe.EVENT_PAW_LICKING, "start_video_s": 12.6, "end_video_s": 16.4, "peak_video_s": 14.0, "valid": True}])
        self.assertAlmostEqual(hpe.recompute_hotpad_timings(ongoing_lick)["summary"]["animal_time_s"], 10.6)
        climb = dict(base, latency_mode="reaction", events=[
            {"type_code": hpe.EVENT_PAW_LICKING, "start_video_s": 4.0, "end_video_s": 16.4, "peak_video_s": 9.0, "valid": True}])
        self.assertAlmostEqual(hpe.recompute_hotpad_timings(climb)["summary"]["animal_time_s"], 14.5)

        cut = dict(base, t_end_sec=32.0, cutoff_reached=True, latency_mode="reaction", score_cap_sec=0)
        self.assertAlmostEqual(hpe.recompute_hotpad_timings(cut)["summary"]["animal_time_s"], 30.0)

    def test_first_nociceptive_is_the_default_latency(self):
        def ev(code, st):
            return {"type_code": code, "start_video_s": st, "end_video_s": st + 0.8, "peak_video_s": st + 0.4, "valid": True}
        self.assertEqual(hpe.DEFAULT_LATENCY_MODE, hpe.LATENCY_MODE_FIRST_NOCI)
        # hand-timed 11.85 s, removal 14.6 s: the first paw lick (11.9 s) is much closer than the removal
        res = {
            "t0_sec": 0.0, "t_end_sec": 14.6, "duration_s": 25.0, "cutoff_sec": 30.0, "cutoff_reached": False,
            "events": [ev(hpe.EVENT_REARING, 4.0), ev(hpe.EVENT_PAW_LICKING, 11.9), ev(hpe.EVENT_JUMP_FLINCH, 13.0)],
        }
        sm = hpe.recompute_hotpad_timings(res)["summary"]
        self.assertAlmostEqual(sm["animal_time_s"], 11.9)
        self.assertIn("Első nociceptív", sm["animal_time_source"])
        self.assertAlmostEqual(sm["removal_latency_s"], 14.6)
        self.assertEqual(sm["latency_mode"], hpe.LATENCY_MODE_FIRST_NOCI)
        self.assertFalse(sm["latency_needs_review"])
        self.assertLess(abs(sm["animal_time_s"] - 11.85), abs(sm["removal_latency_s"] - 11.85))
        self.assertEqual(sm["warnings"], "")

    def test_first_nociceptive_flags_large_gap_and_missing_reaction(self):
        def ev(code, st):
            return {"type_code": code, "start_video_s": st, "end_video_s": st + 0.8, "peak_video_s": st + 0.4, "valid": True}
        base = {"t0_sec": 0.0, "t_end_sec": 14.6, "duration_s": 25.0, "cutoff_sec": 30.0, "cutoff_reached": False}
        gap = hpe.recompute_hotpad_timings(dict(base, events=[ev(hpe.EVENT_PAW_LICKING, 6.0)]))["summary"]
        self.assertAlmostEqual(gap["animal_time_s"], 6.0)
        self.assertIn("ellenőrizd", gap["warnings"])
        # only rearing before the removal: not silently "removal = latency"
        none = hpe.recompute_hotpad_timings(dict(base, events=[ev(hpe.EVENT_REARING, 6.0)]))["summary"]
        self.assertAlmostEqual(none["animal_time_s"], 14.6)
        self.assertEqual(none["animal_time_source"], hpe.LATENCY_SOURCE_REMOVAL_NO_REACTION)
        self.assertTrue(none["latency_needs_review"])
        self.assertIn("kézi döntés", none["warnings"])
        # cutoff stays the cutoff
        cut = hpe.recompute_hotpad_timings(dict(base, t_end_sec=30.0, cutoff_reached=True, score_cap_sec=0,
                                                events=[ev(hpe.EVENT_PAW_LICKING, 6.0)]))["summary"]
        self.assertAlmostEqual(cut["animal_time_s"], 30.0)

    def test_trial_observation_flags_missing_placement_and_removal(self):
        def recs(spec):
            out = []
            for t, hand, cam, mouse in spec:
                out.append({"sec": t, "hand_present": hand, "camera_moved": cam, "mouse_present": mouse})
            return out
        dt = 0.1
        # normal trial: hand places at 1-2 s, mouse 2-12 s, hand removes at 12 s
        normal = recs([(i * dt, 1.0 <= i * dt < 2.0 or 12.0 <= i * dt < 13.0, False, i * dt >= 1.5 and i * dt < 12.5)
                       for i in range(150)])
        ob = hpe.assess_trial_observation(normal, 2.0, 12.0, 15.0, False)
        self.assertTrue(ob["placement_observed"])
        self.assertTrue(ob["removal_observed"])
        self.assertEqual(ob["warnings"], [])
        # camera swings onto an already occupied plate at 5 s (the off-plate view is also flagged as
        # "hand" by the frame difference); recording stops with the mouse still there
        cut = recs([(i * dt, i * dt < 5.2, i * dt < 4.9, i * dt >= 5.0) for i in range(120)])
        ob2 = hpe.assess_trial_observation(cut, 5.0, 11.95, 12.0, False)
        self.assertFalse(ob2["placement_observed"])
        self.assertFalse(ob2["removal_observed"])
        self.assertEqual(len(ob2["warnings"]), 2)
        # trial ends 1 s before the last frame, mouse still on the plate -> removal not seen;
        # the same ending with an empty plate at the end -> removal seen
        late = recs([(i * dt, 1.0 <= i * dt < 2.0, False, i * dt >= 1.5) for i in range(150)])
        self.assertFalse(hpe.assess_trial_observation(late, 2.0, 14.0, 15.0, False)["removal_observed"])
        gone = recs([(i * dt, 1.0 <= i * dt < 2.0, False, 1.5 <= i * dt < 14.2) for i in range(150)])
        self.assertTrue(hpe.assess_trial_observation(gone, 2.0, 14.0, 15.0, False)["removal_observed"])
        # lifted out at the top edge, a few stray "mouse" flags on the empty plate afterwards
        stray = recs([(i * dt, 1.0 <= i * dt < 2.0, False, 1.5 <= i * dt < 14.0 or i in (146, 149))
                      for i in range(150)])
        self.assertTrue(hpe.assess_trial_observation(stray, 2.0, 14.0, 15.0, False)["removal_observed"])

    def test_illumination_compensation(self):
        rng = np.random.default_rng(0)
        bg = rng.integers(60, 200, size=(60, 80, 3), dtype=np.uint8)
        mask = np.zeros((60, 80), np.uint8)
        mask[10:50, 20:60] = 255
        dim = (bg.astype(np.float32) * np.array([0.7, 0.75, 0.8])).astype(np.uint8)  # room light dimmed
        fixed = hpe._compensate_illumination(dim, bg, mask)
        self.assertLess(float(np.mean(np.abs(fixed.astype(int) - bg.astype(int)))), 3.0)
        same = bg.copy()
        self.assertIs(hpe._compensate_illumination(same, bg, mask), same)  # steady light: untouched
        leap = bg.copy()
        leap[:, :20] = 10  # dark mouse leaping toward the camera over the left wall only
        self.assertIs(hpe._compensate_illumination(leap, bg, mask), leap)

    def test_animal_time_is_marked_censored_when_removal_not_recorded(self):
        res = {
            "t0_sec": 19.4, "t_end_sec": 45.5, "duration_s": 45.53, "cutoff_sec": 30.0, "cutoff_reached": False,
            "removal_observed": False, "trial_warnings": ["Kivétel nem látszik (a videó előbb ér véget)"],
            "events": [],
        }
        sm = hpe.recompute_hotpad_timings(dict(res, score_cap_sec=0))["summary"]
        self.assertAlmostEqual(sm["animal_time_s"], 26.1, delta=0.01)
        self.assertIn("Videó vége", sm["animal_time_source"])
        self.assertIn("Kivétel nem látszik", sm["warnings"])
        # with the default 20 s scoring cap the censored 26.1 s is a valid 20 s
        sm20 = hpe.recompute_hotpad_timings(dict(res))["summary"]
        self.assertAlmostEqual(sm20["animal_time_s"], 20.0)
        self.assertTrue(sm20["animal_time_source"].startswith("Max 20 s"))

    def test_score_cap_20s_keeps_raw_removal_latency(self):
        res = {"t0_sec": 2.0, "t_end_sec": 24.4, "duration_s": 30.0, "cutoff_sec": 30.0, "cutoff_reached": False,
               "events": [], "latency_mode": "removal"}
        sm = hpe.recompute_hotpad_timings(dict(res))["summary"]
        self.assertAlmostEqual(sm["animal_time_s"], 20.0)
        self.assertIn("Kivétel: 22.40 s", sm["animal_time_source"])
        self.assertAlmostEqual(sm["removal_latency_s"], 22.4)
        below = hpe.recompute_hotpad_timings(dict(res, t_end_sec=18.0))["summary"]
        self.assertAlmostEqual(below["animal_time_s"], 16.0)
        self.assertEqual(below["animal_time_source"], "Kivétel")
        cut = hpe.recompute_hotpad_timings(dict(res, t_end_sec=33.0, cutoff_reached=True))["summary"]
        self.assertAlmostEqual(cut["animal_time_s"], 20.0)
        self.assertIn("Cutoff", cut["animal_time_source"])


class TestStretchedWallRearing(unittest.TestCase):
    def _feats(self, n=300, fps=30.0):
        one = np.ones(n, dtype=np.float64)
        return {
            "secs": np.arange(n) / fps,
            "baseline_bl": 100.0 * one,
            "body_len_ratio": 1.0 * one, "torso_major_ratio": 1.0 * one, "torso_aspect": 3.0 * one,
            "aspect": 3.0 * one, "head_scale_ratio": 1.0 * one, "ear_dist_ratio": 1.0 * one,
            "head_sil_ratio": 0.9 * one, "head_tri_ratio": one.copy(), "nose_protrusion_ratio": one.copy(),
            "head_missing_flag": 0.0 * one, "over_wall_frac": 0.0 * one, "nose_hip_ratio": one.copy(),
            "spine_bend_deg": 5.0 * one, "wall_dist_bl": 0.2 * one, "wall_dist_px": 20.0 * one,
            "center_speed_bl": 0.3 * one, "head_rel_speed_bl": 0.1 * one, "body_accel_bl": 0.5 * one,
            "disp_02s_bl": 0.02 * one, "head_outward_cos": 0.0 * one, "bright_head_ratio": one.copy(),
            "area_ratio": one.copy(), "pink_score": 0.0 * one, "cx": 100.0 * one, "cy": 100.0 * one,
            "hx": 100.0 * one, "hy": 60.0 * one,
        }

    def test_short_stretched_rearing_detected_and_wall_walk_ignored(self):
        f = self._feats()
        sl = slice(120, 133)  # 0.4 s: against the wall, head raised (enlarged silhouette)
        f["wall_dist_bl"][sl] = 0.0
        f["over_wall_frac"][sl] = 0.08
        f["head_sil_ratio"][sl] = 1.6
        sl2 = slice(200, 240)  # walking along the wall, head at normal size -> no rearing
        f["wall_dist_bl"][sl2] = 0.0
        f["over_wall_frac"][sl2] = 0.06
        recs = [{"frame_idx": i} for i in range(len(f["secs"]))]
        evs = hpe.detect_hotpad_events(f, recs, t0_sec=0.0, t_end_sec=9.9, use_ml_classifier=False)
        rear = [e for e in evs if e["type_code"] == hpe.EVENT_REARING]
        self.assertEqual(len(rear), 1, rear)
        self.assertAlmostEqual(rear[0]["start_rel_s"], 4.0, delta=0.1)
        self.assertGreaterEqual(rear[0]["duration_s"], 0.3)


if __name__ == "__main__":
    unittest.main()
