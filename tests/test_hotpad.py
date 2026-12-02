import csv
import os
import tempfile
import unittest

import cv2
import numpy as np

import MouseTracker as mt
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
            root = mt.tk.Tk()
            root.withdraw()
        except mt.tk.TclError:
            self.skipTest("Tk display unavailable in headless environment")
        try:
            app = mt.PerVideoIDTrackerApp(root)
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


if __name__ == "__main__":
    unittest.main()
