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
import moving_camera_engine as mce


class TestMovingCameraEngine(unittest.TestCase):
    """Unit and synthetic-video tests for moving-camera and overhead drift analysis."""

    def test_deinterlace_reduces_combing_and_preserves_shape(self):
        img = np.zeros((120, 160, 3), dtype=np.uint8)
        img[0::2] = 220
        img[1::2] = 20
        out = mce.deinterlace_frame(img)
        self.assertEqual(out.shape, img.shape)
        self.assertEqual(out.dtype, np.uint8)
        # Alternating row-to-row contrast should drop dramatically after field blending
        orig_row_diff = float(np.mean(np.abs(np.diff(img.astype(np.float32), axis=0))))
        out_row_diff = float(np.mean(np.abs(np.diff(out.astype(np.float32), axis=0))))
        self.assertLess(out_row_diff, orig_row_diff * 0.20)
        self.assertTrue(mce.needs_deinterlace("/tmp/clip.MTS"))
        self.assertFalse(mce.needs_deinterlace("/tmp/clip.mp4"))

    def test_camera_pan_odometry_recovers_known_pan_with_masked_mouse(self):
        rng = np.random.default_rng(42)
        world_w, world_h = 1600, 360
        view_w = 640

        # Rich non-periodic background landmarks + ladder rungs
        world = np.full((world_h, world_w, 3), 215, dtype=np.uint8)
        for x in range(40, world_w, 45):
            cv2.line(world, (x, 150), (x + 14, 240), (65, 65, 65), 3)
        for _ in range(180):
            rx = int(rng.integers(20, world_w - 60))
            ry = int(rng.integers(60, 300))
            rw = int(rng.integers(14, 48))
            rh = int(rng.integers(10, 34))
            col = int(rng.integers(90, 170))
            cv2.rectangle(world, (rx, ry), (rx + rw, ry + rh), (col, col, col), -1)

        odom = mce.CameraPanOdometry(scale=0.5)
        pan_per_frame = 25.0
        n_frames = 11  # 10 steps -> +250 px true pan
        for i in range(n_frames):
            cam_x = int(round(i * pan_per_frame))
            frame = world[:, cam_x : cam_x + view_w].copy()
            # Draw a dark moving "mouse" staying near frame center that moves at different speed
            mx, my, mw, mh = 250, 120, 110, 65
            cv2.ellipse(frame, (mx + mw // 2, my + mh // 2), (mw // 2, mh // 2), 0, 0, 360, (25, 25, 25), -1)
            _dx, _dy, cum_x, _cum_y = odom.update(frame, mouse_bbox=(mx, my, mw, mh))

        expected_pan = (n_frames - 1) * pan_per_frame
        self.assertAlmostEqual(cum_x, expected_pan, delta=3.5)

    def test_dynamic_ladder_line_estimator_tracks_tilted_rail(self):
        h, w = 540, 720
        gray = np.full((h, w), 220, dtype=np.uint8)
        true_slope = 0.04
        true_intercept = 290.0
        # Draw tilted rungs centered along y = true_slope * x + true_intercept
        for x in range(20, w - 20, 28):
            ymid = int(round(true_slope * x + true_intercept))
            cv2.line(gray, (x, ymid - 12), (x + 8, ymid + 12), 45, 3)

        est = mce.DynamicLadderLineEstimator(h, w)
        slope, _intercept = est.update(gray)
        self.assertAlmostEqual(slope, true_slope, delta=0.02)
        # rail_y_at tracks the bottom edge of the rung band (ymid + 12 px)
        mid_err = abs(est.rail_y_at(w * 0.5) - (true_slope * (w * 0.5) + true_intercept + 12.0))
        self.assertLess(mid_err, 8.0)

    def test_segment_and_score_runs_handles_rewinds_and_pauses(self):
        fps = 25.0
        stride = 2
        dt = stride / fps
        records = []
        t = 0.5

        def add_crossing(start_wx, end_wx, dur_s, pause_s=0.0):
            nonlocal t
            n_steps = int(round(dur_s / dt))
            mid_step = n_steps // 2
            cam_x = start_wx - 700.0
            for k in range(n_steps):
                if pause_s > 0 and k == mid_step:
                    n_pause = int(round(pause_s / dt))
                    for _ in range(n_pause):
                        records.append({
                            "sec": t, "cam_x": cam_x, "cam_y": 0.0, "rel_y": -30.0,
                            "det": {"center": (700.0, 500.0), "bbox": (600, 440, 200, 120)},
                            "dip": None,
                        })
                        t += dt
                wx = start_wx + (end_wx - start_wx) * (k / max(1, n_steps - 1))
                cam_x = wx - 700.0
                records.append({
                    "sec": t, "cam_x": cam_x, "cam_y": 0.0, "rel_y": -30.0 + 2.0 * np.sin(k * 0.4),
                    "det": {"center": (700.0, 500.0), "bbox": (600, 440, 200, 120)},
                    "dip": None,
                })
                t += dt

        # Run 1 (with 2.5s mid-run pause), Run 2, short stationary noise, Run 3
        add_crossing(100.0, 2500.0, 4.0, pause_s=2.5)
        t += 4.0
        add_crossing(100.0, 2500.0, 4.0)
        t += 2.0
        # Stationary false segment (span < 60 px)
        for _ in range(10):
            records.append({
                "sec": t, "cam_x": -500.0, "cam_y": 0.0, "rel_y": -25.0,
                "det": {"center": (700.0, 500.0), "bbox": (600, 440, 200, 120)},
                "dip": None,
            })
            t += dt
        t += 3.0
        add_crossing(100.0, 2500.0, 3.5)

        res = mce.segment_and_score_runs(
            records, fps=fps, gate_dist_cm=60.0, target_runs=3, lock_lr=True, stride=stride
        )
        runs = res["runs"]
        self.assertEqual(len(runs), 3)
        # Scale should self-calibrate near 2400 / 60 = 40 px/cm (after 3% end trim ~ 38-40)
        self.assertGreater(res["px_per_cm"], 34.0)
        self.assertLess(res["px_per_cm"], 42.0)
        # Run 1 should preserve the 2.5s freeze in its freeze list
        self.assertGreaterEqual(len(runs[0]["freezes"]), 1)
        # Zones should sum close to transit_time and speed should be realistic (~8-20 cm/s)
        for r in runs:
            self.assertGreater(r["avg_speed_cm_s"], 5.0)
            self.assertLess(r["avg_speed_cm_s"], 30.0)
            self.assertGreater(r["path_len_cm"], 45.0)

    def test_overhead_corridor_rectification_and_lateral_drift(self):
        # Synthesize an overhead perspective video with known sinusoidal lateral drift & side reflections
        w, h = 540, 960
        src_quad = np.array([[220, 200], [320, 200], [430, 680], [110, 680]], dtype=np.float32)
        rect_w, rect_h = 200, 1200
        dst_rect = np.array([[0, 0], [rect_w - 1, 0], [rect_w - 1, rect_h - 1], [0, rect_h - 1]], dtype=np.float32)
        H_inv = cv2.getPerspectiveTransform(dst_rect, src_quad)

        bg_rect = np.full((rect_h, rect_w, 3), 220, dtype=np.uint8)
        for vy in range(40, rect_h, 30):
            cv2.line(bg_rect, (10, vy), (rect_w - 10, vy), (170, 170, 170), 2)
        bg_persp = cv2.warpPerspective(bg_rect, H_inv, (w, h), borderValue=(200, 200, 200))
        # Draw crisp outer wall edges so auto_detect_corridor_quad or explicit quad sees corridor
        cv2.line(bg_persp, (220, 200), (110, 680), (90, 90, 110), 4)
        cv2.line(bg_persp, (320, 200), (430, 680), (90, 90, 110), 4)

        with tempfile.TemporaryDirectory() as tmpdir:
            vid_path = os.path.join(tmpdir, "test_felulrol.mp4")
            fps = 30.0
            writer = cv2.VideoWriter(vid_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

            # 10 empty bg frames
            for _ in range(10):
                writer.write(bg_persp)

            # 1 crossing from v=80 -> v=1120 over 60 frames (2.0s), lateral sinusoid amplitude 30 px (1.2 cm) + 12 px bias (0.48 cm)
            true_u = []
            for k in range(60):
                frac = k / 59.0
                v_pos = 80.0 + frac * 1040.0
                u_pos = 100.0 + 12.0 + 30.0 * np.sin(2.0 * np.pi * frac)
                true_u.append(u_pos)
                fr_rect = bg_rect.copy()
                # Real mouse
                cv2.ellipse(fr_rect, (int(round(u_pos)), int(round(v_pos))), (14, 28), 0, 0, 360, (25, 25, 25), -1)
                # Mirror reflections near left/right walls (should be masked out!)
                cv2.ellipse(fr_rect, (8, int(round(v_pos))), (6, 24), 0, 0, 360, (35, 35, 35), -1)
                cv2.ellipse(fr_rect, (rect_w - 8, int(round(v_pos))), (6, 24), 0, 0, 360, (35, 35, 35), -1)
                fr_persp = cv2.warpPerspective(fr_rect, H_inv, (w, h), borderValue=(200, 200, 200))
                writer.write(fr_persp)

            for _ in range(10):
                writer.write(bg_persp)
            writer.release()

            analyzer = mce.OverheadCorridorAnalyzer(corridor_length_cm=60.0, corridor_width_cm=8.0)
            res = analyzer.analyze_overhead_video(vid_path, subject_id="test_ov", stride=1, quad=src_quad)
            self.assertEqual(len(res["runs"]), 1)
            run = res["runs"][0]
            self.assertAlmostEqual(run["lateral_bias_cm"], 12.0 / 25.0, delta=0.15)
            expected_sd = float(np.std((np.array(true_u) - 100.0) / 25.0))
            self.assertAlmostEqual(run["lateral_drift_sd_cm"], expected_sd, delta=0.18)
            self.assertGreater(run["avg_speed_cm_s"], 20.0)

    def test_mousetracker_moving_camera_profile_roundtrip(self):
        try:
            root = tk.Tk()
            root.withdraw()
        except tk.TclError:
            self.skipTest("No display available for Tk")
        try:
            app = gui.PerVideoIDTrackerGUI(root)
            self.assertFalse(app.var_moving_camera.get())
            self.assertEqual(app.var_ladder_model_path.get(), "")
            app.var_moving_camera.set(True)
            app.var_ladder_model_path.set("/tmp/custom_ladder_model.json")
            prof = app._build_profile_dict()
            self.assertTrue(prof["moving_camera"])
            self.assertEqual(prof["ladder_model_path"], "/tmp/custom_ladder_model.json")
            app.var_moving_camera.set(False)
            app.var_ladder_model_path.set("")
            app._apply_profile_dict(prof)
            self.assertTrue(app.var_moving_camera.get())
            self.assertEqual(app.var_ladder_model_path.get(), "/tmp/custom_ladder_model.json")
        finally:
            app.hybrid_locator.stop()
            root.destroy()

    def test_dynamic_ladder_curve_tracks_bent_ladder(self):
        h, w = 540, 720
        gray = np.full((h, w), 220, dtype=np.uint8)
        half_w = 0.5 * w
        # Synthetic curved ladder y = 28 * x_n^2 + 300
        for x in range(20, w - 20, 26):
            xn = (x - half_w) / half_w
            ymid = int(round(28.0 * (xn * xn) + 300.0))
            cv2.line(gray, (x, ymid - 12), (x + 6, ymid + 12), 40, 3)

        est = mce.DynamicLadderLineEstimator(h, w)
        est.update(gray)
        for x_chk in (80.0, 360.0, 640.0):
            xn = (x_chk - half_w) / half_w
            expected_bot = 28.0 * (xn * xn) + 300.0 + 12.0
            self.assertLess(abs(est.rail_y_at(x_chk) - expected_bot), 8.0)

    def test_detect_vertical_red_line_and_rejects_cardboard(self):
        h, w = 540, 720
        # 1. White wall + narrow vertical red marker line at x=420
        img_red = np.full((h, w, 3), 225, dtype=np.uint8)
        cv2.line(img_red, (420, int(h * 0.12)), (420, int(h * 0.58)), (35, 35, 220), 4)
        hit = mce.detect_vertical_red_line(img_red)
        self.assertIsNotNone(hit)
        self.assertAlmostEqual(hit[0], 420, delta=4)

        # 2. White wall + wide brown/tan cardboard tube (BGR ~ 90, 120, 145)
        img_cardboard = np.full((h, w, 3), 225, dtype=np.uint8)
        cv2.rectangle(img_cardboard, (100, int(h * 0.12)), (280, int(h * 0.60)), (90, 120, 145), -1)
        self.assertIsNone(mce.detect_vertical_red_line(img_cardboard))

    def test_segment_and_score_runs_trims_to_red_start_and_finish_gates(self):
        fps = 25.0
        stride = 2
        dt = stride / fps
        records = []
        t = 0.0
        start_red_wx = 500.0
        finish_red_wx = 2900.0  # 2400 px -> 60 cm => 40 px/cm

        # 4.0s stationary start-box waiting before crossing start_red_wx
        for _ in range(int(round(4.0 / dt))):
            records.append({
                "sec": t, "cam_x": -350.0, "cam_y": 0.0, "rel_y": -20.0,
                "det": {"center": (700.0, 480.0), "bbox": (620, 420, 160, 110)},
                "dip": None, "pitch_px": 40.0, "red_x": int(start_red_wx - (-350.0)),
            })
            t += dt

        # 5.0s crossing from 500 -> 2900 px (~12 cm/s)
        n_cross = int(round(5.0 / dt))
        for k in range(n_cross):
            wx = start_red_wx + (finish_red_wx - start_red_wx) * (k / max(1, n_cross - 1))
            cam_x = wx - 700.0
            rx = None
            if abs(wx - start_red_wx) < 400.0:
                rx = int(round(start_red_wx - cam_x))
            elif abs(wx - finish_red_wx) < 400.0:
                rx = int(round(finish_red_wx - cam_x))
            records.append({
                "sec": t, "cam_x": cam_x, "cam_y": 0.0, "rel_y": -20.0,
                "det": {"center": (700.0, 480.0), "bbox": (620, 420, 160, 110)},
                "dip": None, "pitch_px": 40.0, "red_x": rx,
            })
            t += dt

        # 6.0s goal-box waiting past finish_red_wx + a false dip inside goal box
        for g_idx in range(int(round(6.0 / dt))):
            dip = (
                {"x": 850, "y": 560, "sec": t, "dip_depth": 30.0, "dlc_code": "PAW", "dlc_subcode": "FOREPAW", "valid": True, "save_crop": True}
                if g_idx == 10 else None
            )
            records.append({
                "sec": t, "cam_x": 2300.0, "cam_y": 0.0, "rel_y": -20.0,
                "det": {"center": (700.0, 480.0), "bbox": (620, 420, 160, 110)},
                "dip": dip, "pitch_px": 40.0, "red_x": int(round(finish_red_wx - 2300.0)),
            })
            t += dt

        res = mce.segment_and_score_runs(
            records, fps=fps, gate_dist_cm=60.0, target_runs=3, lock_lr=True, stride=stride
        )
        self.assertEqual(len(res["runs"]), 1)
        run = res["runs"][0]
        self.assertEqual(run["gate_source"], "RED_START+FINISH")
        # Transit time should match the ~5.0s red-to-red crossing, NOT 15.0s!
        self.assertAlmostEqual(run["transit_time"], 5.0, delta=0.6)
        self.assertAlmostEqual(run["avg_speed_cm_s"], 12.0, delta=2.0)
        # Post-finish goal-box dip must be excluded
        self.assertEqual(len(run["dips"]), 0)

    def test_cylindrical_panorama_builder_stitches_clean_bg_and_eliminates_drift(self):
        rng = np.random.default_rng(7)
        world_w, world_h = 1800, 540
        fw, fh = 720, 540
        world = np.full((world_h, world_w, 3), 215, dtype=np.uint8)
        for _ in range(220):
            rx = int(rng.integers(20, world_w - 60))
            ry = int(rng.integers(40, world_h - 60))
            rw = int(rng.integers(14, 42))
            rh = int(rng.integers(12, 34))
            col = int(rng.integers(110, 175))
            cv2.rectangle(world, (rx, ry), (rx + rw, ry + rh), (col, col, col), -1)
        for x in range(60, world_w - 60, 26):
            cv2.line(world, (x, 285), (x + 8, 315), (45, 45, 45), 3)

        builder = mce.CylindricalPanoramaBuilder(fh, fw, focal_px=900.0, ps=0.5)
        positions_05 = []
        # Sweep camera forward then rewind back to origin (tests loop-closure + clean mouse removal)
        cam_xs = list(range(0, 720, 45)) + list(range(720, -1, -45))
        for step_i, cx in enumerate(cam_xs):
            fr = world[:, cx : cx + fw].copy()
            # Draw moving dark mouse that walks differently from camera
            mx_local = 220 + ((step_i * 31) % 240)
            my_local = 240
            cv2.ellipse(fr, (mx_local + 55, my_local + 30), (55, 28), 0, 0, 360, (20, 20, 20), -1)
            cyl = builder.warp_frame_1x(fr)
            px_s, py_s = builder.localize_and_add(cyl, mouse_bbox_1x=(mx_local, my_local, 110, 60))
            positions_05.append((px_s, py_s))

        # Rewind back to start must return near x=0 (loop closed)
        self.assertLess(abs(positions_05[-1][0] - positions_05[0][0]), 6.0)
        pano_info = builder.build_panorama(positions_05)
        self.assertGreater(pano_info["pw_s"], 540)
        # Recovered rail curve should track y ≈ 315 px (1x) -> 157.5 px - min_y_s (0.5x canvas)
        mid_u = pano_info["pw_s"] // 2
        expected_y_s = 157.5 - float(pano_info["min_y_s"])
        self.assertLess(abs(float(pano_info["rail_y_s"][mid_u]) - expected_y_s), 10.0)

    def test_panorama_bg_dip_detects_subtle_paw_slip_and_ignores_static_dark_object(self):
        fw, fh = 400, 300
        bg_bgr = np.full((fh, fw, 3), 215, dtype=np.uint8)
        # Static dark cardboard tube mouth below the rail that must NOT trigger a dip
        cv2.circle(bg_bgr, (200, 245), 24, (30, 30, 30), -1)
        for rx in range(20, fw - 20, 24):
            cv2.line(bg_bgr, (rx, 155), (rx + 6, 178), (60, 60, 60), 2)
        bg_gray = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2GRAY)
        bg_valid = np.full((fh, fw), 255, dtype=np.uint8)

        # Mouse above rail (y=105..178) WITHOUT slipping (static dark circle stays unchanged in frame)
        fr_clean = bg_bgr.copy()
        cv2.ellipse(fr_clean, (200, 145), (52, 26), 0, 0, 360, (35, 35, 35), -1)
        det = {
            "bbox": (145, 118, 110, 62),
            "center": (200.0, 149.0),
            "conf": 0.9,
            "move_dir": 1.0,
            "keypoints": {
                "nose_pt": (248, 145), "nose_pt_conf": 0.9,
                "fore_paw_pt": (215, 176), "fore_paw_pt_conf": 0.8,
                "hind_paw_pt": (175, 176), "hind_paw_pt_conf": 0.8,
                "hip_pt": (172, 145), "hip_pt_conf": 0.9,
                "shoulder_pt": (218, 145), "shoulder_pt_conf": 0.9,
                "tail_base": (150, 150), "tail_base_conf": 0.8,
            },
        }
        rail_fn = lambda _x: 178.0
        ok_clean, *_ = mce.detect_panorama_bg_dip(
            fr_clean, cv2.cvtColor(fr_clean, cv2.COLOR_BGR2GRAY),
            bg_bgr, bg_gray, bg_valid, (0, 0), det, rail_fn,
            fault_offset_px=5.0, min_depth_px=8.0,
        )
        self.assertFalse(ok_clean)

        # Subtle real paw slip dipping 14 px below fault_y (183 + 14 = 197) with bridge across rung
        fr_slip = fr_clean.copy()
        cv2.line(fr_slip, (215, 172), (215, 198), (45, 45, 45), 6)
        ok_slip, dx_s, dy_s, _asp, depth_s, meta_s = mce.detect_panorama_bg_dip(
            fr_slip, cv2.cvtColor(fr_slip, cv2.COLOR_BGR2GRAY),
            bg_bgr, bg_gray, bg_valid, (0, 0), det, rail_fn,
            fault_offset_px=5.0, min_depth_px=8.0,
        )
        self.assertTrue(ok_slip)
        self.assertEqual(meta_s["dlc_code"], "PAW")
        self.assertGreaterEqual(depth_s, 10.0)

    def _linear_ladder_reg(self, flipped=False):
        # Synthetic registration: x_mm = (u_s - 100) / 0.8 (small-angle cylinder ~ linear)
        return {
            "valid": True, "flipped": flipped, "length_mm": 530.0,
            "u_c_s": 100.0, "focal_s": 1.0e6, "alpha": 0.8e-6, "beta": 0.0,
            "start_gate_x_mm": 0.0, "end_gate_x_mm": 529.8, "rungs": [],
        }

    def _gate_records(self, nose_mm_fn, secs, frame_w=1440):
        recs = []
        for i, t in enumerate(secs):
            nose_mm = nose_mm_fn(t)
            u_nose = 100.0 + 0.8 * nose_mm
            ox_s = u_nose - 0.5 * 900.0  # nose sits at frame x = 900
            det = {"bbox": (700, 400, 200, 80), "center": (800, 440),
                   "keypoints": {"nose_pt": (900, 430), "nose_pt_conf": 0.9}}
            recs.append({"frame_idx": 2 * i, "sec": float(t), "ox_s": ox_s, "det": det})
        return recs

    def test_ladder_gate_timing_uses_nose_crossings_with_interpolation(self):
        reg = self._linear_ladder_reg()
        secs = np.arange(0.0, 20.0, 0.08)

        def nose(t):
            # waits in the start box, pokes out and back once, then crosses 0 -> 529.8 mm at 50 mm/s
            if t < 2.0:
                return -40.0
            if t < 2.5:
                return 10.0          # brief poke past the start line
            if t < 4.0:
                return -20.0         # retreats
            return -20.0 + 50.0 * (t - 4.0)

        recs = self._gate_records(nose, secs)
        run = {"start_time": 3.0, "end_time": 15.0}
        gt = mce.compute_ladder_gate_timing(recs, reg, run)
        self.assertIsNotNone(gt)
        # last start-line crossing before the goal: -20 + 50 (t-4) = 0 -> t = 4.4 s
        self.assertAlmostEqual(gt["start_time"], 4.4, delta=0.05)
        # goal: -20 + 50 (t-4) = 529.8 -> t = 14.996 s
        self.assertAlmostEqual(gt["end_time"], 14.996, delta=0.05)
        self.assertTrue(gt["timing_source"].startswith("LADDER_NOSE_START+NOSE_GOAL"))
        self.assertLess(gt["start_gate_wx"], gt["finish_gate_wx"])

    def test_ladder_gate_timing_handles_flipped_registration_and_invalid_reg(self):
        reg = self._linear_ladder_reg(flipped=True)
        secs = np.arange(0.0, 16.0, 0.08)
        # flipped: physical mm decreases while the mouse moves +x in the panorama
        recs = self._gate_records(lambda t: 0.0, secs)
        # place the nose on the flipped panorama: ox_s from x_eff = 530 - x_mm
        for r, t in zip(recs, secs, strict=False):
            x_mm = 549.8 - 50.0 * t + 0.2
            x_eff = 530.0 - x_mm
            r["ox_s"] = 100.0 + 0.8 * x_eff - 0.5 * 900.0
        gt = mce.compute_ladder_gate_timing(recs, reg, {"start_time": 1.0, "end_time": 12.0})
        self.assertIsNotNone(gt)
        self.assertEqual(gt["direction_mm"], "-")
        # starts at x=529.8 mm (t = 0.4 s) and reaches x=0 mm (t = 11.0 s)
        self.assertAlmostEqual(gt["start_time"], 0.4, delta=0.06)
        self.assertAlmostEqual(gt["end_time"], 11.0, delta=0.06)
        self.assertIsNone(mce.compute_ladder_gate_timing(recs, {"valid": False}, {"start_time": 1.0, "end_time": 12.0}))

    def test_fault_timestamp_csv_has_start_goal_and_every_fault(self):
        runs = [{
            "run_num": 1, "start_time": 4.4, "end_time": 15.0, "timing_source": "LADDER_NOSE_START+NOSE_GOAL",
            "dips": [
                {"fault_num": 1, "sec": 6.1, "dlc_code": "PAW", "dlc_subcode": "HINDPAW", "dlc_part": "HÁTSÓ LÁB",
                 "rung_id": 7, "x_mm": 91.2, "dist_to_rung_mm": 3.1, "dip_depth": 18.0},
                {"fault_num": 2, "sec": 9.25, "dlc_code": "PAW", "dlc_subcode": "FOREPAW", "dlc_part": "MELLSŐ LÁB",
                 "rung_id": 14, "x_mm": 240.0, "dist_to_rung_mm": -5.0, "dip_depth": 22.0},
            ],
        }]
        with tempfile.TemporaryDirectory() as tmp:
            p = mce.write_moving_fault_timestamps_csv(runs, os.path.join(tmp, "h.csv"), "10", "10.MTS")
            with open(p, encoding="utf-8-sig") as fh:
                rows = [ln.rstrip("\\n").split(";") for ln in fh]
        self.assertEqual(rows[0][3], "Esemeny")
        kinds = [r[3] for r in rows[1:]]
        self.assertEqual(kinds, ["START", "HIBA", "HIBA", "CEL"])
        self.assertEqual(rows[2][7], "6.100")
        self.assertEqual(rows[2][8], "1.700")
        self.assertEqual(rows[3][9], "14")
        self.assertEqual(rows[4][8], "10.600")

    def test_ladder_gate_timing_reports_detection_gap_around_crossing(self):
        reg = self._linear_ladder_reg()
        secs = np.arange(0.0, 16.0, 0.08)
        recs = self._gate_records(lambda t: -60.0 + 50.0 * t, secs)
        # mouse hidden at the start-box exit between 0.4 s and 2.0 s (nose crosses 0 mm at 1.2 s)
        for r in recs:
            if 0.4 < r["sec"] < 2.0:
                r["det"] = None
        gt = mce.compute_ladder_gate_timing(recs, reg, {"start_time": 2.0, "end_time": 12.0})
        self.assertIsNotNone(gt)
        self.assertAlmostEqual(gt["start_time"], 1.2, delta=0.05)
        self.assertGreater(gt["start_bracket_s"], 1.0)
        self.assertLess(gt["finish_bracket_s"], 0.1)

    def test_run_metrics_are_recomputed_on_the_nose_gate_window(self):
        reg = self._linear_ladder_reg()
        px_per_cm = 30.0
        recs = []
        for i, t in enumerate(np.arange(0.0, 20.0, 0.08)):
            x_mm = -100.0 + 50.0 * t if t < 12.0 else 500.0  # walks, then sits at the goal box
            u_s = 100.0 + 0.8 * x_mm
            recs.append({"frame_idx": 2 * i, "sec": float(t), "ox_s": u_s - 0.5 * 800.0, "oy_s": 200.0,
                         "det": {"center": (800.0, 440.0), "bbox": (700, 400, 200, 80)}})
        run = {"start_time": 2.0, "end_time": 12.6, "freezes": [], "micro_hesitations": []}
        ok = mce._recompute_run_metrics_in_gate_window(run, recs, reg, px_per_cm, 2, 0.5, 4000, 1200)
        self.assertTrue(ok)
        # body centre covers 0 -> 500 mm inside the window: ~50 cm, never the whole 20 s session
        self.assertAlmostEqual(run["path_len_cm"], 50.0, delta=2.5)
        self.assertAlmostEqual(sum(run["zone_times"]), 10.6, delta=0.1)
        self.assertTrue(all(2.0 - 1e-6 <= p[2] <= 12.6 + 1e-6 for p in run["trajectory"]))
        self.assertEqual(run["metrics_window"], "LADDER_GATES")

if __name__ == "__main__":
    unittest.main()


class TestTrajectoryExtent(unittest.TestCase):
    def test_extent_and_direction(self):
        import moving_camera_engine as mce
        recs = []
        for i in range(60):
            x = 100.0 + 20.0 * i  # frame-x of the bbox, pano offset 0
            det = {"bbox": (x, 0.0, 40.0, 20.0), "center": (x + 20.0, 10.0), "keypoints": {}}
            recs.append({"sec": i * 0.1, "ox_s": 0.0, "det": det})
        run = {"start_time": 0.5, "end_time": 5.5}
        lo, hi, d = mce.estimate_nose_trajectory_extent_u_s(recs, [run])
        self.assertEqual(d, 1.0)
        self.assertLess(lo, hi)
        self.assertAlmostEqual(lo, 0.5 * (140.0 + 0.03 * 59 * 20.0), delta=3.0)
        rev = [dict(r, sec=6.0 - r["sec"]) for r in recs]
        rev.sort(key=lambda r: r["sec"])
        _lo2, _hi2, d2 = mce.estimate_nose_trajectory_extent_u_s(rev, [{"start_time": 0.5, "end_time": 5.5}])
        self.assertEqual(d2, -1.0)
        self.assertIsNone(mce.estimate_nose_trajectory_extent_u_s([], [run]))
