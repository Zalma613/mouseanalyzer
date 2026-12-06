import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import ladder_geometry as lg  # noqa: E402

SAMPLE_RUNG_X_MM = [
    11.38, 32.01, 42.42, 51.05, 71.78, 92.9, 103.39, 122.18, 142.71, 162.52,
    182.6, 201.46, 221.04, 240.47, 260.36, 269.99, 289.74, 309.65, 328.79, 348.68,
    369.12, 389.22, 398.55, 418.9, 438.74, 458.6, 478.9, 498.8, 519.62, 528.8,
]


def _write_sample_ladder_model(directory: str) -> str:
    """Create a self-contained 30-rung ladder_model.json fixture for CI and local tests."""
    rungs = []
    prev_x = 0.0
    for idx, x_mm in enumerate(SAMPLE_RUNG_X_MM, start=1):
        rungs.append(
            {
                "id": idx,
                "x_mm": x_mm,
                "y_start_mm": 0.0,
                "y_end_mm": 50.0,
                "z_mm": 0.0,
                "gap_from_prev_mm": round(x_mm - prev_x, 2),
            }
        )
        prev_x = x_mm

    payload = {
        "metadata": {
            "name": "Test_Ladder_530mm",
            "date": "2026-12-03T09:31:45+01:00",
            "length_mm": 530.0,
            "width_mm": 50.0,
            "start_gate_x_mm": 0.0,
            "end_gate_x_mm": 529.8,
            "rung_count": len(rungs),
        },
        "rungs": rungs,
    }
    path = os.path.join(directory, "ladder_model.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return path


def _make_synthetic_cyl_panorama(model: lg.LadderModel, flipped: bool, focal_s: float = 950.0):
    """Render a synthetic 0.5x cylindrical panorama with perspective-slanted dark rods + 10mm holes."""
    pw_s, ph_s = 1600, 540
    u_c = 780.0
    u_start = 420.0
    u_end = 1180.0
    L = model.length_mm

    ts = np.tan((u_start - u_c) / focal_s)
    te = np.tan((u_end - u_c) / focal_s)
    alpha = (te - ts) / L

    pano = np.full((ph_s, pw_s, 3), 220, dtype=np.uint8)
    valid = np.full((ph_s, pw_s), 255, dtype=np.uint8)
    xs_u = np.arange(pw_s, dtype=np.float64)
    # Realistic curved rail arch peaking around u_c
    rail_y_s = 300.0 + 40.0 * ((xs_u - u_c) / 700.0) ** 2

    # Draw subtle top/bottom rails
    for x in range(pw_s - 1):
        cv2.line(pano, (x, int(round(rail_y_s[x]))), (x + 1, int(round(rail_y_s[x + 1]))), (150, 150, 155), 2)

    # Draw 3-4 px drilled holes every 10 mm along rail (simulating plexiglass wall holes)
    for x_hole in np.arange(0.0, L + 1.0, 10.0):
        x_eff = (L - x_hole) if flipped else x_hole
        u_h = int(round(u_c + focal_s * np.arctan(alpha * x_eff + ts)))
        if 4 <= u_h < pw_s - 4:
            yh = int(round(rail_y_s[u_h] - 4))
            cv2.circle(pano, (u_h, yh), 2, (110, 110, 115), -1)

    # Draw dark slanted metal rungs only at model.rungs_mm
    for x_rung in model.rungs_mm:
        x_eff = (L - x_rung) if flipped else x_rung
        u_r = u_c + focal_s * np.arctan(alpha * x_eff + ts)
        y_bot = float(np.interp(u_r, xs_u, rail_y_s))
        slant = 0.85 * ((u_c - u_r) / focal_s)
        dy_len = 22.0
        p0 = (int(round(u_r)), int(round(y_bot - 1)))
        p1 = (int(round(u_r + slant * dy_len)), int(round(y_bot - 1 - dy_len)))
        cv2.line(pano, p0, p1, (35, 35, 40), 2, cv2.LINE_AA)

    gray = cv2.cvtColor(pano, cv2.COLOR_BGR2GRAY)
    return pano, gray, valid, rail_y_s, focal_s


class TestLadderGeometry(unittest.TestCase):
    def test_load_ladder_model_fixture(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = _write_sample_ladder_model(tmpdir)
            model = lg.load_ladder_model(model_path)
            self.assertIsNotNone(model)
            self.assertEqual(len(model.rungs_mm), 30)
            self.assertEqual(len(model.empties_mm), 23)
            self.assertAlmostEqual(model.length_mm, 530.0, delta=0.5)

    def test_synthetic_registration_normal_and_flipped(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = _write_sample_ladder_model(tmpdir)
            model = lg.load_ladder_model(model_path)
            self.assertIsNotNone(model)

            for flipped in (False, True):
                pano, gray, valid, rail_y_s, focal_s = _make_synthetic_cyl_panorama(model, flipped=flipped)
                reg = lg.register_ladder_model_to_panorama(gray, valid, rail_y_s, focal_s, model, ps=0.5)
                self.assertTrue(reg["valid"], f"Failed for flipped={flipped}: {reg}")
                self.assertEqual(reg["flipped"], flipped)
                self.assertGreaterEqual(reg["matched_rungs"], 28)
                self.assertGreaterEqual(reg["clean_empties"], 21)
                self.assertLess(reg["median_residual_mm"], 1.0)

                # Verify x_mm <-> u_s round-trip invertibility
                for x_test in (0.0, 123.45, 398.55, 528.8):
                    u_val = lg.x_mm_to_u_s(reg, x_test)
                    x_back = lg.u_s_to_x_mm(reg, u_val)
                    self.assertLess(abs(x_back - x_test), 0.01)

                ortho = lg.build_orthographic_ladder_panorama(pano, valid, rail_y_s, reg, px_per_mm=4.0)
                self.assertEqual(ortho["ortho_bg"].shape[1], int(round((model.length_mm + 130.0) * 4.0)))
                self.assertEqual(ortho["ortho_bg"].shape[0], int(round(160.0 * 4.0)))

    def test_trajectory_prior_and_orientation_preference(self):
        """Gates follow the true rungs when a mouse-trajectory prior is given (both travel directions)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            model = lg.load_ladder_model(_write_sample_ladder_model(tmpdir))
            _pano, gray, valid, rail_y_s, focal_s = _make_synthetic_cyl_panorama(model, flipped=False)
            # synthetic gates at u 420 / 1180 -> nose extent consistent with TRAJ_*_FRAC
            span = (1180.0 - 420.0) / (lg.TRAJ_GOAL_FRAC - lg.TRAJ_START_FRAC)
            lo = 420.0 - lg.TRAJ_START_FRAC * span
            reg = lg.register_ladder_model_to_panorama(
                gray, valid, rail_y_s, focal_s, model, ps=0.5,
                trajectory_u_s=(lo, lo + span), trajectory_dir=1.0, preferred_flipped=False,
            )
            self.assertTrue(reg["valid"], reg)
            self.assertFalse(reg["flipped"])
            self.assertLess(abs(reg["u_start_s"] - 420.0), 4.0)
            self.assertLess(abs(reg["u_end_s"] - 1180.0), 4.0)
            self.assertLess(reg["trajectory_dev"], 0.02)
            self.assertIsNotNone(reg["candidate_margin"])

            # mouse walking toward smaller u: the start box is on the right
            hi = 1180.0 + lg.TRAJ_START_FRAC * span
            reg2 = lg.register_ladder_model_to_panorama(
                gray, valid, rail_y_s, focal_s, model, ps=0.5,
                trajectory_u_s=(hi - span, hi), trajectory_dir=-1.0,
            )
            self.assertTrue(reg2["valid"], reg2)
            self.assertLess(abs(reg2["u_start_s"] - 420.0), 4.0)
            self.assertLess(abs(reg2["u_end_s"] - 1180.0), 4.0)

            # a too short trajectory is ignored (falls back to the free search)
            reg3 = lg.register_ladder_model_to_panorama(
                gray, valid, rail_y_s, focal_s, model, ps=0.5, trajectory_u_s=(600.0, 700.0)
            )
            self.assertTrue(reg3["valid"])
            self.assertNotIn("trajectory_dev", reg3)

    def test_load_ladder_model_video_ancestors_and_bundled_default(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            nested_vid = root / "round1" / "day0" / "mouse10" / "10.MTS"
            nested_vid.parent.mkdir(parents=True, exist_ok=True)
            nested_vid.write_bytes(b"")
            model_path = _write_sample_ladder_model(str(root / "round1"))

            loaded = lg.load_ladder_model(None, video_path=str(nested_vid))
            self.assertIsNotNone(loaded)
            self.assertEqual(Path(loaded.source_path).resolve(), Path(model_path).resolve())

            self.assertIsNone(lg.load_ladder_model(str(root / "does_not_exist.json")))

        bundled_path = Path(lg.__file__).resolve().parent / "assets" / "ladder_model.json"
        self.assertTrue(bundled_path.is_file())
        bundled = lg.load_ladder_model(str(bundled_path))
        self.assertIsNotNone(bundled)
        self.assertEqual(len(bundled.rungs_mm), 30)
        self.assertAlmostEqual(bundled.length_mm, 530.0, delta=0.5)


if __name__ == "__main__":
    unittest.main()
