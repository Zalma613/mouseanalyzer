import unittest

import numpy as np

import MouseTracker as mt
import moving_camera_engine as mce


def _dips(scale):
    """Dip detections of one run (positions in px at `scale` x the 20 px/cm reference)."""
    out = []
    for i, (sec, x, limb) in enumerate([(0.10, 100, "FOREPAW"), (0.15, 104, "FOREPAW"), (0.20, 108, "FOREPAW"),
                                        (1.60, 400, "FOREPAW"), (1.65, 404, "FOREPAW"), (3.50, 700, "HINDPAW")]):
        out.append({"sec": sec, "x": x * scale, "world_x": x * scale, "dlc_code": "PAW", "dlc_subcode": limb,
                    "dip_depth": 10.0 + i, "paw_skin_score": 5.0})
    return out


class ScaleInvarianceTest(unittest.TestCase):
    def test_moving_camera_merge_same_count_at_half_and_double_scale(self):
        counts = []
        for scale in (0.5, 1.0, 2.0):
            m = mce._merge_dips_in_run(_dips(scale), dip_cooldown_sec=0.5, dip_min_dist_px=30, px_per_cm=20.0 * scale)
            counts.append(len(m))
        self.assertEqual(counts, [3, 3, 3])

    def test_exposure_gain(self):
        ref = np.full((20, 20), 110, np.uint8)
        self.assertEqual(mt.exposure_gain(ref), 1.0)
        self.assertEqual(mt.exposure_gain(np.full((5, 5), 118, np.uint8)), 1.0)
        self.assertGreater(mt.exposure_gain(np.full((5, 5), 60, np.uint8)), 1.5)
        self.assertLess(mt.exposure_gain(np.full((5, 5), 220, np.uint8)), 0.7)
        for bad in (None, np.zeros((0, 0), np.uint8), np.zeros((4, 4), np.uint8)):
            self.assertEqual(mt.exposure_gain(bad), 1.0)

    def test_length_scale_factor(self):
        self.assertAlmostEqual(mt.px_scale(40.0), 2.0)
        self.assertAlmostEqual(mt.px_scale(10.0), 0.5)


if __name__ == "__main__":
    unittest.main()
