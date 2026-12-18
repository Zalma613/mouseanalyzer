"""Pixel thresholds follow the video's scale (px/cm), and stay as they were at the reference scale."""

from __future__ import annotations

import unittest

import MouseTracker as mt


class TestPxScale(unittest.TestCase):
    def test_reference_scale_changes_nothing(self) -> None:
        self.assertEqual(mt.px_scale(mt.REF_PX_PER_CM), 1.0)

    def test_scales_with_the_resolution(self) -> None:
        self.assertAlmostEqual(mt.px_scale(40.0), 2.0)  # twice the pixels per cm: lengths x2, areas x4
        self.assertAlmostEqual(mt.px_scale(10.0), 0.5)

    def test_bad_scale_is_ignored_or_limited(self) -> None:
        for bad in (None, "x", 0, -3, float("nan")):
            self.assertEqual(mt.px_scale(bad), 1.0)
        self.assertEqual(mt.px_scale(1000.0), 4.0)
        self.assertEqual(mt.px_scale(0.5), 0.25)

    def test_the_same_physical_mouse_passes_the_area_gate_at_any_scale(self) -> None:
        mouse_cm2 = 9.0  # a mouse body seen from the side: ~9 cm2
        for ppc in (10.0, 20.0, 40.0):
            area_px = mouse_cm2 * ppc * ppc
            self.assertGreaterEqual(area_px, 1800 * mt.px_scale(ppc) ** 2, ppc)
            self.assertLess(area_px, 54000 * mt.px_scale(ppc) ** 2, ppc)


if __name__ == "__main__":
    unittest.main()
