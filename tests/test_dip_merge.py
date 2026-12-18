"""Dip detections merge into one event only when they belong to the same limb."""

from __future__ import annotations

import unittest

import moving_camera_engine as mce
import MouseTracker as mt


def dip(sec: float, sub: str, x: float = 500.0, depth: float = 20.0) -> dict:
    return {"sec": sec, "x": x, "world_x": x, "dip_depth": depth, "paw_skin_score": 0.0,
            "dlc_code": "PAW", "dlc_subcode": sub}


class TestLimbSeparateMerge(unittest.TestCase):
    def test_fore_and_hind_paw_at_one_rung_are_two_events(self) -> None:
        out = mce._merge_dips_in_run([dip(10.0, "FOREPAW"), dip(10.6, "HINDPAW")])
        self.assertEqual([d["dlc_subcode"] for d in out], ["FOREPAW", "HINDPAW"])

    def test_same_limb_dips_still_merge(self) -> None:
        out = mce._merge_dips_in_run([dip(10.0, "HINDPAW", depth=15.0), dip(10.1, "HINDPAW", depth=25.0)])
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["dip_depth"], 25.0)  # the deeper frame is kept

    def test_interleaved_limbs_keep_both_events(self) -> None:
        out = mce._merge_dips_in_run([dip(10.0, "FOREPAW"), dip(10.1, "HINDPAW"), dip(10.2, "FOREPAW", depth=30.0)])
        self.assertEqual(len(out), 2)
        self.assertEqual(sorted(d["dlc_subcode"] for d in out), ["FOREPAW", "HINDPAW"])
        self.assertEqual(next(d for d in out if d["dlc_subcode"] == "FOREPAW")["dip_depth"], 30.0)

    def test_static_camera_rule_is_per_limb(self) -> None:
        self.assertEqual(mt.dip_limb_key({"dlc_subcode": "FOREPAW", "dlc_code": "PAW"}), "FOREPAW")
        self.assertEqual(mt.dip_limb_key({"dlc_code": "NOSE"}), "NOSE")
        # same rung, 0.6 s apart: the same limb merges (cooldown / distance rule), the caller never offers another limb
        self.assertTrue(mt.dip_merges_into_previous(0.6, 0.6, 5.0, False, 0.5, 30))
        self.assertFalse(mt.dip_merges_into_previous(3.0, 3.0, 5.0, False, 0.5, 30))
        self.assertTrue(mt.dip_merges_into_previous(9.0, 9.0, 900.0, True, 0.5, 30))


if __name__ == "__main__":
    unittest.main()
