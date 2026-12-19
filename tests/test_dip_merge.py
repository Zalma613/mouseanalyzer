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
        # two paws down at the same time are far apart (here 300 px), so they stay two events
        out = mce._merge_dips_in_run([dip(10.0, "FOREPAW"), dip(10.1, "HINDPAW", x=800.0), dip(10.2, "FOREPAW", depth=30.0)])
        self.assertEqual(len(out), 2)
        self.assertEqual(sorted(d["dlc_subcode"] for d in out), ["FOREPAW", "HINDPAW"])
        self.assertEqual(next(d for d in out if d["dlc_subcode"] == "FOREPAW")["dip_depth"], 30.0)

    def test_static_camera_rule_is_per_limb(self) -> None:
        self.assertEqual(mt.dip_limb_key({"dlc_subcode": "FOREPAW", "dlc_code": "PAW"}), "FOREPAW")
        self.assertEqual(mt.dip_limb_key({"dlc_code": "NOSE"}), "NOSE")
        # the same limb continues an event only within ~0.3 s (the paw did not come up) or while the dip goes on
        self.assertTrue(mt.dip_merges_into_previous(0.2, 0.2, 5.0, False, 0.5, 30))
        self.assertFalse(mt.dip_merges_into_previous(0.6, 0.6, 5.0, False, 0.5, 30))  # came up and went down again: a new fault
        self.assertTrue(mt.dip_merges_into_previous(9.0, 9.0, 900.0, True, 0.5, 30))
        self.assertTrue(mt.dip_merges_into_previous(0.2, 0.2, 5.0, False, 0.25, 30) and not mt.dip_merges_into_previous(0.27, 0.27, 5.0, False, 0.25, 30))  # never longer than the cooldown

    def test_both_modules_use_the_same_numbers(self) -> None:
        self.assertEqual((mt.SAME_LIMB_MERGE_S, mt.SAME_DIP_DX_REF_PX), (mce.SAME_LIMB_MERGE_S, mce.SAME_DIP_DX_REF_PX))


class TestTwoFaultsAndLabelFlips(unittest.TestCase):
    def test_same_paw_twice_08_s_apart_with_a_lift_between_is_two_events(self) -> None:
        recs = [dip(10.0 + 0.0167 * i, "HINDPAW") for i in range(6)] + [dip(10.8 + 0.0167 * i, "HINDPAW") for i in range(6)]
        out = mce._merge_dips_in_run(recs)
        self.assertEqual(len(out), 2)

    def test_one_continuous_lowering_with_flipping_labels_is_one_event(self) -> None:
        labels = ["FOREPAW", "HINDPAW", "FOREPAW", "FOREPAW", "HINDPAW", "FOREPAW", "FOREPAW", "HINDPAW"]
        recs = [dip(10.0 + 0.0167 * i, lab, x=500.0 + i, depth=10.0 + i) for i, lab in enumerate(labels)]
        out = mce._merge_dips_in_run(recs)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["dlc_subcode"], "FOREPAW")  # the majority, not the label of the deepest frame (the last one)

    def test_vote_helper_majority_and_tie(self) -> None:
        votes: dict = {"HINDPAW": 1}
        self.assertEqual(mt.dip_label_vote(votes, "FOREPAW", "HINDPAW"), "HINDPAW")  # tie keeps the first label
        self.assertEqual(mt.dip_label_vote(votes, "FOREPAW", "HINDPAW"), "FOREPAW")  # now 2 : 1


if __name__ == "__main__":
    unittest.main()
