import csv
import os
import tempfile
import unittest

import moving_camera_engine as mce


class DipConfidenceTests(unittest.TestCase):
    def test_clear_fault_scores_higher_than_doubtful_one(self):
        clear = {"dip_depth": 22.0, "paw_skin_score": 12.0, "rel_pos_norm": 0.6, "dlc_subcode": "FOREPAW"}
        doubtful = {"dip_depth": 7.0, "paw_skin_score": 1.0, "rel_pos_norm": 0.95, "dlc_subcode": "FOREPAW"}
        self.assertGreater(mce.dip_confidence(clear), 0.95)
        self.assertLess(mce.dip_confidence(doubtful), 0.3)

    def test_missing_signs_are_neutral_and_values_stay_in_range(self):
        self.assertEqual(mce.dip_confidence({}), 0.5)
        self.assertEqual(mce.dip_confidence({"dip_depth": float("nan")}), 0.5)
        for depth in (-5, 0, 100):
            self.assertTrue(0.0 <= mce.dip_confidence({"dip_depth": depth, "paw_skin_score": 99}) <= 1.0)

    def test_fault_csv_has_confidence_column_only_on_faults(self):
        run = {"run_num": 1, "start_time": 1.0, "end_time": 9.0, "timing_source": "t",
               "dips": [{"sec": 3.0, "fault_num": 1, "dlc_subcode": "FOREPAW", "dip_depth": 20.0, "paw_skin_score": 12.0,
                         "rel_pos_norm": 0.6}]}
        with tempfile.TemporaryDirectory() as tmp:
            out = mce.write_moving_fault_timestamps_csv([run], os.path.join(tmp, "x_letra_hibak.csv"), "A1", "v.mp4")
            with open(out, encoding="utf-8-sig", newline="") as fh:
                rows = list(csv.DictReader(fh, delimiter=";"))
        self.assertEqual([r["Esemeny"] for r in rows], ["START", "HIBA", "CEL"])
        self.assertEqual(rows[0]["Megbizhatosag"], "")
        self.assertGreater(float(rows[1]["Megbizhatosag"]), 0.9)


if __name__ == "__main__":
    unittest.main()
