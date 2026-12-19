"""The quality filter leaves a trace: every exclusion and re-classification is on the event and in ``_minosegszures.csv``."""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import batch_analyze as ba  # noqa: E402
import moving_camera_engine as mce  # noqa: E402
import MouseTracker as mt  # noqa: E402


def _result(dips: list[dict]) -> dict:
    roi = [0, 0, 200, 100, 20, 180, 60, 30, 30, 50, 0, 0, 0, 0, 0, 20.0]
    img = np.full((120, 220, 3), 128, np.uint8)
    return {"video_name": "7_1.mp4", "roi_data": roi, "first_frame_buf": mt.encode_frame_compressed(img), "moving_camera": True,
            "runs": [{"run_num": 1, "dips": dips}]}


def _dip(sec: float, buf=None, **kw) -> dict:
    return {"sec": sec, "x": 100, "y": 60, "dip_depth": 12.0, "paw_skin_score": 3.0, "dip_aspect": 1.0, "dlc_code": "PAW",
            "dlc_subcode": "FOREPAW", "frame_buf": buf, "valid": True, **kw}


class TestFilterTrace(unittest.TestCase):
    def test_excluded_and_reclassified_events_are_traced(self) -> None:
        sharp = (np.random.default_rng(0).integers(0, 255, (120, 220, 3))).astype(np.uint8)
        hind_tail = _dip(2.0, mt.encode_frame_compressed(sharp), dlc_code="HIND_TAIL", dlc_subcode="HIND_TAIL", dip_depth=25.0,
                         paw_skin_score=12.0)
        res = _result([_dip(1.0, None), hind_tail])
        with tempfile.TemporaryDirectory() as d:
            ba.quality_filter([res], d)
            rows = list(csv.DictReader((Path(d) / ba.FILTER_REPORT).open(encoding="utf-8-sig"), delimiter=";"))
        dips = res["runs"][0]["dips"]
        self.assertEqual((dips[0]["valid"], dips[0]["filter_action"], dips[0]["filter_reason"]), (False, "kizarva", "üres kép"))
        self.assertEqual(dips[1]["filter_action"], "atsorolva")
        self.assertEqual(dips[1]["dlc_subcode"], "HINDPAW")
        self.assertEqual([r["Muvelet"] for r in rows], ["kizarva", "atsorolva"])
        self.assertEqual(rows[0]["Video"], "7_1.mp4")
        self.assertIn("HIND_TAIL", rows[1]["Tipus_Kod"])

    def test_events_file_keeps_excluded_candidates_as_kizart_rows(self) -> None:
        kept = _dip(2.0, filter_action="atsorolva", filter_reason="FAROK -> HÁTSÓ LÁB", fault_num=1, dlc_part="HÁTSÓ LÁB")
        dropped = _dip(3.0, valid=False, filter_action="kizarva", filter_reason="elmosódott (lap=3.0)")
        runs = [{"run_num": 1, "start_time": 0.0, "end_time": 5.0, "dips": [kept, dropped]}]
        with tempfile.TemporaryDirectory() as d:
            p = mce.write_moving_fault_timestamps_csv(runs, str(Path(d) / "x_letra_hibak.csv"), "7", "7_1.mp4")
            rows = list(csv.DictReader(open(p, encoding="utf-8-sig"), delimiter=";"))
        kinds = [r["Esemeny"] for r in rows]
        self.assertEqual(kinds, ["START", "HIBA", "KIZART", "CEL"])
        self.assertEqual((rows[1]["Szures_Muvelet"], rows[2]["Szures_Muvelet"]), ("atsorolva", "kizarva"))
        self.assertIn("elmosódott", rows[2]["Szures_Ok"])


if __name__ == "__main__":
    unittest.main()
