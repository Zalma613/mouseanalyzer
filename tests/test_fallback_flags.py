"""Silent fall-backs (calibration, scale, frame rate, statistics method) must show up in the results."""

from __future__ import annotations

import csv
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import moving_camera_engine as mce  # noqa: E402
import stats_engine as se  # noqa: E402


def _runs(n_animals: int = 8) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    rows = []
    for a in range(n_animals):
        for t in ("t0", "t1"):
            for _ in range(3):
                rows.append({"Egyed_ID": f"A{a}", "Ido": t, "G": "X" if a % 2 else "Y", "n": float(rng.poisson(3))})
    return pd.DataFrame(rows)


class TestStatsFallback(unittest.TestCase):
    def test_failed_mixed_model_is_labelled_and_has_its_own_fdr_family(self) -> None:
        runs = _runs()
        metric = {"col": "n", "label": "n", "transform": "none"}
        comp = {"name": "G", "factor": "G", "type": "categorical"}
        with mock.patch.object(se, "_fit_mixed", side_effect=ValueError("singular")):
            res = se.ladder_comparison(runs, metric, comp, ["t0", "t1"])
        self.assertTrue(res.get("visszaeses"))
        self.assertTrue(res["visszaeses_ok"])  # the reason (a missing statsmodels package counts too)
        self.assertTrue(res["modszer"].startswith("VISSZAESÉS"))
        self.assertTrue(np.isfinite(res["p"]))

    def test_working_model_is_not_flagged(self) -> None:
        pytest_skip = importlib_find("statsmodels")
        if not pytest_skip:
            self.skipTest("statsmodels not installed")
        res = se.ladder_comparison(_runs(), {"col": "n", "label": "n", "transform": "none"},
                                   {"name": "G", "factor": "G", "type": "categorical"}, ["t0", "t1"])
        self.assertFalse(res.get("visszaeses", False))


def importlib_find(name: str) -> bool:
    import importlib.util  # noqa: PLC0415

    return importlib.util.find_spec(name) is not None


class TestScaleFallback(unittest.TestCase):
    def test_moving_camera_without_runs_says_it_assumed_the_scale(self) -> None:
        res = mce.segment_and_score_runs([], 30.0)
        self.assertEqual(res["scale_source"], mce.SCALE_SOURCE_FALLBACK)
        self.assertEqual(res["px_per_cm"], 40.0)


class TestCalibrationReport(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="ma_fb_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_report_has_the_source_columns_and_flags_fallbacks(self) -> None:
        import batch_analyze as ba  # noqa: PLC0415

        roi = (0, 0, 100, 100, 10, 90, 135, 24, 132, 62, 0, 0, 0, 0, 0, 1.3333)
        base = {"roi_data": roi, "runs": [], "first_frame_buf": None}
        results = [
            dict(base, video_name="a.mp4", calib_source="auto", scale_source="kapu", fps_source="container"),
            dict(base, video_name="b.mp4", calib_source="elso_video_fallback", scale_source="kapu", fps_source="container"),
            dict(base, video_name="c.mp4", calib_source="mozgo_kamera", scale_source="tartalek_40", fps_source="container"),
            dict(base, video_name="d.mp4", calib_source="auto", scale_source="kapu", fps_source="default_30"),
        ]
        ba.write_calibration_report(results, str(self.tmp))
        with open(os.path.join(self.tmp, "_kalibracio", "kalibracio.csv"), encoding="utf-8-sig", newline="") as fh:
            rows = {r["Video"]: r for r in csv.DictReader(fh, delimiter=";")}
        self.assertEqual(rows["a.mp4"]["Kalibracio_forras"], "auto")
        self.assertEqual(rows["a.mp4"]["Visszaeses"], "nem")
        for name in ("b.mp4", "c.mp4", "d.mp4"):
            self.assertEqual(rows[name]["Visszaeses"], "igen", name)


if __name__ == "__main__":
    unittest.main()
