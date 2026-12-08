import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import split_hotpad_multi as sp  # noqa: E402


class TestSplitHotpadMulti(unittest.TestCase):
    def test_parse_ids(self):
        self.assertEqual(sp.parse_ids("1-5Kezelt"), ([1, 2, 3, 4, 5], "Kezelt"))
        self.assertEqual(sp.parse_ids("1-5Kontroll megegy"), ([1, 2, 3, 4, 5], "Kontroll megegy"))
        self.assertEqual(sp.parse_ids("19,20Kontroll"), ([19, 20], "Kontroll"))
        self.assertEqual(sp.parse_ids("16-17Kontroll"), ([16, 17], "Kontroll"))
        self.assertEqual(sp.parse_ids("9Kezelt elso"), ([9], "Kezelt elso"))
        self.assertEqual(sp.parse_ids("plusz egy allat"), ([], "plusz egy allat"))

    def test_find_trials_and_windows(self):
        ts = np.arange(0, 100, 0.2)
        frac = np.zeros_like(ts)
        for a, b in ((5, 30), (50, 80)):
            frac[(ts >= a) & (ts < b)] = 0.04
        frac[(ts >= 17) & (ts < 18)] = 0.0  # mouse briefly hidden: merged into the same trial
        frac[(ts >= 90) & (ts < 91)] = 0.05  # 1 s hand flicker: ignored
        frac[ts >= 96] = 0.3  # camera stopped by the operator: short burst at the very end
        trials = sp.find_trials(ts, frac)
        self.assertEqual(len(trials), 2)
        self.assertAlmostEqual(trials[0][0], 5.0, delta=0.21)
        self.assertAlmostEqual(trials[1][1], 80.0, delta=0.21)
        wins = sp.cut_windows(trials, 100.0, pad_s=6.0)
        self.assertAlmostEqual(wins[0][0], 0.0, delta=0.3)
        self.assertLessEqual(wins[0][1], 40.0 + 1e-6)
        self.assertGreaterEqual(wins[1][0], 40.0 - 1e-6)
        self.assertAlmostEqual(wins[1][1], 86.0, delta=0.3)


if __name__ == "__main__":
    unittest.main()
