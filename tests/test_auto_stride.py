import unittest

import MouseTracker as mt
import hotpad_engine as hpe


class AutoStrideTest(unittest.TestCase):
    def test_time_based(self):
        for fn in (mt.auto_stride, hpe.auto_stride):
            self.assertEqual(fn(24), 1)
            self.assertEqual(fn(30), 1)
            self.assertEqual(fn(60), 1)
            self.assertEqual(fn(120), 2)
            self.assertEqual(fn(240), 4)

    def test_bad_fps(self):
        for fn in (mt.auto_stride, hpe.auto_stride):
            for bad in (None, 0, -5, float("nan"), "x"):
                self.assertEqual(fn(bad), 1)


if __name__ == "__main__":
    unittest.main()
