"""The analysis engine must not need Tkinter; the desktop window lives in mouseanalyzer_app.py."""
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TestEngineWithoutTkinter(unittest.TestCase):
    def _run(self, code):
        # tkinter is made unimportable, as on a server or in a build without Tk
        prog = "import sys; sys.modules['tkinter'] = None; sys.path.insert(0, %r); %s" % (str(ROOT), code)
        return subprocess.run([sys.executable, "-I", "-c", prog], capture_output=True, text=True, timeout=120)

    def test_engine_imports_without_tkinter(self):
        r = self._run("import MouseTracker as mt; assert mt.ParallelYoloOpenCVEngine; "
                      "assert 'tkinter' not in {m for m in sys.modules if sys.modules[m]}")
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_gui_names_load_lazily_and_fail_cleanly_without_tkinter(self):
        r = self._run("import MouseTracker as mt\n"
                      "try:\n    mt.PerVideoIDTrackerApp\nexcept ImportError:\n    print('needs-tk')\n")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("needs-tk", r.stdout)

    def test_unknown_attribute_still_raises(self):
        r = self._run("import MouseTracker as mt\nhasattr(mt, 'no_such_name') and sys.exit(3)")
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_engine_source_has_no_tkinter_import(self):
        for name in ("MouseTracker.py", "hotpad_engine.py", "moving_camera_engine.py", "ladder_geometry.py", "stats_engine.py"):
            src = (ROOT / name).read_text(encoding="utf-8")
            self.assertNotIn("import tkinter", src, name)
            self.assertNotIn("from tkinter", src, name)


if __name__ == "__main__":
    unittest.main()
