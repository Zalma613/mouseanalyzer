"""The analysis session (MouseTracker.PerVideoIDTrackerApp) must work without tkinter or a display."""
import ast
import os
import subprocess
import sys
import tempfile
import unittest
import unittest.mock

import MouseTracker as mt

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

try:
    import MouseTrackerGUI as gui
except ImportError:  # no tkinter on this machine
    gui = None

UI_HOOKS = (
    "_bool_var", "_str_var", "_init_window", "_init_ui", "_post_ui", "log", "update_row_status", "increment_progress",
    "reset_ui", "_set_queue_controls_state", "_refresh_kpi_cards", "_sync_mode_buttons", "toggle_language",
    "open_review_window", "open_hotpad_review_window", "_ui_add_video_row",
)


def make_session():
    with unittest.mock.patch.object(mt.ParallelYoloOpenCVEngine, "_init_yolo", return_value=None):
        return mt.PerVideoIDTrackerApp()


class TestEngineNeedsNoTk(unittest.TestCase):
    def test_engine_imports_with_tkinter_blocked(self):
        code = (
            "import sys; sys.modules['tkinter'] = None; sys.path.insert(0, sys.argv[1]);"
            "import MouseTracker as mt; app_cls = mt.PerVideoIDTrackerApp;"
            "assert 'tkinter.ttk' not in sys.modules and not hasattr(mt, 'tk')"
        )
        res = subprocess.run([sys.executable, "-I", "-c", code, REPO_DIR], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr[-800:])

    def test_engine_source_has_no_widget_code(self):
        with open(os.path.join(REPO_DIR, "MouseTracker.py"), encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                self.assertNotIn("tkinter", [a.name.split(".")[0] for a in node.names])
            if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "tkinter":
                self.assertEqual([a.name for a in node.names], ["TclError"])
            if isinstance(node, ast.Name):
                self.assertNotIn(node.id, ("tk", "ttk", "messagebox", "filedialog", "scrolledtext"))
            if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load) and isinstance(node.value, ast.Name) and node.value.id == "self":
                self.assertNotEqual(node.attr, "root")

    def test_gui_overrides_every_ui_hook(self):
        if gui is None:
            self.skipTest("tkinter is not installed")
        for name in UI_HOOKS:
            self.assertIn(name, vars(gui.PerVideoIDTrackerGUI), name)


class TestHeadlessSession(unittest.TestCase):
    def test_modes_stay_mutually_exclusive(self):
        app = make_session()
        app.var_moving_camera.set(True)
        self.assertTrue(app.var_moving_camera.get())
        self.assertFalse(app.var_hotpad_mode.get())
        app.var_hotpad_mode.set(True)
        self.assertTrue(app.var_hotpad_mode.get())
        self.assertFalse(app.var_moving_camera.get())
        app.set_analysis_mode("fixed")
        self.assertEqual(app._active_mode_key(), "fixed")
        app.set_analysis_mode("moving")
        self.assertEqual(app._active_mode_key(), "moving")

    def test_variable_types_match_tkinter(self):
        app = make_session()
        self.assertIs(app.var_use_kalman.get(), True)
        self.assertEqual(app.var_stride.get(), "1")
        app.var_stride.set(3)
        self.assertEqual(app.var_stride.get(), "3")

    def test_queue_and_progress_without_widgets(self):
        app = make_session()
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for name in ("a1.mp4", "a2.mp4"):
                p = os.path.join(tmp, name)
                open(p, "wb").close()
                paths.append(p)
            self.assertEqual(app._append_video_list(paths), 2)
            self.assertEqual([v["id"] for v in app.video_data], ["a1", "a2"])
            app.update_row_status(app.video_data[0]["uid"], "Done")
            self.assertEqual(app.video_data[0]["status"], "Done")
            app.increment_progress(2)
            app.increment_progress(2)
            self.assertEqual(app.completed_videos, 2)
            app.log("headless log line")  # must not raise

    def test_profile_roundtrip_without_widgets(self):
        app = make_session()
        app.var_moving_camera.set(True)
        app.var_ladder_model_path.set("/tmp/custom_ladder_model.json")
        profile = app._build_profile_dict()
        other = make_session()
        other.var_moving_camera.set(False)
        other._apply_profile_dict(profile)
        self.assertTrue(other.var_moving_camera.get())
        self.assertEqual(other.var_ladder_model_path.get(), "/tmp/custom_ladder_model.json")

    def test_toggle_language_and_post_ui(self):
        app = make_session()
        self.assertEqual(app.lang, "hu")
        app.toggle_language()
        self.assertEqual(app.lang, "en")
        called = []
        app._post_ui(lambda: called.append(1))  # there is no GUI thread: the callback is dropped
        self.assertEqual(called, [])


if __name__ == "__main__":
    unittest.main()
