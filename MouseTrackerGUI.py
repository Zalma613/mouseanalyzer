#!/usr/bin/env python3
"""MouseAnalyzer desktop GUI (Tk).

The analysis itself lives in ``MouseTracker.py`` (``PerVideoIDTrackerApp``) and needs no display; this module adds the
Tk workstation window on top of it. Start it with ``python MouseTrackerGUI.py`` (or ``python MouseTracker.py``).
"""
import os
import sys
import json
import logging
import subprocess
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk, scrolledtext
import cv2
import numpy as np

import MouseTracker as engine
from MouseTracker import (
    APP_NAME, APP_VERSION, CloudVideoResolver, DLCAddonManager, PerVideoIDTrackerApp, ROIConfig,
    build_curved_fault_from_3pt, close_opencv_windows, decode_frame_compressed, discover_videos_in_folder,
    eval_fault_curve_poly_local, get_optimal_compute_device, get_resource_path, hpe, is_window_open, lg_mod,
    open_video_accelerated, unpack_sample_images,
)

logger = logging.getLogger("MouseTracker.GUI")


# ==============================================================================
# FLICKER-FREE SINGLETON ON-HOVER TOOLTIP MANAGER
# ==============================================================================
class ToolTip:
    _active_tip = None

    def __init__(self, widget, text_func):
        self.widget = widget
        self.text_func = text_func
        self.tip_win = None
        self.after_id = None
        self.last_mouse = (0, 0)

        self.widget.bind("<Enter>", self._on_enter, add="+")
        self.widget.bind("<Motion>", self._on_motion, add="+")
        self.widget.bind("<Leave>", self._on_leave, add="+")
        self.widget.bind("<ButtonPress>", self._on_leave, add="+")
        self.widget.bind("<Destroy>", self._on_leave, add="+")

    def _on_enter(self, event=None):
        if event is not None:
            self.last_mouse = (event.x_root, event.y_root)
        self._cancel()
        self.after_id = self.widget.after(400, self._show)

    def _on_motion(self, event=None):
        if event is not None:
            self.last_mouse = (event.x_root, event.y_root)

    def _on_leave(self, event=None):
        if event is not None and self.tip_win is not None:
            try:
                under = self.widget.winfo_containing(event.x_root, event.y_root)
                if under == self.widget:
                    return
            except (tk.TclError, AttributeError) as e:
                logger.debug("ToolTip check exception: %s", e)
        self._hide()

    def _cancel(self):
        if self.after_id is not None:
            try:
                self.widget.after_cancel(self.after_id)
            except (tk.TclError, AttributeError) as e:
                logger.debug("ToolTip after_cancel exception: %s", e)
            self.after_id = None

    def _show(self):
        self._cancel()
        if not self.widget.winfo_exists():
            return
        try:
            px, py = self.widget.winfo_pointerxy()
            under = self.widget.winfo_containing(px, py)
            if under != self.widget:
                return
        except (tk.TclError, AttributeError):
            px, py = self.last_mouse

        text = self.text_func() if callable(self.text_func) else str(self.text_func)
        if not text:
            return

        if ToolTip._active_tip is not None and ToolTip._active_tip is not self:
            ToolTip._active_tip._hide()
        ToolTip._active_tip = self

        if self.tip_win is not None:
            return

        self.tip_win = tw = tk.Toplevel(self.widget)
        tw.wm_overrideredirect(True)
        try:
            tw.attributes("-topmost", True)
        except tk.TclError as e:
            logger.debug("ToolTip topmost exception: %s", e)

        outer = tk.Frame(tw, bg="#0F4C81", padx=1, pady=1)
        outer.pack()
        lbl = tk.Label(
            outer, text=text, justify="left", bg="#FFFFFF", fg="#0F172A",
            font=("Segoe UI" if sys.platform == "win32" else "SF Pro Text", 9),
            padx=10, pady=6, wraplength=320
        )
        lbl.pack()

        tw.update_idletasks()
        tw_w = tw.winfo_reqwidth()
        tw_h = tw.winfo_reqheight()
        scr_w = tw.winfo_screenwidth()
        scr_h = tw.winfo_screenheight()

        x = min(max(8, px + 14), max(8, scr_w - tw_w - 12))
        y = py + 22
        if y + tw_h > scr_h - 16:
            y = max(8, py - tw_h - 10)

        tw.wm_geometry(f"+{int(x)}+{int(y)}")

    def _hide(self):
        self._cancel()
        if self.tip_win is not None:
            try:
                self.tip_win.destroy()
            except (tk.TclError, AttributeError) as e:
                logger.debug("ToolTip destroy exception: %s", e)
            self.tip_win = None
        if ToolTip._active_tip is self:
            ToolTip._active_tip = None



# ==============================================================================
# OPENCV ZOOM & PAN VIEWPORT HELPER (EVENT-DRIVEN)
# ==============================================================================
class OpenCVZoomPanViewport:
    def __init__(self, img_w, img_h):
        self.img_w = max(1, int(img_w))
        self.img_h = max(1, int(img_h))
        self.zoom = 1.0
        self.cx = self.img_w / 2.0
        self.cy = self.img_h / 2.0
        self.panning = False
        self.pan_start_screen = (0, 0)
        self.pan_start_center = (self.cx, self.cy)
        self.dirty = True

    def reset(self):
        self.zoom = 1.0
        self.cx = self.img_w / 2.0
        self.cy = self.img_h / 2.0
        self.dirty = True

    def get_view_rect(self):
        vw = max(40.0, self.img_w / self.zoom)
        vh = max(30.0, self.img_h / self.zoom)
        x1 = float(np.clip(self.cx - vw / 2.0, 0.0, max(0.0, self.img_w - vw)))
        y1 = float(np.clip(self.cy - vh / 2.0, 0.0, max(0.0, self.img_h - vh)))
        self.cx = x1 + vw / 2.0
        self.cy = y1 + vh / 2.0
        ix1, iy1 = int(round(x1)), int(round(y1))
        ivw = max(1, min(self.img_w - ix1, int(round(vw))))
        ivh = max(1, min(self.img_h - iy1, int(round(vh))))
        return ix1, iy1, ivw, ivh

    def screen_to_image(self, sx, sy):
        vx, vy, vw, vh = self.get_view_rect()
        ix = int(round(vx + (sx / float(self.img_w)) * vw))
        iy = int(round(vy + (sy / float(self.img_h)) * vh))
        return int(np.clip(ix, 0, self.img_w - 1)), int(np.clip(iy, 0, self.img_h - 1))

    def handle_mouse(self, event, x, y, flags):
        if event == cv2.EVENT_MOUSEWHEEL:
            ix, iy = self.screen_to_image(x, y)
            if flags > 0:
                new_zoom = min(8.0, self.zoom * 1.25)
            else:
                new_zoom = max(1.0, self.zoom / 1.25)
            if abs(new_zoom - self.zoom) > 1e-4:
                ratio = self.zoom / new_zoom
                self.cx = ix + (self.cx - ix) * ratio
                self.cy = iy + (self.cy - iy) * ratio
                self.zoom = new_zoom
                self.dirty = True
            return True
        elif event in (cv2.EVENT_RBUTTONDOWN, cv2.EVENT_MBUTTONDOWN):
            self.panning = True
            self.pan_start_screen = (x, y)
            self.pan_start_center = (self.cx, self.cy)
            return True
        elif event == cv2.EVENT_MOUSEMOVE and self.panning:
            _, _, vw, vh = self.get_view_rect()
            dx = (x - self.pan_start_screen[0]) * (vw / float(self.img_w))
            dy = (y - self.pan_start_screen[1]) * (vh / float(self.img_h))
            self.cx = self.pan_start_center[0] - dx
            self.cy = self.pan_start_center[1] - dy
            self.dirty = True
            return True
        elif event in (cv2.EVENT_RBUTTONUP, cv2.EVENT_MBUTTONUP):
            self.panning = False
            return True
        return False

    def render(self, full_img):
        if self.zoom <= 1.01:
            out = full_img.copy()
        else:
            vx, vy, vw, vh = self.get_view_rect()
            crop = full_img[vy:vy + vh, vx:vx + vw]
            out = cv2.resize(crop, (self.img_w, self.img_h), interpolation=cv2.INTER_LINEAR)

        badge = f"Zoom: {self.zoom:.1f}x (Wheel=Zoom, RightDrag=Pan, R=Reset)"
        cv2.rectangle(out, (12, self.img_h - 38), (480, self.img_h - 10), (15, 23, 42), -1)
        cv2.putText(out, badge, (20, self.img_h - 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (16, 185, 129), 1, cv2.LINE_AA)
        return out


def apply_window_icon(root):
    """Applies icon.ico or icon.icns to the Tkinter window and Dock."""
    ico_path = get_resource_path("icon.ico")
    icns_path = get_resource_path("icon.icns")

    if sys.platform == "win32" and os.path.exists(ico_path):
        try:
            root.iconbitmap(default=ico_path)
            return
        except (tk.TclError, OSError) as e:
            logger.debug("Win32 iconbitmap set failed: %s", e)
    elif sys.platform == "darwin" and os.path.exists(icns_path):
        try:
            from AppKit import NSApplication, NSImage
            ns_app = NSApplication.sharedApplication()
            ns_img = NSImage.alloc().initWithContentsOfFile_(icns_path)
            if ns_img:
                ns_app.setApplicationIconImage_(ns_img)
        except (ImportError, AttributeError, OSError) as e:
            logger.debug("macOS NSApplication icon set failed: %s", e)

    # Consolidated cross-platform / fallback PhotoImage icon (Unicode-safe for Windows paths with accents)
    if os.path.exists(ico_path):
        try:
            raw_bytes = np.fromfile(ico_path, dtype=np.uint8)
            img = cv2.imdecode(raw_bytes, cv2.IMREAD_UNCHANGED) if raw_bytes.size > 0 else None
            if img is None and raw_bytes.size > 8:
                png_offset = raw_bytes.tobytes().find(b"\x89PNG\r\n\x1a\n")
                if png_offset >= 0:
                    img = cv2.imdecode(raw_bytes[png_offset:], cv2.IMREAD_UNCHANGED)
            if img is not None:
                ok, buf = cv2.imencode(".png", img)
                if ok:
                    root._app_icon_ref = tk.PhotoImage(data=buf.tobytes())
                    root.iconphoto(True, root._app_icon_ref)
        except (tk.TclError, cv2.error, OSError) as e:
            logger.debug("Fallback PhotoImage icon set failed: %s", e)


# ==============================================================================
# MAIN APPLICATION — PROFESSIONAL SCIENTIFIC WORKSTATION GUI
# ==============================================================================
class PerVideoIDTrackerGUI(PerVideoIDTrackerApp):
    """The Tk workstation: the headless analysis session plus its window."""

    PALETTE = {
        "bg_main": "#EEF2F6",       # Crisp clinical slate background
        "bg_card": "#FFFFFF",       # Pure white instrument panel
        "bg_panel": "#F5F7FA",      # Elevated control / input surface
        "border": "#CBD5E1",        # Subtle structural 1px border
        "text_main": "#0F172A",     # High-contrast primary dark ink
        "text_muted": "#475569",    # Secondary clinical slate text
        "blue": "#0F4C81",          # Medical steel navy
        "blue_hover": "#0B3A63",
        "blue_soft": "#DBEAFE",     # Selection highlight tint
        "cyan": "#0369A1",          # Telemetry clinical blue accent
        "emerald": "#047857",       # Primary execution clinical green
        "emerald_hover": "#065F46",
        "emerald_soft": "#D1FAE5",  # Subtle green selection
        "teal": "#0F766E",          # Secondary action teal
        "teal_hover": "#115E59",
        "danger": "#B91C1C",        # Clinical crimson for Stop/Abort
        "danger_hover": "#991B1B",
        "danger_soft": "#FEE2E2",   # Soft red warning fill
        "amber": "#B45309",         # Warning / alert accent
    }

    def __init__(self, root):
        super().__init__(root)

    # --- hooks the headless engine calls --------------------------------------------------------------
    def _bool_var(self, value):
        return tk.BooleanVar(value=value)

    def _str_var(self, value):
        return tk.StringVar(value=value)

    def _init_window(self):
        self.root.title(self.tr("app_window_title", app_name=APP_NAME, version=APP_VERSION))
        try:
            sw = self.root.winfo_screenwidth()
            sh = self.root.winfo_screenheight()
            init_w = min(1260, max(760, sw - 60))
            init_h = min(830, max(600, sh - 80))
            self.root.geometry(f"{init_w}x{init_h}")
        except tk.TclError:
            self.root.geometry("1260x830")
        self.root.minsize(640, 520)
        self.root.configure(bg=self.PALETTE["bg_main"])

        apply_window_icon(self.root)

        # Responsive layout state tracking (with hysteresis to prevent layout jumping)
        self._resp_after_id = None
        self._last_root_size = (0, 0)
        self._workspace_mode = None      # "split" or "stacked"
        self._kpi_mode = None            # "4col" or "2x2"
        self._toolbar_mode = None        # "1row" or "2row"
        self._param_grid_mode = "2col"   # "2col" or "1col"
        self._subtitle_visible = True
        self._last_tree_w = 0
        self._last_ctrl_wrap = 0

    def _init_ui(self):
        self._setup_styles()
        self._build_ui()

    def _post_ui(self, callback):
        self.root.after(0, callback)

    def _ui_add_video_row(self, uid, fname, video_id, fpath):
        self.tree.insert("", "end", iid=uid, values=(fname, video_id, self.tr("status_waiting"), fpath))



    def toggle_language(self):
        self.lang = "en" if self.lang == "hu" else "hu"
        if hasattr(self, "btn_lang"):
            self.btn_lang.config(text="EN" if self.lang == "en" else "HU")
        self._update_ui_texts()
        self._refresh_kpi_cards()


    def _sync_mode_buttons(self):
        active = self._active_mode_key()
        btn_map = {
            "fixed": getattr(self, "btn_mode_fixed", None),
            "moving": getattr(self, "btn_mode_moving", None),
            "hotpad": getattr(self, "btn_mode_hotpad", None),
        }
        for key, btn in btn_map.items():
            if btn is not None:
                try:
                    btn.configure(style="ModeActive.TButton" if key == active else "ModeIdle.TButton")
                except (tk.TclError, AttributeError):
                    pass
        lbl_desc = getattr(self, "lbl_mode_desc", None)
        if lbl_desc is not None:
            desc_key = {
                "fixed": "mode_fixed_desc",
                "moving": "mode_moving_desc",
                "hotpad": "mode_hotpad_desc",
            }.get(active, "mode_fixed_desc")
            try:
                lbl_desc.config(text=self.tr(desc_key))
            except (tk.TclError, AttributeError):
                pass


    def _setup_styles(self):
        style = ttk.Style()
        if "clam" in style.theme_names():
            style.theme_use("clam")

        font_family = "SF Pro Text" if sys.platform == "darwin" else "Segoe UI"
        self.ui_font = font_family
        self.mono_font = "Menlo" if sys.platform == "darwin" else "Consolas"
        P = self.PALETTE

        style.configure("TFrame", background=P["bg_main"])
        style.configure("Card.TFrame", background=P["bg_card"])
        style.configure("TLabel", background=P["bg_card"], foreground=P["text_main"], font=(font_family, 10))

        style.configure(
            "Dark.TCheckbutton",
            background=P["bg_card"],
            foreground=P["text_main"],
            font=(font_family, 9),
            focuscolor=P["blue"]
        )
        style.map(
            "Dark.TCheckbutton",
            background=[("active", P["bg_card"])],
            foreground=[("active", P["blue"]), ("focus", P["blue"])]
        )

        style.configure(
            "Treeview",
            background="#FFFFFF",
            foreground=P["text_main"],
            rowheight=27,
            fieldbackground="#FFFFFF",
            borderwidth=0,
            font=(font_family, 9)
        )
        style.configure(
            "Treeview.Heading",
            background="#E2E8F0",
            foreground=P["text_main"],
            relief="flat",
            padding=(10, 6),
            font=(font_family, 9, "bold")
        )
        style.map(
            "Treeview",
            background=[("selected", P["blue_soft"])],
            foreground=[("selected", P["blue"])]
        )
        style.map("Treeview.Heading", background=[("active", "#CBD5E1")])

        style.configure(
            "Emerald.Horizontal.TProgressbar",
            troughcolor="#E2E8F0",
            background=P["blue"],
            bordercolor=P["border"],
            lightcolor=P["blue"],
            darkcolor=P["blue"],
            thickness=8
        )

        btn_specs = {
            "Emerald.TButton": (P["emerald"], P["emerald_hover"], "#FFFFFF", (font_family, 10, "bold")),
            "Teal.TButton":    (P["teal"], P["teal_hover"], "#FFFFFF", (font_family, 9, "bold")),
            "Primary.TButton": (P["blue"], P["blue_hover"], "#FFFFFF", (font_family, 9, "bold")),
            "Ghost.TButton":   (P["bg_panel"], "#E2E8F0", P["text_main"], (font_family, 9)),
            "Danger.TButton":  (P["danger"], P["danger_hover"], "#FFFFFF", (font_family, 9, "bold")),
            "SoftRed.TButton": (P["danger_soft"], "#FECACA", P["danger"], (font_family, 9, "bold")),
            "ModeActive.TButton": (P["blue"], P["blue_hover"], "#FFFFFF", (font_family, 10, "bold")),
            "ModeIdle.TButton": (P["bg_panel"], "#E2E8F0", P["text_main"], (font_family, 10)),
        }
        for s_name, (bg_col, active_col, fg_col, fnt) in btn_specs.items():
            style.configure(
                s_name, background=bg_col, foreground=fg_col, font=fnt,
                padding=(11, 7), borderwidth=1, bordercolor=P["border"],
                focuscolor=P["blue"], relief="flat"
            )
            style.map(
                s_name,
                background=[("active", active_col), ("disabled", "#E2E8F0")],
                foreground=[("disabled", "#94A3B8")],
                bordercolor=[("focus", P["blue"])],
                lightcolor=[("focus", P["blue"])],
                darkcolor=[("focus", P["blue"])],
            )


    def _create_section_card(self, parent, title_text, accent_color=None, badge_text=None):
        P = self.PALETTE
        if accent_color is None:
            accent_color = P["blue"]

        outer = tk.Frame(parent, bg=P["border"], padx=1, pady=1)
        inner = tk.Frame(outer, bg=P["bg_card"], padx=14, pady=10)
        inner.pack(fill="both", expand=True)

        header_bar = tk.Frame(inner, bg=P["bg_card"])
        header_bar.pack(fill="x", pady=(0, 6))

        accent_indicator = tk.Frame(header_bar, bg=accent_color, width=3, height=14)
        accent_indicator.pack(side="left", padx=(0, 8))

        badge = None
        if badge_text:
            badge = tk.Label(
                header_bar, text=badge_text, bg=P["bg_panel"], fg=P["text_muted"],
                font=(self.mono_font, 8), padx=6, pady=1
            )
            badge.pack(side="right", padx=(6, 0))

        lbl = tk.Label(
            header_bar, text=title_text, bg=P["bg_card"], fg=P["text_main"],
            font=(self.ui_font, 10, "bold"), anchor="w"
        )
        lbl.pack(side="left", fill="x", expand=True)

        divider = tk.Frame(inner, bg=P["border"], height=1)
        divider.pack(fill="x", pady=(0, 8))

        return outer, inner, lbl, badge


    def _format_output_dir_text(self, max_chars=85):
        prefix = self.tr("out_dir_prefix")
        path_str = str(self.output_base_dir)
        full = f"{prefix} {path_str}"
        if len(full) <= max_chars or max_chars < 28:
            return full
        avail = max(16, max_chars - len(prefix) - 4)
        head = avail // 2 - 2
        tail = avail - head - 3
        return f"{prefix} {path_str[:head]}...{path_str[-tail:]}"


    def _build_menubar(self):
        self.menubar = tk.Menu(self.root, tearoff=0)

        m_file = tk.Menu(self.menubar, tearoff=0)
        m_file.add_command(label=self.tr("btn_add_folder"), command=self.browse_folder)
        m_file.add_command(label=self.tr("btn_add_vid"), command=self.browse_videos)
        m_file.add_command(label=self.tr("menu_add_url"), command=self.add_url_or_teams_dialog)
        m_file.add_separator()
        m_file.add_command(label=self.tr("btn_change_dir"), command=self.choose_output_folder)
        m_file.add_command(label=self.tr("btn_open_dir"), command=self.open_results_folder)
        m_file.add_separator()
        m_file.add_command(label=self.tr("btn_load_prof"), command=self.load_calibration_json)
        m_file.add_command(label=self.tr("btn_save_prof"), command=self.save_calibration_json)
        m_file.add_separator()
        m_file.add_command(label=self.tr("btn_load_ladder_model"), command=self.load_ladder_model_json)
        m_file.add_command(label=self.tr("btn_clear_ladder_model"), command=self.clear_ladder_model_json)
        m_file.add_separator()
        m_file.add_command(label=self.tr("menu_exit"), command=self.root.quit)
        self.menubar.add_cascade(label=self.tr("menu_file"), menu=m_file)

        m_set = tk.Menu(self.menubar, tearoff=0)
        m_set.add_command(label=self.tr("menu_adv_settings"), command=self.open_advanced_settings_dialog)
        m_set.add_separator()
        m_set.add_checkbutton(label=self.tr("chk_auto_calib"), variable=self.var_auto_calib)
        m_set.add_checkbutton(label=self.tr("chk_per_video_calib"), variable=self.var_per_video_calib)
        m_set.add_checkbutton(label=self.tr("chk_rev"), variable=self.var_enable_review)
        self.menubar.add_cascade(label=self.tr("menu_settings"), menu=m_set)

        m_tools = tk.Menu(self.menubar, tearoff=0)
        m_tools.add_command(label=self.tr("btn_train_ai"), command=self.train_ai_pose_from_gui)
        self.menubar.add_cascade(label=self.tr("menu_tools"), menu=m_tools)

        m_lang = tk.Menu(self.menubar, tearoff=0)
        m_lang.add_command(
            label="Magyar (HU)",
            command=lambda: self.toggle_language() if self.lang != "hu" else None,
        )
        m_lang.add_command(
            label="English (EN)",
            command=lambda: self.toggle_language() if self.lang != "en" else None,
        )
        self.menubar.add_cascade(label=self.tr("menu_lang"), menu=m_lang)

        self.root.config(menu=self.menubar)


    def _build_ui(self):
        P = self.PALETTE
        self._build_menubar()

        # ── 1. TOP CLINICAL INSTRUMENT HEADER ────────────────────────────────
        self.header_frame = tk.Frame(
            self.root, bg=P["bg_card"], padx=18, pady=10,
            highlightthickness=1, highlightbackground=P["border"]
        )
        self.header_frame.pack(side="top", fill="x")

        # Pack right button group FIRST so narrow widths never push buttons off-screen
        self.header_right = tk.Frame(self.header_frame, bg=P["bg_card"])
        self.header_right.pack(side="right", padx=(8, 0))

        self.btn_change_dir = ttk.Button(
            self.header_right, text=self.tr("btn_change_dir"), command=self.choose_output_folder, style="Ghost.TButton"
        )
        self.btn_change_dir.pack(side="left", padx=(0, 6))
        ToolTip(self.btn_change_dir, lambda: self.tr("tt_change_dir"))

        self.btn_open_dir = ttk.Button(
            self.header_right, text=self.tr("btn_open_dir"), command=self.open_results_folder, style="Ghost.TButton"
        )
        self.btn_open_dir.pack(side="left", padx=(0, 6))
        ToolTip(self.btn_open_dir, lambda: self.tr("tt_open_dir"))

        self.btn_lang = ttk.Button(
            self.header_right, text="HU", width=4, command=self.toggle_language, style="Primary.TButton"
        )
        self.btn_lang.pack(side="left")

        self.header_left = tk.Frame(self.header_frame, bg=P["bg_card"])
        self.header_left.pack(side="left", fill="both", expand=True)

        title_line = tk.Frame(self.header_left, bg=P["bg_card"])
        title_line.pack(anchor="w", fill="x")

        tk.Label(
            title_line, text="MOUSEANALYZER PRO", bg=P["bg_card"], fg=P["blue"],
            font=(self.ui_font, 13, "bold")
        ).pack(side="left", padx=(0, 8))

        tk.Label(
            title_line, text=f"v{APP_VERSION}", bg=P["blue_soft"], fg=P["blue"],
            font=(self.mono_font, 8, "bold"), padx=6, pady=1
        ).pack(side="left", padx=(0, 10))

        self.header_sep = tk.Frame(title_line, bg=P["border"], width=1, height=14)
        self.header_sep.pack(side="left", padx=(0, 10))

        self.lbl_subtitle = tk.Label(
            title_line, text=self.tr("subtitle"),
            bg=P["bg_card"], fg=P["text_muted"], font=(self.ui_font, 9), anchor="w"
        )
        self.lbl_subtitle.pack(side="left", fill="x", expand=True)

        self.lbl_output_dir = tk.Label(
            self.header_left,
            text=self._format_output_dir_text(),
            bg=P["bg_card"], fg=P["text_muted"], font=(self.mono_font, 8), anchor="w"
        )
        self.lbl_output_dir.pack(anchor="w", fill="x", pady=(3, 0))

        # ── 2. SYSTEM TELEMETRY STRIP (Zero-Jump Uniform Grid) ──────────────
        self.kpi_strip = tk.Frame(self.root, bg=P["bg_main"], padx=16, pady=8)
        self.kpi_strip.pack(side="top", fill="x")

        engine_tag = "YOLO + 9-Point Rodent Skeleton" if self.hybrid_locator.yolo_model is not None else "Adaptive Rodent Geometry + Optical Flow"
        self.kpi_vars = {
            "videos": tk.StringVar(value="0"),
            "calib": tk.StringVar(value="-"),
            "engine": tk.StringVar(value=engine_tag),
            "dlc": tk.StringVar(value="GPU Ready" if self.gpu_available else "CPU Mode")
        }

        self.kpi_title_labels = {}
        self.kpi_card_wraps = []
        kpi_defs = [
            ("videos", "kpi_videos", self.kpi_vars["videos"], P["text_main"]),
            ("calib", "kpi_calib", self.kpi_vars["calib"], P["blue"]),
            ("engine", "kpi_engine", self.kpi_vars["engine"], P["emerald"]),
            ("dlc", "kpi_dlc", self.kpi_vars["dlc"], P["teal"]),
        ]

        for k_key, k_tr_key, k_var, k_col in kpi_defs:
            card_wrap = tk.Frame(self.kpi_strip, bg=P["border"], padx=1, pady=1, height=52)
            card_wrap.pack_propagate(False)
            card = tk.Frame(card_wrap, bg=P["bg_card"], padx=12, pady=5)
            card.pack(fill="both", expand=True)
            lbl_t = tk.Label(
                card, text=self.tr(k_tr_key), bg=P["bg_card"], fg=P["text_muted"],
                font=(self.ui_font, 8, "bold"), anchor="w"
            )
            lbl_t.pack(anchor="w", fill="x")
            self.kpi_title_labels[k_key] = lbl_t
            tk.Label(
                card, textvariable=k_var, bg=P["bg_card"], fg=k_col,
                font=(self.mono_font, 10, "bold"), anchor="w"
            ).pack(anchor="w", fill="x", pady=(1, 0))
            self.kpi_card_wraps.append(card_wrap)

        self._apply_kpi_layout("4col")

        # ── 4. STATUS, PROGRESS & DIAGNOSTIC LOG (Packed side="bottom" first) ─
        self.bottom_frame = tk.Frame(self.root, bg=P["bg_main"], padx=16, pady=0)
        self.bottom_frame.pack(side="bottom", fill="x", pady=(0, 12))

        log_outer, log_card, self.lbl_sec3, self.badge_sec3 = self._create_section_card(
            self.bottom_frame, self.tr("sec3_title"), P["blue"], self.tr("badge_log")
        )
        log_outer.pack(fill="x")

        prog_strip = tk.Frame(
            log_card, bg=P["bg_panel"], padx=10, pady=6,
            highlightthickness=1, highlightbackground=P["border"]
        )
        prog_strip.pack(fill="x", pady=(0, 6))

        self.progress_lbl = tk.Label(
            prog_strip, text=self.tr("prog_idle", done=0, total=0),
            bg=P["bg_panel"], fg=P["text_main"], font=(self.ui_font, 9, "bold"), anchor="w"
        )
        self.progress_lbl.pack(anchor="w", fill="x", pady=(0, 4))

        self.progress_bar = ttk.Progressbar(
            prog_strip, style="Emerald.Horizontal.TProgressbar", mode="determinate"
        )
        self.progress_bar.pack(fill="x")

        log_border = tk.Frame(log_card, bg=P["border"], padx=1, pady=1)
        log_border.pack(fill="both", expand=True)

        self.log_area = scrolledtext.ScrolledText(
            log_border, wrap=tk.WORD, font=(self.mono_font, 9),
            height=4, state="disabled", bg="#F8FAFC", fg=P["text_main"],
            insertbackground=P["blue"], relief="flat", borderwidth=0, padx=8, pady=6
        )
        self.log_area.pack(fill="both", expand=True)

        # ── 3. CENTRAL SPLIT WORKSPACE ──────────────────────────────────────
        self.center_workspace = tk.Frame(self.root, bg=P["bg_main"], padx=16, pady=0)
        self.center_workspace.pack(side="top", fill="both", expand=True)

        # LEFT PANEL: RECORDINGS & SUBJECT TABLE
        self.list_outer, self.list_card, self.lbl_sec1, self.badge_sec1 = self._create_section_card(
            self.center_workspace, self.tr("sec1_title"), P["blue"], self.tr("badge_queue")
        )
        self.list_outer.pack_propagate(False)

        self.toolbar = tk.Frame(self.list_card, bg=P["bg_card"])
        self.toolbar.pack(fill="x", pady=(0, 8))

        self.btn_add_folder = ttk.Button(
            self.toolbar, text=self.tr("btn_add_folder"), command=self.browse_folder, style="Primary.TButton"
        )
        ToolTip(self.btn_add_folder, lambda: self.tr("tt_add_folder"))

        self.btn_add_vid = ttk.Button(
            self.toolbar, text=self.tr("btn_add_vid"), command=self.browse_videos, style="Teal.TButton"
        )
        ToolTip(self.btn_add_vid, lambda: self.tr("tt_add_vid"))

        self.btn_edit_id = ttk.Button(
            self.toolbar, text=self.tr("btn_edit_id"), command=lambda: self.edit_animal_id(None), style="Ghost.TButton"
        )
        ToolTip(self.btn_edit_id, lambda: self.tr("tt_edit_id"))

        self.btn_remove_vid = ttk.Button(
            self.toolbar, text=self.tr("btn_remove_vid"), command=self.remove_selected_video, style="SoftRed.TButton"
        )
        ToolTip(self.btn_remove_vid, lambda: self.tr("tt_remove_vid"))

        self.btn_clear_vid = ttk.Button(
            self.toolbar, text=self.tr("btn_clear_vid"), command=self.clear_videos, style="Ghost.TButton"
        )
        ToolTip(self.btn_clear_vid, lambda: self.tr("tt_clear_vid"))

        self._apply_toolbar_layout("1row")

        tree_container = tk.Frame(self.list_card, bg=P["border"], padx=1, pady=1)
        tree_container.pack(fill="both", expand=True)
        tree_container.grid_rowconfigure(0, weight=1)
        tree_container.grid_columnconfigure(0, weight=1)

        columns = ("filename", "animal_id", "status", "path")
        self.tree = ttk.Treeview(tree_container, columns=columns, show="headings", height=6, selectmode="browse")
        self.tree.heading("filename", text=self.tr("col_fname"))
        self.tree.heading("animal_id", text=self.tr("col_id"))
        self.tree.heading("status", text=self.tr("col_status"))
        self.tree.heading("path", text=self.tr("col_path"))

        self.tree.column("filename", width=180, minwidth=90, anchor="w", stretch=True)
        self.tree.column("animal_id", width=85, minwidth=60, anchor="center", stretch=False)
        self.tree.column("status", width=130, minwidth=80, anchor="center", stretch=False)
        self.tree.column("path", width=220, minwidth=100, anchor="w", stretch=True)
        self.tree.grid(row=0, column=0, sticky="nsew")

        scrollbar = ttk.Scrollbar(tree_container, orient="vertical", command=self.tree.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        xscrollbar = ttk.Scrollbar(tree_container, orient="horizontal", command=self.tree.xview)
        xscrollbar.grid(row=1, column=0, columnspan=2, sticky="ew")
        self.tree.configure(yscrollcommand=scrollbar.set, xscrollcommand=xscrollbar.set)
        self.tree.bind("<Double-1>", self.edit_animal_id)
        self.tree.bind("<Return>", self.edit_animal_id)
        self.tree.bind("<KP_Enter>", self.edit_animal_id)
        self.tree.bind("<F2>", self.edit_animal_id)
        self.tree.bind("<Configure>", self._on_tree_configure)

        # RIGHT PANEL: STREAMLINED 3-MODE SELECTOR & EXECUTION DOCK
        self.ctrl_outer, self.control_card, self.lbl_sec2, self.badge_sec2 = self._create_section_card(
            self.center_workspace, self.tr("sec2_title"), P["blue"], self.tr("badge_mode")
        )
        self.ctrl_outer.pack_propagate(False)

        # Pinned Execution Dock at the bottom of control_card
        exec_dock = tk.Frame(self.control_card, bg=P["bg_card"])
        exec_dock.pack(side="bottom", fill="x", pady=(6, 0))

        tk.Frame(exec_dock, bg=P["border"], height=1).pack(fill="x", pady=(0, 8))

        self.lbl_sub_exec = tk.Label(
            exec_dock, text=self.tr("sub_exec"), bg=P["bg_card"], fg=P["text_muted"],
            font=(self.ui_font, 8, "bold")
        )
        self.lbl_sub_exec.pack(anchor="w", pady=(0, 5))

        self.btn_start = ttk.Button(
            exec_dock, text=self.tr("btn_start"), command=self.start_workflow, style="Emerald.TButton"
        )
        self.btn_start.pack(fill="x", pady=(0, 6))
        ToolTip(self.btn_start, lambda: self.tr("tt_start"))

        exec_sub_row = tk.Frame(exec_dock, bg=P["bg_card"])
        exec_sub_row.pack(fill="x")

        self.btn_quick_start = ttk.Button(
            exec_sub_row, text=self.tr("btn_quick"), command=self.start_quick_workflow, style="Teal.TButton"
        )
        self.btn_quick_start.pack(side="left", fill="x", expand=True, padx=(0, 6))
        ToolTip(self.btn_quick_start, lambda: self.tr("tt_quick"))

        self.btn_stop = ttk.Button(
            exec_sub_row, text=self.tr("btn_stop"), command=self.stop_analysis, style="Danger.TButton", state="disabled"
        )
        self.btn_stop.pack(side="right")
        ToolTip(self.btn_stop, lambda: self.tr("tt_stop"))

        # Upper section: strictly 3 clinical mode buttons + active mode summary
        self.ctrl_inner = tk.Frame(self.control_card, bg=P["bg_card"])
        self.ctrl_inner.pack(side="top", fill="both", expand=True)

        self.lbl_sub_mode = tk.Label(
            self.ctrl_inner, text=self.tr("sub_mode_select"), bg=P["bg_card"], fg=P["text_muted"],
            font=(self.ui_font, 8, "bold")
        )
        self.lbl_sub_mode.pack(anchor="w", pady=(2, 8))

        self.btn_mode_fixed = ttk.Button(
            self.ctrl_inner, text=self.tr("mode_fixed_btn"),
            command=lambda: self.set_analysis_mode("fixed"), style="ModeActive.TButton"
        )
        self.btn_mode_fixed.pack(fill="x", pady=(0, 7))
        ToolTip(self.btn_mode_fixed, lambda: self.tr("mode_fixed_desc"))

        self.btn_mode_moving = ttk.Button(
            self.ctrl_inner, text=self.tr("mode_moving_btn"),
            command=lambda: self.set_analysis_mode("moving"), style="ModeIdle.TButton"
        )
        self.btn_mode_moving.pack(fill="x", pady=(0, 7))
        ToolTip(self.btn_mode_moving, lambda: self.tr("tt_moving_cam"))

        self.btn_mode_hotpad = ttk.Button(
            self.ctrl_inner, text=self.tr("mode_hotpad_btn"),
            command=lambda: self.set_analysis_mode("hotpad"), style="ModeIdle.TButton"
        )
        self.btn_mode_hotpad.pack(fill="x", pady=(0, 10))
        ToolTip(self.btn_mode_hotpad, lambda: self.tr("tt_hotpad_mode"))

        mode_info_box = tk.Frame(
            self.ctrl_inner, bg=P["bg_panel"], padx=10, pady=8,
            highlightthickness=1, highlightbackground=P["border"]
        )
        mode_info_box.pack(fill="x", pady=(2, 4))

        self.lbl_mode_desc = tk.Label(
            mode_info_box, text=self.tr("mode_fixed_desc"),
            bg=P["bg_panel"], fg=P["text_muted"], font=(self.ui_font, 8),
            anchor="w", justify="left", wraplength=320
        )
        self.lbl_mode_desc.pack(fill="x")

        def _on_ctrl_inner_cfg(event=None):
            if self.ctrl_inner.winfo_exists():
                self._update_ctrl_internal_responsiveness(max(200, self.ctrl_inner.winfo_width()))

        self.ctrl_inner.bind("<Configure>", _on_ctrl_inner_cfg)
        self._sync_mode_buttons()

        # Initial workspace layout & responsive event binding
        self._apply_workspace_layout("split", 1260)
        self.root.bind("<Configure>", self._on_root_configure)

        self.log(
            f"[{APP_NAME} v{APP_VERSION}] Ready. Clinical 3-mode workstation initialized."
        )


    def _apply_kpi_layout(self, mode):
        if self._kpi_mode == mode:
            return
        self._kpi_mode = mode
        for w in self.kpi_card_wraps:
            w.grid_forget()

        if mode == "4col":
            for c in range(4):
                self.kpi_strip.grid_columnconfigure(c, weight=1, uniform="kpi_col")
            self.kpi_strip.grid_rowconfigure(0, weight=0)
            self.kpi_strip.grid_rowconfigure(1, weight=0)
            for idx, w in enumerate(self.kpi_card_wraps):
                w.grid(row=0, column=idx, sticky="nsew", padx=(0 if idx == 0 else 8, 0), pady=0)
        else:
            self.kpi_strip.grid_columnconfigure(0, weight=1, uniform="kpi_col")
            self.kpi_strip.grid_columnconfigure(1, weight=1, uniform="kpi_col")
            self.kpi_strip.grid_columnconfigure(2, weight=0, uniform="")
            self.kpi_strip.grid_columnconfigure(3, weight=0, uniform="")
            for idx, w in enumerate(self.kpi_card_wraps):
                r, c = divmod(idx, 2)
                w.grid(row=r, column=c, sticky="nsew", padx=(0 if c == 0 else 8, 0), pady=(0 if r == 0 else 6, 0))


    def _apply_toolbar_layout(self, mode):
        if self._toolbar_mode == mode:
            return
        self._toolbar_mode = mode
        for b in (self.btn_add_folder, self.btn_add_vid, self.btn_edit_id, self.btn_remove_vid, self.btn_clear_vid):
            b.grid_forget()

        if mode == "1row":
            for c in range(6):
                self.toolbar.grid_columnconfigure(c, weight=1 if c == 4 else 0, uniform="")
            self.btn_add_folder.grid(row=0, column=0, sticky="w", padx=(0, 6), pady=0)
            self.btn_add_vid.grid(row=0, column=1, sticky="w", padx=(0, 6), pady=0)
            self.btn_edit_id.grid(row=0, column=2, sticky="w", padx=(0, 6), pady=0)
            self.btn_remove_vid.grid(row=0, column=3, sticky="w", padx=(0, 6), pady=0)
            self.btn_clear_vid.grid(row=0, column=5, sticky="e", padx=0, pady=0)
        else:
            for c in range(3):
                self.toolbar.grid_columnconfigure(c, weight=1, uniform="tb_col")
            for c in range(3, 6):
                self.toolbar.grid_columnconfigure(c, weight=0, uniform="")
            self.btn_add_folder.grid(row=0, column=0, sticky="ew", padx=(0, 4), pady=(0, 4))
            self.btn_add_vid.grid(row=0, column=1, sticky="ew", padx=2, pady=(0, 4))
            self.btn_edit_id.grid(row=0, column=2, sticky="ew", padx=(4, 0), pady=(0, 4))
            self.btn_remove_vid.grid(row=1, column=0, columnspan=2, sticky="ew", padx=(0, 4), pady=0)
            self.btn_clear_vid.grid(row=1, column=2, sticky="ew", padx=(4, 0), pady=0)


    def _apply_param_grid_layout(self, mode):
        if self._param_grid_mode == mode:
            return
        self._param_grid_mode = mode


    def _update_ctrl_internal_responsiveness(self, ctrl_inner_w):
        if self._param_grid_mode == "2col" and ctrl_inner_w < 335:
            self._apply_param_grid_layout("1col")
        elif self._param_grid_mode == "1col" and ctrl_inner_w >= 350:
            self._apply_param_grid_layout("2col")

        wrap_px = max(180, ctrl_inner_w - 28)
        if abs(wrap_px - self._last_ctrl_wrap) >= 10:
            self._last_ctrl_wrap = wrap_px
            lbl_desc = getattr(self, "lbl_mode_desc", None)
            if lbl_desc is not None and lbl_desc.winfo_exists():
                lbl_desc.config(wraplength=wrap_px)


    def _apply_workspace_layout(self, mode, win_w):
        ctrl_w = min(435, max(350, int(win_w * 0.36)))
        if self._workspace_mode != mode:
            self._workspace_mode = mode
            self.list_outer.grid_forget()
            self.ctrl_outer.grid_forget()

            if mode == "split":
                self.center_workspace.grid_rowconfigure(0, weight=1, minsize=200)
                self.center_workspace.grid_rowconfigure(1, weight=0, minsize=0)
                self.center_workspace.grid_columnconfigure(0, weight=1, minsize=340)
                self.center_workspace.grid_columnconfigure(1, weight=0, minsize=ctrl_w)
                self.ctrl_outer.configure(width=ctrl_w)
                self.list_outer.grid(row=0, column=0, sticky="nsew", padx=(0, 8), pady=(0, 8))
                self.ctrl_outer.grid(row=0, column=1, sticky="nsew", padx=0, pady=(0, 8))
            else:
                self.center_workspace.grid_rowconfigure(0, weight=5, minsize=165)
                self.center_workspace.grid_rowconfigure(1, weight=6, minsize=210)
                self.center_workspace.grid_columnconfigure(0, weight=1, minsize=260)
                self.center_workspace.grid_columnconfigure(1, weight=0, minsize=0)
                self.ctrl_outer.configure(width=max(280, win_w - 32))
                self.list_outer.grid(row=0, column=0, sticky="nsew", padx=0, pady=(0, 8))
                self.ctrl_outer.grid(row=1, column=0, sticky="nsew", padx=0, pady=(0, 8))
        elif mode == "split":
            cur_min = self.center_workspace.grid_columnconfigure(1).get("minsize", 0)
            if abs(ctrl_w - cur_min) >= 6:
                self.center_workspace.grid_columnconfigure(1, weight=0, minsize=ctrl_w)
                self.ctrl_outer.configure(width=ctrl_w)


    def _on_tree_configure(self, event=None):
        if not hasattr(self, "tree") or not self.tree.winfo_exists():
            return
        tw = self.tree.winfo_width()
        if tw <= 50:
            return
        if abs(tw - self._last_tree_w) >= 4:
            self._last_tree_w = tw
            avail = max(310, tw - 4)
            w_id = max(65, min(95, int(avail * 0.14)))
            w_st = max(90, min(145, int(avail * 0.21)))
            w_fn = max(110, int(avail * 0.31))
            w_pt = max(100, avail - w_id - w_st - w_fn)
            self.tree.column("filename", width=w_fn)
            self.tree.column("animal_id", width=w_id)
            self.tree.column("status", width=w_st)
            self.tree.column("path", width=w_pt)

        # Keep inline Subject ID editor aligned if open during resize
        if self._inline_id_entry and self._inline_id_entry.winfo_exists() and self._inline_id_uid:
            bbox = self.tree.bbox(self._inline_id_uid, "animal_id")
            if bbox and bbox[2] > 0:
                x, y, w, h = bbox
                self._inline_id_entry.place(x=x, y=max(0, y - 2), width=w, height=max(24, h + 4))


    def _on_root_configure(self, event=None):
        if event is not None and event.widget is not self.root:
            return
        w = self.root.winfo_width()
        h = self.root.winfo_height()
        if w <= 100 or h <= 100:
            return
        if abs(w - self._last_root_size[0]) < 3 and abs(h - self._last_root_size[1]) < 3:
            return
        self._last_root_size = (w, h)
        if self._resp_after_id is not None:
            try:
                self.root.after_cancel(self._resp_after_id)
            except tk.TclError:
                pass
        self._resp_after_id = self.root.after(12, lambda: self._apply_responsive_root(w, h))


    def _apply_responsive_root(self, w, h):
        self._resp_after_id = None
        if not self.root.winfo_exists():
            return

        # 1. Header subtitle visibility & output path truncation
        if self._subtitle_visible and w < 860:
            self._subtitle_visible = False
            self.header_sep.pack_forget()
            self.lbl_subtitle.pack_forget()
        elif not self._subtitle_visible and w >= 890:
            self._subtitle_visible = True
            self.header_sep.pack(side="left", padx=(0, 10))
            self.lbl_subtitle.pack(side="left", fill="x", expand=True)

        max_path_chars = max(32, int((w - 310) / 7.2))
        self.lbl_output_dir.config(text=self._format_output_dir_text(max_path_chars))

        # 2. KPI Strip reflow (4 columns vs 2x2 grid with hysteresis)
        if self._kpi_mode == "4col" and w < 830:
            self._apply_kpi_layout("2x2")
        elif self._kpi_mode == "2x2" and w >= 860:
            self._apply_kpi_layout("4col")

        # 3. Central Workspace reflow (Split vs Stacked with hysteresis)
        target_ws = self._workspace_mode or "split"
        if target_ws == "split" and w < 880:
            target_ws = "stacked"
        elif target_ws == "stacked" and w >= 910:
            target_ws = "split"
        self._apply_workspace_layout(target_ws, w)

        # 4. Left Panel Toolbar reflow (1 row vs 2 rows based on available list card width)
        list_avail_w = (w - 32) if target_ws == "stacked" else (w - min(435, max(350, int(w * 0.36))) - 48)
        if self._toolbar_mode == "1row" and list_avail_w < 740:
            self._apply_toolbar_layout("2row")
        elif self._toolbar_mode == "2row" and list_avail_w >= 770:
            self._apply_toolbar_layout("1row")

        # 5. Diagnostic log height adaptation for compact vertical screens
        target_log_h = 3 if h < 680 else (4 if h < 760 else 5)
        if int(self.log_area.cget("height")) != target_log_h:
            self.log_area.config(height=target_log_h)


    def open_advanced_settings_dialog(self):
        P = self.PALETTE
        win = tk.Toplevel(self.root)
        win.title(self.tr("settings_title"))
        win.geometry("700x630")
        win.minsize(520, 480)
        win.configure(bg=P["bg_card"])
        win.resizable(True, True)
        win.transient(self.root)
        win.grab_set()

        container = tk.Frame(win, bg=P["bg_card"], padx=22, pady=16)
        container.pack(fill="both", expand=True)

        # Pack bottom button bar FIRST at side="bottom" so it is never clipped
        bottom_row = tk.Frame(container, bg=P["bg_card"])
        bottom_row.pack(side="bottom", fill="x", pady=(8, 0))

        ttk.Button(bottom_row, text=self.tr("btn_load_prof"), command=self.load_calibration_json, style="Ghost.TButton").pack(side="left", padx=(0, 8))
        ttk.Button(bottom_row, text=self.tr("btn_save_prof"), command=self.save_calibration_json, style="Ghost.TButton").pack(side="left")
        ttk.Button(bottom_row, text=self.tr("btn_close_settings"), command=win.destroy, style="Emerald.TButton").pack(side="right")

        tk.Label(
            container, text=self.tr("settings_title"),
            bg=P["bg_card"], fg=P["text_main"], font=(self.ui_font, 11, "bold")
        ).pack(side="top", anchor="w", pady=(0, 10))

        chk_panel = tk.Frame(container, bg=P["bg_panel"], padx=14, pady=10, highlightthickness=1, highlightbackground=P["border"])
        chk_panel.pack(side="top", fill="x", pady=(0, 12))

        for tr_key, var in [
            ("chk_auto_calib", self.var_auto_calib),
            ("chk_per_video_calib", self.var_per_video_calib),
            ("chk_rev", self.var_enable_review),
            ("chk_hotpad_dlc", self.var_hotpad_use_dlc),
            ("chk_hotpad_audit", self.var_hotpad_audit_video),
            ("chk_yolo_fusion", self.var_yolo_fusion),
            ("chk_lock_lr", self.var_lock_lr_direction),
            ("chk_bidirectional", self.var_bidirectional),
            ("chk_zones", self.var_enable_zones),
            ("chk_kin", self.var_enable_kinematics),
            ("chk_gpu", self.var_use_gpu),
            ("chk_kalman", self.var_use_kalman),
            ("chk_dlc_sa", self.var_dlc_superanimal),
            ("chk_dlc_exp", self.var_dlc_export_train),
        ]:
            cb = tk.Checkbutton(
                chk_panel, text=self.tr(tr_key), variable=var,
                bg=P["bg_panel"], fg=P["text_main"], selectcolor=P["bg_card"],
                activebackground=P["bg_panel"], activeforeground=P["blue"],
                font=(self.ui_font, 9), anchor="w"
            )
            cb.pack(fill="x", pady=1)

        num_panel = tk.Frame(container, bg=P["bg_panel"], padx=14, pady=10, highlightthickness=1, highlightbackground=P["border"])
        num_panel.pack(side="top", fill="x", pady=(0, 6))
        for c in range(3):
            num_panel.grid_columnconfigure(c, weight=1, uniform="adv_num")

        def add_spin_item_grid(parent, r, c, tr_key, var, from_, to_, inc, width=6):
            box = tk.Frame(parent, bg=P["bg_panel"])
            box.grid(row=r, column=c, sticky="ew", padx=(0, 10), pady=4)
            tk.Label(box, text=self.tr(tr_key), bg=P["bg_panel"], fg=P["text_muted"], font=(self.ui_font, 8, "bold")).pack(anchor="w")
            sp = tk.Spinbox(
                box, from_=from_, to=to_, increment=inc, textvariable=var, width=width,
                font=(self.mono_font, 9, "bold"), bg=P["bg_card"], fg=P["text_main"],
                insertbackground=P["text_main"], buttonbackground="#E2E8F0", relief="solid", bd=1
            )
            sp.pack(anchor="w", pady=(2, 0))

        add_spin_item_grid(num_panel, 0, 0, "lbl_runs_target", self.var_protocol_runs, 1, 10, 1, width=5)
        add_spin_item_grid(num_panel, 0, 1, "lbl_threads", self.var_threads, 1, 16, 1, width=5)
        add_spin_item_grid(num_panel, 0, 2, "lbl_stride", self.var_stride, 1, 5, 1, width=5)
        add_spin_item_grid(num_panel, 1, 0, "lbl_cooldown", self.var_cooldown, 0.05, 5.0, 0.05, width=6)
        add_spin_item_grid(num_panel, 1, 1, "lbl_mindist", self.var_min_dist, 0, 200, 5, width=6)
        add_spin_item_grid(num_panel, 2, 0, "lbl_hotpad_cutoff", self.var_hotpad_cutoff, 5.0, 300.0, 5.0, width=6)
        add_spin_item_grid(num_panel, 2, 1, "lbl_gatecm", self.var_gate_cm, 5.0, 500.0, 1.0, width=6)

        lat_box = tk.Frame(num_panel, bg=P["bg_panel"])
        lat_box.grid(row=2, column=2, sticky="ew", padx=(0, 10), pady=4)
        tk.Label(lat_box, text=self.tr("lbl_hotpad_latency"), bg=P["bg_panel"], fg=P["text_muted"], font=(self.ui_font, 8, "bold")).pack(anchor="w")
        ttk.Combobox(
            lat_box, textvariable=self.var_hotpad_latency_mode,
            values=list(self._HOTPAD_LATENCY_LABELS), width=22, state="readonly",
        ).pack(anchor="w", pady=(2, 0))

        dec_box = tk.Frame(num_panel, bg=P["bg_panel"])
        dec_box.grid(row=1, column=2, sticky="ew", padx=(0, 10), pady=4)
        tk.Label(dec_box, text=self.tr("lbl_dec"), bg=P["bg_panel"], fg=P["text_muted"], font=(self.ui_font, 8, "bold")).pack(anchor="w")
        combo_dec = ttk.Combobox(dec_box, textvariable=self.var_decimal, values=[". (OriginPro)", ", (HU Excel)"], width=13, state="readonly")
        combo_dec.pack(anchor="w", pady=(2, 0))

        ladder_panel = tk.Frame(container, bg=P["bg_panel"], padx=14, pady=8, highlightthickness=1, highlightbackground=P["border"])
        ladder_panel.pack(side="top", fill="x", pady=(6, 6))
        tk.Label(
            ladder_panel, text=self.tr("lbl_ladder_model"),
            bg=P["bg_panel"], fg=P["text_muted"], font=(self.ui_font, 8, "bold")
        ).pack(side="left", padx=(0, 8))
        lbl_lm_val = tk.Label(
            ladder_panel, text="", bg=P["bg_card"], fg=P["text_main"],
            font=(self.mono_font, 8), anchor="w", padx=8, pady=3, relief="solid", bd=1
        )
        lbl_lm_val.pack(side="left", fill="x", expand=True, padx=(0, 8))

        def _sync_lm_label():
            if not win.winfo_exists():
                return
            p_val = self.var_ladder_model_path.get().strip()
            lbl_lm_val.config(text=os.path.basename(p_val) if p_val else self.tr("ladder_model_auto"))

        def _pick_lm():
            self.load_ladder_model_json()
            _sync_lm_label()

        def _reset_lm():
            self.clear_ladder_model_json()
            _sync_lm_label()

        _sync_lm_label()
        ttk.Button(ladder_panel, text="Auto", command=_reset_lm, style="Ghost.TButton").pack(side="right")
        ttk.Button(ladder_panel, text="...", command=_pick_lm, width=4, style="Ghost.TButton").pack(side="right", padx=(0, 6))


    def _update_ui_texts(self):
        self.root.title(self.tr("app_window_title", app_name=APP_NAME, version=APP_VERSION))
        self.lbl_subtitle.config(text=self.tr("subtitle"))
        max_path_chars = max(32, int((max(800, self.root.winfo_width()) - 310) / 7.2))
        self.lbl_output_dir.config(text=self._format_output_dir_text(max_path_chars))
        self.btn_change_dir.config(text=self.tr("btn_change_dir"))
        self.btn_open_dir.config(text=self.tr("btn_open_dir"))
        self.btn_lang.config(text="EN" if self.lang == "en" else "HU")

        self._build_menubar()

        for k_key, tr_key in [("videos", "kpi_videos"), ("calib", "kpi_calib"), ("engine", "kpi_engine"), ("dlc", "kpi_dlc")]:
            self.kpi_title_labels[k_key].config(text=self.tr(tr_key))

        self.lbl_sec1.config(text=self.tr("sec1_title"))
        if hasattr(self, "badge_sec1") and self.badge_sec1:
            self.badge_sec1.config(text=self.tr("badge_queue"))
        if hasattr(self, "btn_add_folder"):
            self.btn_add_folder.config(text=self.tr("btn_add_folder"))
        self.btn_add_vid.config(text=self.tr("btn_add_vid"))
        self.btn_edit_id.config(text=self.tr("btn_edit_id"))
        self.btn_remove_vid.config(text=self.tr("btn_remove_vid"))
        self.btn_clear_vid.config(text=self.tr("btn_clear_vid"))

        self.tree.heading("filename", text=self.tr("col_fname"))
        self.tree.heading("animal_id", text=self.tr("col_id"))
        self.tree.heading("status", text=self.tr("col_status"))
        self.tree.heading("path", text=self.tr("col_path"))

        self.lbl_sec2.config(text=self.tr("sec2_title"))
        if hasattr(self, "badge_sec2") and self.badge_sec2:
            self.badge_sec2.config(text=self.tr("badge_mode"))
        if hasattr(self, "lbl_sub_mode"):
            self.lbl_sub_mode.config(text=self.tr("sub_mode_select"))
        if hasattr(self, "btn_mode_fixed"):
            self.btn_mode_fixed.config(text=self.tr("mode_fixed_btn"))
        if hasattr(self, "btn_mode_moving"):
            self.btn_mode_moving.config(text=self.tr("mode_moving_btn"))
        if hasattr(self, "btn_mode_hotpad"):
            self.btn_mode_hotpad.config(text=self.tr("mode_hotpad_btn"))
        self._sync_mode_buttons()
        if hasattr(self, "lbl_sub_exec"):
            self.lbl_sub_exec.config(text=self.tr("sub_exec"))

        self.btn_start.config(text=self.tr("btn_start"))
        self.btn_quick_start.config(text=self.tr("btn_quick"))
        self.btn_stop.config(text=self.tr("btn_stop"))
        self.lbl_sec3.config(text=self.tr("sec3_title"))
        if hasattr(self, "badge_sec3") and self.badge_sec3:
            self.badge_sec3.config(text=self.tr("badge_log"))

        if not self.is_running:
            self.progress_lbl.config(text=self.tr("prog_idle", done=self.completed_videos, total=len(self.video_data)))


    def _refresh_kpi_cards(self):
        self.kpi_vars["videos"].set(self.tr("kpi_vid_val", n=len(self.video_data)))
        if self.var_hotpad_mode.get():
            cutoff_txt = str(self.var_hotpad_cutoff.get() or "30.0").strip()
            self.kpi_vars["calib"].set(f"Hotpad (Cutoff: {cutoff_txt}s)")
            self.kpi_vars["engine"].set(
                "Hotpad (DLC TopView)" if self.var_hotpad_use_dlc.get() else "Hotpad (OpenCV)"
            )
        elif self.var_moving_camera.get():
            lm_path = self.var_ladder_model_path.get().strip() if getattr(self, "var_ladder_model_path", None) is not None else ""
            if lm_path:
                lm_name = os.path.basename(lm_path)
                self.kpi_vars["calib"].set(f"Mozgó kamera ({lm_name})" if self.lang == "hu" else f"Moving Camera ({lm_name})")
            else:
                self.kpi_vars["calib"].set("Mozgó kamera (.MTS)" if self.lang == "hu" else "Moving Camera (.MTS)")
            self.kpi_vars["engine"].set("Panorama + Overhead Drift")
        else:
            if self.saved_geometry:
                g = self.saved_geometry
                self.kpi_vars["calib"].set(self.tr("kpi_cal_active", w=g["rw"], h=g["rh"]))
            else:
                self.kpi_vars["calib"].set(self.tr("kpi_cal_none"))
            if getattr(self.hybrid_locator, "is_rodent_pose", False):
                self.kpi_vars["engine"].set(f"YOLOv8 9-Pt Rodent AI ({self.hybrid_locator.device.upper()})")
            elif self.hybrid_locator.yolo_model is not None:
                self.kpi_vars["engine"].set(f"YOLO AI ({self.hybrid_locator.device.upper()}) + OpenCV")
            else:
                self.kpi_vars["engine"].set("9-Pt Skeleton + Curved Fault")

        if self.gpu_available and self.var_use_gpu.get():
            self.kpi_vars["dlc"].set(f"Aktív: {self.gpu_device_name}" if self.lang == "hu" else f"Active: {self.gpu_device_name}")
        else:
            self.kpi_vars["dlc"].set("CPU mód" if self.lang == "hu" else "CPU Mode")


    _refresh_kpi_summary = _refresh_kpi_cards


    def train_ai_pose_from_gui(self):
        if self.is_running:
            return
        if not self.video_data:
            messagebox.showwarning(self.tr("msg_no_vid_title"), self.tr("msg_no_vid_body"))
            return
        self.open_training_preview_window()


    def open_training_preview_window(self):
        """
        Interactive Rodent AI Training & Dataset Preview Studio:
        - Asynchronously harvests candidate frames with bounding boxes and anatomical keypoints.
        - Split-view laboratory workstation GUI with interactive zoom/pan canvas.
        - Ground truth BBox, contour mask, snout, torso, tail, and paw skeleton overlays.
        - Frame exclusion toggle to prune imperfect crops before fine-tuning.
        - Live training progress bar and console feedback.
        - Post-training verification mode: runs the newly fine-tuned model on preview crops in real time.
        """
        P = self.PALETTE
        preview_win = tk.Toplevel(self.root)
        preview_win.title(f"{APP_NAME} — {self.tr('train_preview_title')}")
        try:
            sw = preview_win.winfo_screenwidth()
            sh = preview_win.winfo_screenheight()
            pw = min(1240, max(740, sw - 60))
            ph = min(820, max(580, sh - 80))
            preview_win.geometry(f"{pw}x{ph}")
        except tk.TclError:
            preview_win.geometry("1240x820")
        preview_win.minsize(680, 520)
        preview_win.configure(bg=P["bg_main"])
        preview_win.transient(self.root)
        preview_win.grab_set()
        preview_win.lift()
        preview_win.focus_force()

        # Top Header Banner
        top_banner = tk.Frame(preview_win, bg=P["bg_card"], padx=18, pady=10, highlightthickness=1, highlightbackground=P["border"])
        top_banner.pack(side="top", fill="x")
        tk.Label(
            top_banner,
            text=self.tr("train_preview_title"),
            bg=P["bg_card"], fg=P["text_main"], font=(self.ui_font, 13, "bold"), anchor="w"
        ).pack(anchor="w", fill="x")
        lbl_banner_sub = tk.Label(
            top_banner,
            text=self.tr("train_preview_banner"),
            bg=P["bg_card"], fg=P["text_muted"], font=(self.ui_font, 9),
            anchor="w", justify="left"
        )
        lbl_banner_sub.pack(anchor="w", fill="x", pady=(2, 0))

        # Main Body (Grid with Split / Stacked responsive modes)
        body = tk.Frame(preview_win, bg=P["bg_main"], padx=14, pady=10)
        body.pack(side="top", fill="both", expand=True)

        # Left Column: Dataset Inspection & Canvas
        left_outer, left_panel, _, _ = self._create_section_card(
            body, self.tr("preview_inspector_title"), P["teal"], self.tr("badge_inspector")
        )
        left_outer.pack_propagate(False)

        # Left Nav Bar: responsive grid
        nav_box = tk.Frame(left_panel, bg=P["bg_card"])
        nav_box.pack(side="top", fill="x", pady=(0, 6))

        nav_row1 = tk.Frame(nav_box, bg=P["bg_card"])
        nav_row1.pack(fill="x", pady=(0, 4))

        nav_row2 = tk.Frame(nav_box, bg=P["bg_card"])
        nav_row2.pack(fill="x")

        samples_list = []
        current_idx = [0]
        view_state = {"zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0, "drag_start": None}
        photo_ref = [None]
        harvest_stop_event = threading.Event()
        train_stop_event = threading.Event()

        var_zoom_rodent = tk.BooleanVar(value=True)
        var_show_ai = tk.BooleanVar(value=True)

        btn_prev = ttk.Button(nav_row1, text=self.tr("btn_prev_sample"), style="Ghost.TButton", takefocus=False)
        lbl_counter = tk.Label(
            nav_row1, text=self.tr("lbl_sample_counter", cur=0, tot=0), bg=P["bg_card"], fg=P["text_main"],
            font=(self.mono_font, 10, "bold"), width=14, anchor="center"
        )
        btn_next = ttk.Button(nav_row1, text=self.tr("btn_next_sample"), style="Ghost.TButton", takefocus=False)
        btn_exclude = ttk.Button(nav_row1, text=self.tr("btn_exclude_sample"), style="Ghost.TButton", takefocus=False)
        btn_auto_clean = ttk.Button(nav_row1, text=self.tr("btn_auto_clean"), style="Ghost.TButton", takefocus=False)
        ToolTip(btn_auto_clean, lambda: self.tr("tt_auto_clean"))
        btn_rescan = ttk.Button(nav_row1, text=self.tr("btn_rescan_samples"), style="Ghost.TButton", takefocus=False)
        ToolTip(btn_rescan, lambda: self.tr("tt_rescan_samples"))

        nav_mode_state = [None]

        def _apply_nav_layout(mode):
            if nav_mode_state[0] == mode:
                return
            nav_mode_state[0] = mode
            for w in (btn_prev, lbl_counter, btn_next, btn_exclude, btn_auto_clean, btn_rescan):
                w.grid_forget()
            if mode == "1row":
                for c in range(7):
                    nav_row1.grid_columnconfigure(c, weight=1 if c == 5 else 0)
                btn_prev.grid(row=0, column=0, sticky="w", padx=(0, 4))
                lbl_counter.grid(row=0, column=1, padx=4)
                btn_next.grid(row=0, column=2, sticky="w", padx=(0, 8))
                btn_exclude.grid(row=0, column=3, sticky="w", padx=(0, 6))
                btn_auto_clean.grid(row=0, column=4, sticky="w", padx=(0, 6))
                btn_rescan.grid(row=0, column=6, sticky="e")
            else:
                for c in range(3):
                    nav_row1.grid_columnconfigure(c, weight=1)
                for c in range(3, 7):
                    nav_row1.grid_columnconfigure(c, weight=0)
                btn_prev.grid(row=0, column=0, sticky="ew", padx=(0, 4), pady=(0, 4))
                lbl_counter.grid(row=0, column=1, sticky="ew", padx=4, pady=(0, 4))
                btn_next.grid(row=0, column=2, sticky="ew", padx=(4, 0), pady=(0, 4))
                btn_exclude.grid(row=1, column=0, sticky="ew", padx=(0, 4))
                btn_auto_clean.grid(row=1, column=1, sticky="ew", padx=4)
                btn_rescan.grid(row=1, column=2, sticky="ew", padx=(4, 0))

        _apply_nav_layout("1row")

        chk_zoom = tk.Checkbutton(
            nav_row2, text=self.tr("chk_zoom_rodent"), variable=var_zoom_rodent,
            bg=P["bg_card"], fg=P["text_main"], selectcolor=P["bg_main"],
            activebackground=P["bg_card"], activeforeground=P["text_main"],
            font=(self.ui_font, 9)
        )
        chk_zoom.pack(side="left", padx=(0, 12))

        chk_ai = tk.Checkbutton(
            nav_row2, text=self.tr("chk_show_ai"), variable=var_show_ai,
            bg=P["bg_card"], fg=P["text_main"], selectcolor=P["bg_main"],
            activebackground=P["bg_card"], activeforeground=P["text_main"],
            font=(self.ui_font, 9)
        )
        chk_ai.pack(side="left")

        # Manual Annotation & Keypoint Labeling Bar (2-tier so hover hint never shifts tool buttons!)
        annot_box = tk.Frame(left_panel, bg=P["bg_card"], padx=6, pady=4, highlightthickness=1, highlightbackground=P["border"])
        annot_box.pack(side="top", fill="x", pady=(0, 6))

        annot_tools_row = tk.Frame(annot_box, bg=P["bg_card"])
        annot_tools_row.pack(fill="x")

        lbl_annot_title = tk.Label(
            annot_tools_row, text=self.tr("lbl_annot_tool_title"),
            bg=P["bg_card"], fg=P["blue"], font=(self.ui_font, 9, "bold")
        )

        var_annot_tool = tk.StringVar(value="pan")
        var_auto_advance = tk.BooleanVar(value=True)
        tool_btns = {}
        current_transform = {}

        def _update_tool_buttons():
            curr = var_annot_tool.get()
            for key, btn in tool_btns.items():
                if key == curr:
                    btn.config(relief="solid", bd=2, bg=P["bg_panel"])
                else:
                    btn.config(relief="flat", bd=1, bg=P["bg_main"])
            if curr == "pan":
                canvas_view.config(cursor="fleur")
            else:
                canvas_view.config(cursor="crosshair")

        def _set_tool(tool_key):
            var_annot_tool.set(tool_key)
            _update_tool_buttons()

        tools_data = [
            ("pan", self.tr("tool_pan"), P["text_muted"]),
            ("fore_paw_pt", self.tr("tool_forepaw"), P["emerald"]),
            ("hind_paw_pt", self.tr("tool_hindpaw"), "#7E22CE"),
            ("nose_pt", self.tr("tool_nose"), P["danger"]),
            ("tail_base", self.tr("tool_tail"), P["blue"]),
        ]

        tool_btn_list = []
        for t_key, t_txt, t_fg in tools_data:
            b = tk.Button(
                annot_tools_row, text=t_txt, font=(self.ui_font, 8, "bold"),
                bg=P["bg_main"], fg=t_fg, activebackground=P["bg_panel"],
                activeforeground=t_fg, padx=6, pady=2, bd=1,
                command=lambda k=t_key: _set_tool(k)
            )
            tool_btns[t_key] = b
            tool_btn_list.append(b)

        chk_advance = tk.Checkbutton(
            annot_tools_row, text=self.tr("chk_auto_advance"), variable=var_auto_advance,
            bg=P["bg_card"], fg=P["text_main"], selectcolor=P["bg_main"],
            activebackground=P["bg_card"], activeforeground=P["cyan"],
            font=(self.ui_font, 8)
        )

        btn_clear_pts = tk.Button(
            annot_tools_row, text=self.tr("btn_clear_pts"), font=(self.ui_font, 8),
            bg=P["bg_panel"], fg=P["danger"], activebackground=P["bg_main"],
            activeforeground=P["danger"], padx=5, pady=2, bd=1,
            command=lambda: _clear_current_sample_points()
        )
        ToolTip(btn_clear_pts, lambda: self.tr("tt_clear_pts"))

        annot_mode_state = [None]

        def _apply_annot_layout(mode):
            if annot_mode_state[0] == mode:
                return
            annot_mode_state[0] = mode
            for w in [lbl_annot_title, *tool_btn_list, chk_advance, btn_clear_pts]:
                w.grid_forget()
            if mode == "1row":
                for c in range(9):
                    annot_tools_row.grid_columnconfigure(c, weight=1 if c == 7 else 0)
                lbl_annot_title.grid(row=0, column=0, sticky="w", padx=(2, 6))
                for idx, b in enumerate(tool_btn_list):
                    b.grid(row=0, column=idx + 1, sticky="w", padx=2)
                chk_advance.grid(row=0, column=6, sticky="w", padx=(6, 2))
                btn_clear_pts.grid(row=0, column=8, sticky="e", padx=2)
            else:
                for c in range(5):
                    annot_tools_row.grid_columnconfigure(c, weight=1)
                for c in range(5, 9):
                    annot_tools_row.grid_columnconfigure(c, weight=0)
                for idx, b in enumerate(tool_btn_list):
                    b.grid(row=0, column=idx, sticky="ew", padx=2, pady=(0, 3))
                lbl_annot_title.grid(row=1, column=0, columnspan=2, sticky="w", padx=(2, 4))
                chk_advance.grid(row=1, column=2, columnspan=2, sticky="w", padx=2)
                btn_clear_pts.grid(row=1, column=4, sticky="e", padx=2)

        _apply_annot_layout("1row")

        lbl_annot_hint = tk.Label(
            annot_box, text=self.tr("lbl_annot_hint_default"),
            bg=P["bg_card"], fg=P["text_muted"], font=(self.ui_font, 8), anchor="w"
        )
        lbl_annot_hint.pack(fill="x", padx=2, pady=(3, 0))

        # Pack bottom scrubber & telemetry bar at side="bottom" FIRST so they never get clipped!
        slider_var = tk.DoubleVar(value=1.0)
        slider_samples = ttk.Scale(left_panel, from_=1.0, to=1.0, variable=slider_var, orient="horizontal")
        slider_samples.pack(side="bottom", fill="x")

        lbl_sample_info = tk.Label(
            left_panel,
            text=self.tr("status_harvesting"),
            bg=P["bg_card"], fg=P["cyan"], font=(self.mono_font, 9),
            anchor="w", padx=8, pady=4, highlightthickness=1, highlightbackground=P["border"]
        )
        lbl_sample_info.pack(side="bottom", fill="x", pady=(0, 6))

        # Canvas View fills remaining center space
        canvas_view = tk.Canvas(left_panel, bg=P["bg_main"], highlightthickness=1, highlightbackground=P["border"], cursor="crosshair")
        canvas_view.pack(side="top", fill="both", expand=True, pady=(0, 6))

        # Right Column: Training Dashboard (Zero-jitter with pack_propagate(False))
        right_outer, right_panel, _, _ = self._create_section_card(
            body, self.tr("preview_trainer_title"), P["emerald"], self.tr("badge_trainer")
        )
        right_outer.pack_propagate(False)

        # Pack Close button at side="bottom" FIRST so it is always visible
        btn_close = ttk.Button(right_panel, text=self.tr("btn_close"), command=preview_win.destroy, style="Ghost.TButton")
        btn_close.pack(fill="x", side="bottom", pady=(4, 0))

        # Telemetry Card
        t_card = tk.LabelFrame(
            right_panel, text=f"📊 {self.tr('lbl_ds_telemetry')}",
            bg=P["bg_card"], fg=P["text_muted"], font=(self.ui_font, 9, "bold"),
            padx=10, pady=6, highlightthickness=1, highlightbackground=P["border"]
        )
        t_card.pack(side="top", fill="x", pady=(0, 8))

        def _make_t_row(parent, label_text, default_val, val_fg=P["text_main"]):
            row = tk.Frame(parent, bg=P["bg_card"])
            row.pack(fill="x", pady=1)
            tk.Label(row, text=label_text, bg=P["bg_card"], fg=P["text_muted"], font=(self.ui_font, 8)).pack(side="left")
            val_lbl = tk.Label(row, text=str(default_val), bg=P["bg_card"], fg=val_fg, font=(self.mono_font, 9, "bold"))
            val_lbl.pack(side="right")
            return val_lbl

        lbl_tot_val = _make_t_row(t_card, self.tr("lbl_tot_samples"), "0")
        lbl_act_val = _make_t_row(t_card, self.tr("lbl_act_samples"), "0", val_fg=P["emerald"])
        lbl_excl_val = _make_t_row(t_card, self.tr("lbl_excl_samples"), "0", val_fg=P["danger"])
        _make_t_row(t_card, self.tr("lbl_src_videos"), str(len(self.video_data)))

        # Hyperparameters Card
        p_card = tk.LabelFrame(
            right_panel, text=f"⚙ {self.tr('lbl_train_params')}",
            bg=P["bg_card"], fg=P["text_muted"], font=(self.ui_font, 9, "bold"),
            padx=10, pady=6, highlightthickness=1, highlightbackground=P["border"]
        )
        p_card.pack(side="top", fill="x", pady=(0, 8))

        ep_row = tk.Frame(p_card, bg=P["bg_card"])
        ep_row.pack(fill="x", pady=2)
        tk.Label(ep_row, text=self.tr("lbl_epochs"), bg=P["bg_card"], fg=P["text_muted"], font=(self.ui_font, 8)).pack(side="left")
        var_epochs = tk.StringVar(value="10")
        spin_ep = tk.Spinbox(
            ep_row, from_=3, to=50, textvariable=var_epochs, width=5,
            bg=P["bg_main"], fg=P["text_main"], font=(self.mono_font, 9, "bold"),
            highlightthickness=1, highlightbackground=P["border"]
        )
        spin_ep.pack(side="right")

        detected_dev = get_optimal_compute_device()["name"]

        _make_t_row(p_card, self.tr("lbl_device"), detected_dev, val_fg=P["cyan"])
        _make_t_row(p_card, self.tr("lbl_img_size"), "256×256 px")
        _make_t_row(p_card, self.tr("lbl_model_type"), self.tr("val_model_type"))

        # Execution Card
        exec_card = tk.LabelFrame(
            right_panel, text=f"🚀 {self.tr('btn_start_training')}",
            bg=P["bg_card"], fg=P["text_muted"], font=(self.ui_font, 9, "bold"),
            padx=10, pady=6, highlightthickness=1, highlightbackground=P["border"]
        )
        exec_card.pack(side="top", fill="both", expand=True, pady=(0, 4))

        btn_train = ttk.Button(exec_card, text=self.tr("btn_start_training"), style="Emerald.TButton")
        btn_train.pack(side="top", fill="x", pady=(0, 6))

        prog_bar = ttk.Progressbar(exec_card, orient="horizontal", mode="determinate")
        prog_bar.pack(side="top", fill="x", pady=(0, 6))

        lbl_prog_status = tk.Label(
            exec_card, text=self.tr("status_waiting_samples"), bg=P["bg_card"], fg=P["text_muted"],
            font=(self.ui_font, 8), anchor="w", wraplength=310, justify="left"
        )
        lbl_prog_status.pack(side="top", fill="x", pady=(0, 4))

        btn_test = ttk.Button(exec_card, text=self.tr("btn_test_model"), style="Ghost.TButton")
        btn_test.pack(side="bottom", fill="x", pady=(4, 0))

        txt_log = tk.Text(
            exec_card, height=4, bg=P["bg_main"], fg=P["text_muted"],
            font=(self.mono_font, 8), highlightthickness=1, highlightbackground=P["border"],
            wrap="word"
        )
        txt_log.pack(side="top", fill="both", expand=True)

        preview_layout_state = {"mode": None, "last_w": 0}

        def _apply_preview_body_layout(mode, win_w):
            right_w = min(355, max(310, int(win_w * 0.30)))
            if preview_layout_state["mode"] != mode:
                preview_layout_state["mode"] = mode
                left_outer.grid_forget()
                right_outer.grid_forget()
                if mode == "split":
                    body.grid_rowconfigure(0, weight=1, minsize=260)
                    body.grid_rowconfigure(1, weight=0, minsize=0)
                    body.grid_columnconfigure(0, weight=1, minsize=360)
                    body.grid_columnconfigure(1, weight=0, minsize=right_w)
                    right_outer.config(width=right_w)
                    left_outer.grid(row=0, column=0, sticky="nsew", padx=(0, 10), pady=0)
                    right_outer.grid(row=0, column=1, sticky="nsew", padx=0, pady=0)
                else:
                    body.grid_rowconfigure(0, weight=3, minsize=240)
                    body.grid_rowconfigure(1, weight=2, minsize=210)
                    body.grid_columnconfigure(0, weight=1, minsize=280)
                    body.grid_columnconfigure(1, weight=0, minsize=0)
                    right_outer.config(width=max(280, win_w - 28))
                    left_outer.grid(row=0, column=0, sticky="nsew", padx=0, pady=(0, 8))
                    right_outer.grid(row=1, column=0, sticky="nsew", padx=0, pady=0)
            elif mode == "split":
                cur_min = body.grid_columnconfigure(1).get("minsize", 0)
                if abs(right_w - cur_min) >= 6:
                    body.grid_columnconfigure(1, weight=0, minsize=right_w)
                    right_outer.config(width=right_w)

        _apply_preview_body_layout("split", 1240)

        def _on_preview_win_configure(event=None):
            if event is not None and event.widget is not preview_win:
                return
            w = preview_win.winfo_width()
            if w <= 100 or abs(w - preview_layout_state["last_w"]) < 4:
                return
            preview_layout_state["last_w"] = w
            lbl_banner_sub.config(wraplength=max(260, w - 40))

            target_mode = preview_layout_state["mode"] or "split"
            if target_mode == "split" and w < 850:
                target_mode = "stacked"
            elif target_mode == "stacked" and w >= 880:
                target_mode = "split"
            _apply_preview_body_layout(target_mode, w)

            left_avail_w = (w - 28) if target_mode == "stacked" else (w - min(355, max(310, int(w * 0.30))) - 40)
            if nav_mode_state[0] == "1row" and left_avail_w < 620:
                _apply_nav_layout("2row")
            elif nav_mode_state[0] == "2row" and left_avail_w >= 645:
                _apply_nav_layout("1row")

            if annot_mode_state[0] == "1row" and left_avail_w < 700:
                _apply_annot_layout("2row")
            elif annot_mode_state[0] == "2row" and left_avail_w >= 725:
                _apply_annot_layout("1row")

        preview_win.bind("<Configure>", _on_preview_win_configure)

        def _render_current_sample():
            if not preview_win.winfo_exists():
                return
            if not samples_list or current_idx[0] < 0 or current_idx[0] >= len(samples_list):
                canvas_view.delete("all")
                cw = max(120, canvas_view.winfo_width())
                ch = max(100, canvas_view.winfo_height())
                canvas_view.create_text(
                    cw // 2, ch // 2,
                    text=self.tr("train_searching_canvas"),
                    fill=P["text_muted"], font=(self.ui_font, 11, "bold"),
                    width=max(100, cw - 24)
                )
                return

            sample = samples_list[current_idx[0]]
            
            
            crop, mask = unpack_sample_images(sample)
            if crop is None:
                return
            ch_img, cw_img = crop.shape[:2]
            vis = crop.copy()

            
            f_y = sample.get("fault_y_local", int(ch_img * 0.6))
            cv2.line(vis, (0, f_y), (cw_img, f_y), (60, 70, 85), 1, cv2.LINE_AA)

            # 2. Contour silhouette
            if mask is not None:
                cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(vis, cnts, -1, (0, 230, 255), 1, cv2.LINE_AA)

            # 3. Ground Truth BBox
            bbox = sample.get("bbox")
            if bbox:
                bx, by, bw, bh = bbox
                cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (16, 185, 129), 2)
                cv2.putText(vis, "Target BBox", (bx, max(14, by - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (16, 185, 129), 1, cv2.LINE_AA)

            # 4. Skeleton & Anatomy
            anat = sample.get("anatomy")
            if anat:
                spine = anat.get("spine_chain", [])
                for i in range(len(spine) - 1):
                    cv2.line(vis, spine[i], spine[i+1], (6, 182, 212), 2, cv2.LINE_AA)
                tcx, tcy = int(anat.get("torso_cx", 0)), int(anat.get("torso_cy", 0))
                if tcx > 0 and tcy > 0:
                    cv2.circle(vis, (tcx, tcy), 5, (245, 158, 11), -1)
                    cv2.putText(vis, "TORSO", (tcx - 18, tcy - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (245, 158, 11), 1)

                keypoint_specs = [
                    ("fore_paw_pt", (16, 235, 129), "🐾 MELLSŐ MANCS (KÉZI)", (16, 185, 129), "FOREPAW"),
                    ("hind_paw_pt", (210, 85, 247), "🐾 HÁTSÓ MANCS (KÉZI)", (168, 85, 247), "HINDPAW"),
                    ("nose_pt", (0, 0, 255), "🔴 ORR (KÉZI)", (239, 68, 68), "NOSE"),
                    ("tail_base", (255, 140, 0), "🔵 FAROKTŐ (KÉZI)", (59, 130, 246), "TAIL"),
                ]
                for k_name, man_col, man_label, auto_col, auto_label in keypoint_specs:
                    pt = anat.get(k_name)
                    if pt:
                        pt_int = (int(pt[0]), int(pt[1]))
                        if anat.get(f"{k_name}_manual", False):
                            cv2.circle(vis, pt_int, 9, man_col, 2, cv2.LINE_AA)
                            cv2.circle(vis, pt_int, 4, man_col, -1, cv2.LINE_AA)
                            cv2.circle(vis, pt_int, 1, (255, 255, 255), -1, cv2.LINE_AA)
                            cv2.line(vis, (pt_int[0] - 12, pt_int[1]), (pt_int[0] + 12, pt_int[1]), man_col, 1, cv2.LINE_AA)
                            cv2.line(vis, (pt_int[0], pt_int[1] - 12), (pt_int[0], pt_int[1] + 12), man_col, 1, cv2.LINE_AA)
                            cv2.putText(vis, man_label, (pt_int[0] + 10, max(14, pt_int[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, man_col, 1, cv2.LINE_AA)
                        else:
                            cv2.circle(vis, pt_int, 4 if "paw" in k_name else 5, auto_col, -1)
                            if auto_label in ("NOSE", "TAIL"):
                                shift_x = 6 if auto_label == "NOSE" else -34
                                cv2.putText(vis, auto_label, (pt_int[0] + shift_x, pt_int[1] + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.38, auto_col, 1)

            # 5. AI Predicted Box & Specialized Paws (ONLY displayed on active, non-excluded samples!)
            if var_show_ai.get() and not sample.get("excluded", False):
                if sample.get("ai_pred_bbox"):
                    px, py, pw, ph, conf = sample["ai_pred_bbox"]
                    cv2.rectangle(vis, (px, py), (px + pw, py + ph), (236, 72, 153), 2)
                    cv2.putText(vis, f"AI: {conf*100:.1f}%", (px, max(14, py - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (236, 72, 153), 1, cv2.LINE_AA)

                ai_pose = sample.get("ai_pred_pose")
                if ai_pose:
                    # AI Limb Lines
                    if "shoulder_pt" in ai_pose and "fore_paw_pt" in ai_pose:
                        cv2.line(vis, ai_pose["shoulder_pt"], ai_pose["fore_paw_pt"], (16, 185, 129), 2, cv2.LINE_AA)
                    if "hip_pt" in ai_pose and "hind_paw_pt" in ai_pose:
                        cv2.line(vis, ai_pose["hip_pt"], ai_pose["hind_paw_pt"], (168, 85, 247), 2, cv2.LINE_AA)

                    # Forepaw badge
                    fp = ai_pose.get("fore_paw_pt")
                    if fp:
                        fp_c = ai_pose.get("fore_paw_pt_conf", 1.0)
                        cv2.circle(vis, fp, 7, (16, 185, 129), 2, cv2.LINE_AA)
                        cv2.circle(vis, fp, 3, (16, 185, 129), -1)
                        cv2.putText(vis, f"🐾 FOREPAW {fp_c*100:.0f}%", (fp[0] + 8, fp[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (16, 185, 129), 1, cv2.LINE_AA)

                    # Hindpaw badge
                    hp = ai_pose.get("hind_paw_pt")
                    if hp:
                        hp_c = ai_pose.get("hind_paw_pt_conf", 1.0)
                        cv2.circle(vis, hp, 7, (168, 85, 247), 2, cv2.LINE_AA)
                        cv2.circle(vis, hp, 3, (168, 85, 247), -1)
                        cv2.putText(vis, f"🐾 HINDPAW {hp_c*100:.0f}%", (hp[0] + 8, hp[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (168, 85, 247), 1, cv2.LINE_AA)

            # 6. Excluded Banner & Warning Overlay
            if sample.get("excluded", False):
                red_tint = np.zeros_like(vis)
                red_tint[:, :] = (20, 20, 140)
                vis = cv2.addWeighted(vis, 0.62, red_tint, 0.38, 0)
                cv2.rectangle(vis, (8, 8), (430, 42), (20, 20, 190), -1)
                cv2.putText(vis, "🚫 KIZÁRVA — A MODELL NEM HASZNÁLJA", (14, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2, cv2.LINE_AA)

            # Focus on rodent if toggled
            if var_zoom_rodent.get() and bbox:
                bx, by, bw, bh = bbox
                margin_x = max(80, int(bw * 0.7))
                margin_y = max(40, int(bh * 0.6))
                c_x1 = max(0, bx - margin_x)
                c_y1 = max(0, by - margin_y)
                c_x2 = min(cw_img, bx + bw + margin_x)
                c_y2 = min(ch_img, by + bh + margin_y)
                disp = vis[c_y1:c_y2, c_x1:c_x2]
            else:
                c_x1, c_y1 = 0, 0
                disp = vis

            # Zoom & Pan
            z = view_state["zoom"]
            if z > 1.01:
                vh, vw = disp.shape[0] / z, disp.shape[1] / z
                cx = float(disp.shape[1] * 0.5 + view_state["pan_x"])
                cy = float(disp.shape[0] * 0.5 + view_state["pan_y"])
                x1 = int(np.clip(cx - vw * 0.5, 0, disp.shape[1] - vw))
                y1 = int(np.clip(cy - vh * 0.5, 0, disp.shape[0] - vh))
                disp = disp[y1:y1 + int(vh), x1:x1 + int(vw)]
            else:
                x1, y1 = 0, 0

            cw = max(120, canvas_view.winfo_width())
            ch = max(100, canvas_view.winfo_height())
            scale = min(cw / float(disp.shape[1]), ch / float(disp.shape[0]))
            tw = max(10, int(disp.shape[1] * scale))
            th = max(10, int(disp.shape[0] * scale))

            current_transform["c_x1"] = c_x1
            current_transform["c_y1"] = c_y1
            current_transform["disp_x1"] = x1
            current_transform["disp_y1"] = y1
            current_transform["scale"] = scale
            current_transform["offset_x"] = (cw - tw) // 2
            current_transform["offset_y"] = (ch - th) // 2
            current_transform["tw"] = tw
            current_transform["th"] = th
            current_transform["cw_img"] = cw_img
            current_transform["ch_img"] = ch_img

            resized = cv2.resize(disp, (tw, th), interpolation=cv2.INTER_LINEAR)
            ok, buf = cv2.imencode(".ppm", resized)
            if ok:
                photo = tk.PhotoImage(data=buf.tobytes())
                photo_ref[0] = photo
                canvas_view.delete("all")
                canvas_view.create_image(cw // 2, ch // 2, image=photo, anchor="center")

            # Update Telemetry & Counts
            s_idx = current_idx[0] + 1
            tot = len(samples_list)
            lbl_counter.config(text=self.tr("lbl_sample_counter", cur=s_idx, tot=tot))
            slider_samples.config(to=max(1, tot))
            slider_var.set(s_idx)

            v_name = sample.get("video_name", "")
            f_num = sample.get("f_idx", 0)
            sec_val = sample.get("sec", 0.0)
            area_val = sample.get("area", 0)
            bw_val, bh_val = sample.get("bbox", (0, 0, 0, 0))[2:4]
            is_ex = sample.get("excluded", False)

            status_str = self.tr("sample_status_excluded") if is_ex else self.tr("sample_status_valid")
            status_fg = P["danger"] if is_ex else P["emerald"]
            lbl_sample_info.config(
                text=f"{v_name} | #{f_num} ({sec_val:.2f}s) | {area_val:,} px | {bw_val}×{bh_val} px | {status_str}",
                fg=status_fg
            )

            btn_exclude.config(
                text=self.tr("btn_include_sample") if is_ex else self.tr("btn_exclude_sample"),
                style="Emerald.TButton" if is_ex else "Ghost.TButton"
            )

            act_count = sum(1 for s in samples_list if not s.get("excluded", False))
            ex_count = len(samples_list) - act_count
            lbl_tot_val.config(text=str(len(samples_list)))
            lbl_act_val.config(text=str(act_count))
            lbl_excl_val.config(text=str(ex_count))

        def _on_sample_harvested(sample, total_collected):
            def _gui_add():
                if not preview_win.winfo_exists():
                    return
                samples_list.append(sample)
                lbl_tot_val.config(text=str(len(samples_list)))
                lbl_act_val.config(text=str(sum(1 for s in samples_list if not s.get("excluded", False))))
                if len(samples_list) == 1:
                    current_idx[0] = 0
                    _render_current_sample()
                else:
                    s_idx = current_idx[0] + 1
                    lbl_counter.config(text=self.tr("lbl_sample_counter", cur=s_idx, tot=len(samples_list)))
                    slider_samples.config(to=len(samples_list))
            preview_win.after(0, _gui_add)

        is_busy = [False]

        def _set_controls_busy(busy):
            is_busy[0] = bool(busy)
            st = "disabled" if busy else "normal"
            for w in (btn_train, btn_rescan, btn_test):
                if w.winfo_exists():
                    w.config(state=st)

        def _start_harvest():
            if is_busy[0]:
                return
            samples_list.clear()
            current_idx[0] = 0
            canvas_view.delete("all")
            lbl_sample_info.config(text=self.tr("status_harvesting"), fg=P["cyan"])
            lbl_prog_status.config(text=self.tr("train_searching_status"), fg=P["text_muted"])
            _set_controls_busy(True)

            def _worker():
                try:
                    harvest_stop_event.clear()
                    self.dlc_addon.harvest_training_samples(
                        self,
                        max_samples_per_video=45,
                        progress_cb=_on_sample_harvested,
                        stop_event=harvest_stop_event
                    )
                finally:
                    def _done():
                        if not preview_win.winfo_exists():
                            return
                        _set_controls_busy(False)
                        if samples_list:
                            lbl_sample_info.config(text=self.tr("status_ready"), fg=P["emerald"])
                            lbl_prog_status.config(text=self.tr("train_samples_ready_status", n=len(samples_list)), fg=P["emerald"])
                            _render_current_sample()
                        else:
                            btn_train.config(state="disabled")
                            lbl_sample_info.config(text=self.tr("train_no_samples_warn"), fg=P["amber"])
                            lbl_prog_status.config(text=self.tr("train_insufficient_samples"), fg=P["amber"])
                    preview_win.after(0, _done)

            threading.Thread(target=_worker, daemon=True).start()

        def _start_training():
            if is_busy[0]:
                return
            active_cnt = sum(1 for s in samples_list if not s.get("excluded", False))
            excl_cnt = len(samples_list) - active_cnt
            if active_cnt < 6:
                messagebox.showwarning(
                    APP_NAME,
                    self.tr("train_min_samples_msg", act=active_cnt, excl=excl_cnt),
                    parent=preview_win
                )
                return

            try:
                ep_val = int(var_epochs.get())
            except ValueError:
                ep_val = 10

            _set_controls_busy(True)
            prog_bar["value"] = 0
            lbl_prog_status.config(text=self.tr("train_preparing_status"), fg=P["cyan"])
            samples_snapshot = list(samples_list)

            def _log_append(text):
                def _gui_log():
                    if preview_win.winfo_exists():
                        txt_log.insert("end", str(text) + "\n")
                        txt_log.see("end")
                preview_win.after(0, _gui_log)

            def _train_progress(pct, text):
                def _gui_upd():
                    if preview_win.winfo_exists():
                        prog_bar["value"] = pct
                        lbl_prog_status.config(text=text, fg=P["cyan"] if pct < 100 else P["emerald"])
                        txt_log.insert("end", f"[{pct:.0f}%] {text}\n")
                        txt_log.see("end")
                preview_win.after(0, _gui_upd)

            def _train_worker():
                try:
                    _log_append(f"🧠 [Paw AI Tréning] Betanítás indítása: {active_cnt} aktív minta felhasználásával ({excl_cnt} kizárt minta mellőzve)...")
                    target = self.dlc_addon.train_rodent_pose_from_samples(
                        self, samples_snapshot, epochs=ep_val, progress_cb=_train_progress, stop_event=train_stop_event
                    )
                    if target and os.path.exists(target):
                        _log_append(f"✅ Siker! Modell mentve: {os.path.basename(target)}")
                        _log_append(f"🔍 Betanított modell tesztelése a {active_cnt} aktív mintán...")
                        det_cnt, act_cnt = self.dlc_addon.test_model_on_samples(target, samples_snapshot)
                        omitted_cnt = len(samples_snapshot) - act_cnt
                        _log_append(f"✔ Detektálva {det_cnt} / {act_cnt} aktív mintán! ({omitted_cnt} kizárt minta kihagyva)")
                        def _success_gui():
                            if preview_win.winfo_exists():
                                var_show_ai.set(True)
                                _render_current_sample()
                                messagebox.showinfo(
                                    APP_NAME,
                                    f"✅ Egyéni Rodent Paw Pose AI sikeresen betanítva és aktiválva!\n\n"
                                    f"Modell: {os.path.basename(target)} (9-pontos Mancs & Tartás modell)\n"
                                    f"Tesztelés: {det_cnt} / {act_cnt} aktív mintán sikeres!\n"
                                    f"Kizárt minták: {omitted_cnt} db kizárt minta TELJESEN mellőzve (sem a tréningbe, sem a tesztelésbe nem került be).\n\n"
                                    f"Az előnézeti képeken zöld színnel látható az elülső mancs (🐾 FOREPAW), és lila színnel a hátulsó mancs (🐾 HINDPAW).",
                                    parent=preview_win
                                )
                        preview_win.after(0, _success_gui)
                    else:
                        _log_append("❌ A betanítás nem hozott létre modellt.")
                finally:
                    def _re_enable():
                        if preview_win.winfo_exists():
                            _set_controls_busy(False)
                    preview_win.after(0, _re_enable)

            threading.Thread(target=_train_worker, daemon=True).start()

        def _test_current_model():
            if is_busy[0]:
                return
            local_pt = None
            for cand in ("mouse_pose_ai.pt", "rodent_detector.pt"):
                safe_pt = os.path.join(engine.SAFE_BASE_DIR, cand)
                res_pt = get_resource_path(cand)
                if os.path.exists(safe_pt) and os.path.exists(res_pt):
                    try:
                        local_pt = safe_pt if os.path.getmtime(safe_pt) >= os.path.getmtime(res_pt) else res_pt
                    except OSError:
                        local_pt = safe_pt
                    break
                elif os.path.exists(safe_pt):
                    local_pt = safe_pt
                    break
                elif os.path.exists(res_pt):
                    local_pt = res_pt
                    break
            if not local_pt:
                messagebox.showinfo(APP_NAME, self.tr("train_no_model_msg"), parent=preview_win)
                return
            _set_controls_busy(True)
            txt_log.insert("end", self.tr("train_testing_log", name=os.path.basename(local_pt)))
            txt_log.see("end")
            samples_snapshot = list(samples_list)

            def _test_worker():
                try:
                    det_cnt, act_cnt = self.dlc_addon.test_model_on_samples(local_pt, samples_snapshot)
                    omitted_cnt = len(samples_snapshot) - act_cnt

                    def _on_test_done():
                        if preview_win.winfo_exists():
                            _set_controls_busy(False)
                            txt_log.insert("end", self.tr("train_test_done_log", det=det_cnt, act=act_cnt, omitted=omitted_cnt))
                            txt_log.see("end")
                            var_show_ai.set(True)
                            _render_current_sample()

                    preview_win.after(0, _on_test_done)
                except Exception as exc:
                    err_msg = str(exc)

                    def _on_test_err():
                        if preview_win.winfo_exists():
                            _set_controls_busy(False)
                            txt_log.insert("end", self.tr("train_test_err_log", err=err_msg))
                            txt_log.see("end")

                    preview_win.after(0, _on_test_err)

            threading.Thread(target=_test_worker, daemon=True).start()

        def _prev_sample(event=None):
            if samples_list:
                current_idx[0] = (current_idx[0] - 1) % len(samples_list)
                view_state["zoom"] = 1.0
                view_state["pan_x"] = 0.0
                view_state["pan_y"] = 0.0
                _render_current_sample()

        def _next_sample(event=None):
            if samples_list:
                current_idx[0] = (current_idx[0] + 1) % len(samples_list)
                view_state["zoom"] = 1.0
                view_state["pan_x"] = 0.0
                view_state["pan_y"] = 0.0
                _render_current_sample()

        def _toggle_exclude(event=None):
            if samples_list and 0 <= current_idx[0] < len(samples_list):
                s = samples_list[current_idx[0]]
                s["excluded"] = not s.get("excluded", False)
                if s["excluded"]:
                    s["ai_pred_bbox"] = None
                    s["ai_pred_pose"] = None
                _render_current_sample()
            return "break"

        def _auto_clean_samples():
            changed = 0
            for s in samples_list:
                # If quality < 65 or aspect < 1.35 or area < 4500
                is_marginal = (s.get("quality", 70) < 65) or (s.get("aspect", 2.0) < 1.35) or (s.get("area", 10000) < 4500)
                if is_marginal and not s.get("excluded", False):
                    s["excluded"] = True
                    s["ai_pred_bbox"] = None
                    s["ai_pred_pose"] = None
                    changed += 1
            _render_current_sample()
            txt_log.insert("end", self.tr("train_auto_clean_log", n=changed))
            txt_log.see("end")

        def _on_slider(val):
            idx = int(round(float(val))) - 1
            if samples_list and 0 <= idx < len(samples_list) and idx != current_idx[0]:
                current_idx[0] = idx
                view_state["zoom"] = 1.0
                view_state["pan_x"] = 0.0
                view_state["pan_y"] = 0.0
                _render_current_sample()

        def _on_wheel(event):
            factor = 1.25 if (getattr(event, "num", None) == 4 or getattr(event, "delta", 0) > 0) else (1.0 / 1.25)
            view_state["zoom"] = float(np.clip(view_state["zoom"] * factor, 1.0, 8.0))
            _render_current_sample()

        def _canvas_to_crop(canvas_x, canvas_y):
            if not current_transform or "scale" not in current_transform:
                return None
            scale = current_transform["scale"]
            ox = current_transform["offset_x"]
            oy = current_transform["offset_y"]
            rx = canvas_x - ox
            ry = canvas_y - oy
            tw = current_transform["tw"]
            th = current_transform["th"]
            if rx < 0 or rx >= tw or ry < 0 or ry >= th:
                return None
            sub_x = rx / scale
            sub_y = ry / scale
            disp_x = current_transform["disp_x1"] + sub_x
            disp_y = current_transform["disp_y1"] + sub_y
            crop_x = current_transform["c_x1"] + disp_x
            crop_y = current_transform["c_y1"] + disp_y
            crop_x = int(np.clip(crop_x, 0, current_transform["cw_img"] - 1))
            crop_y = int(np.clip(crop_y, 0, current_transform["ch_img"] - 1))
            return (crop_x, crop_y)

        def _crop_to_canvas(crop_x, crop_y):
            if not current_transform or "scale" not in current_transform:
                return None
            disp_x = crop_x - current_transform["c_x1"]
            disp_y = crop_y - current_transform["c_y1"]
            sub_x = disp_x - current_transform["disp_x1"]
            sub_y = disp_y - current_transform["disp_y1"]
            scale = current_transform["scale"]
            canvas_x = int(current_transform["offset_x"] + sub_x * scale)
            canvas_y = int(current_transform["offset_y"] + sub_y * scale)
            return (canvas_x, canvas_y)

        def _find_closest_keypoint(canvas_x, canvas_y, max_dist=18):
            if not samples_list or current_idx[0] < 0 or current_idx[0] >= len(samples_list):
                return None, None
            sample = samples_list[current_idx[0]]
            anat = sample.get("anatomy")
            if not anat or not isinstance(anat, dict):
                return None, None
            best_k = None
            best_d = max_dist
            for k in ("fore_paw_pt", "hind_paw_pt", "nose_pt", "tail_base"):
                pt = anat.get(k)
                if pt:
                    cpt = _crop_to_canvas(pt[0], pt[1])
                    if cpt:
                        d = float(np.hypot(canvas_x - cpt[0], canvas_y - cpt[1]))
                        if d < best_d:
                            best_d = d
                            best_k = k
            return best_k, best_d

        def _clear_current_sample_points(event=None):
            if not samples_list or current_idx[0] < 0 or current_idx[0] >= len(samples_list):
                return
            sample = samples_list[current_idx[0]]
            if "anatomy" in sample and isinstance(sample["anatomy"], dict):
                for k in ("fore_paw_pt", "hind_paw_pt", "nose_pt", "tail_base"):
                    sample["anatomy"].pop(k, None)
                    sample["anatomy"].pop(f"{k}_manual", None)
            txt_log.insert("end", "🗑 Minden kézi kulcspont törölve az aktuális mintáról!\n")
            txt_log.see("end")
            _render_current_sample()

        drag_state = {
            "mode": None,          # 'point' or 'pan'
            "target_kpt": None,
            "placed_new": False,
            "pan_start": None,
        }

        names = {
            "fore_paw_pt": "🐾 Mellső mancs",
            "hind_paw_pt": "🐾 Hátsó mancs",
            "nose_pt": "🔴 Orr",
            "tail_base": "🔵 Faroktő"
        }

        def _on_canvas_press(event):
            if not samples_list or current_idx[0] < 0 or current_idx[0] >= len(samples_list):
                return
            sample = samples_list[current_idx[0]]
            if "anatomy" not in sample or not isinstance(sample["anatomy"], dict):
                sample["anatomy"] = {}

            # 1. Grab closest existing keypoint if within click tolerance
            k_near, _ = _find_closest_keypoint(event.x, event.y, max_dist=16)
            if k_near:
                drag_state["mode"] = "point"
                drag_state["target_kpt"] = k_near
                drag_state["placed_new"] = False
                _set_tool(k_near)
                canvas_view.config(cursor="hand2")
                lbl_annot_hint.config(text=f"[Húzás: {names.get(k_near, k_near)} mozgatása]")
                return

            # 2. Pan tool
            curr_tool = var_annot_tool.get()
            if curr_tool == "pan":
                drag_state["mode"] = "pan"
                drag_state["target_kpt"] = None
                drag_state["pan_start"] = (event.x, event.y)
                canvas_view.config(cursor="fleur")
                return

            # 3. Place new / reposition active tool keypoint
            pt = _canvas_to_crop(event.x, event.y)
            if pt is None:
                return

            sample["anatomy"][curr_tool] = pt
            sample["anatomy"][f"{curr_tool}_manual"] = True
            sample["excluded"] = False
            drag_state["mode"] = "point"
            drag_state["target_kpt"] = curr_tool
            drag_state["placed_new"] = True
            canvas_view.config(cursor="hand2")
            _render_current_sample()

        def _on_canvas_motion(event):
            # Mouse drag in progress
            if drag_state["mode"] == "point" and drag_state["target_kpt"]:
                pt = _canvas_to_crop(event.x, event.y)
                if pt is not None and current_idx[0] < len(samples_list):
                    sample = samples_list[current_idx[0]]
                    k = drag_state["target_kpt"]
                    sample["anatomy"][k] = pt
                    sample["anatomy"][f"{k}_manual"] = True
                    _render_current_sample()
                return

            if drag_state["mode"] == "pan" and drag_state["pan_start"] and view_state["zoom"] > 1.01:
                dx = event.x - drag_state["pan_start"][0]
                dy = event.y - drag_state["pan_start"][1]
                drag_state["pan_start"] = (event.x, event.y)
                view_state["pan_x"] -= dx
                view_state["pan_y"] -= dy
                _render_current_sample()
                return

            # Hover motion without click
            k_near, _ = _find_closest_keypoint(event.x, event.y, max_dist=16)
            if k_near:
                canvas_view.config(cursor="hand2")
                lbl_annot_hint.config(text=f"[Kattints és húzd a pontot: {names.get(k_near, k_near)}!]")
            else:
                curr_tool = var_annot_tool.get()
                if curr_tool == "pan":
                    canvas_view.config(cursor="fleur")
                    lbl_annot_hint.config(text=self.tr("lbl_annot_hint_default"))
                else:
                    canvas_view.config(cursor="crosshair")
                    lbl_annot_hint.config(text=f"[Kattints vagy húzz: {names.get(curr_tool, curr_tool)}]")

        def _on_canvas_release(event):
            if drag_state["mode"] == "point" and drag_state["target_kpt"]:
                k = drag_state["target_kpt"]
                sample = samples_list[current_idx[0]]
                pt = sample["anatomy"].get(k)
                if pt:
                    lbl_name = names.get(k, k)
                    action_txt = "rögzítve" if drag_state["placed_new"] else "áthelyezve"
                    txt_log.insert("end", f"🎯 Kézi jelölés: {lbl_name} {action_txt} ({pt[0]}, {pt[1]})!\n")
                    txt_log.see("end")

                # Auto-advance if enabled and a new point was placed
                if drag_state["placed_new"] and var_auto_advance.get():
                    if k == "fore_paw_pt":
                        _set_tool("hind_paw_pt")
                    elif k == "hind_paw_pt":
                        _set_tool("nose_pt")
                    elif k == "nose_pt":
                        _set_tool("tail_base")
                    elif k == "tail_base":
                        _set_tool("pan")

            drag_state["mode"] = None
            drag_state["target_kpt"] = None
            drag_state["placed_new"] = False
            drag_state["pan_start"] = None
            _update_tool_buttons()
            _render_current_sample()

        def _on_canvas_right_click(event):
            if not samples_list or current_idx[0] < 0 or current_idx[0] >= len(samples_list):
                return
            sample = samples_list[current_idx[0]]
            anat = sample.get("anatomy")
            if not anat or not isinstance(anat, dict):
                return
            k_near, _ = _find_closest_keypoint(event.x, event.y, max_dist=20)
            target = k_near if k_near else (var_annot_tool.get() if var_annot_tool.get() in anat else None)
            if target and target in anat:
                anat.pop(target, None)
                anat.pop(f"{target}_manual", None)
                txt_log.insert("end", f"🗑 Pont eltávolítva: {names.get(target, target)}\n")
                txt_log.see("end")
                _render_current_sample()

        btn_prev.config(command=_prev_sample)
        btn_next.config(command=_next_sample)
        btn_exclude.config(command=_toggle_exclude)
        btn_auto_clean.config(command=_auto_clean_samples)
        btn_rescan.config(command=_start_harvest)
        btn_train.config(command=_start_training)
        btn_test.config(command=_test_current_model)
        slider_samples.config(command=_on_slider)

        chk_zoom.config(command=_render_current_sample)
        chk_ai.config(command=_render_current_sample)

        canvas_cfg_state = {"w": 0, "h": 0, "after_id": None}

        def _on_train_canvas_configure(event):
            if abs(event.width - canvas_cfg_state["w"]) < 2 and abs(event.height - canvas_cfg_state["h"]) < 2:
                return
            canvas_cfg_state["w"] = event.width
            canvas_cfg_state["h"] = event.height
            if canvas_cfg_state["after_id"] is not None:
                try:
                    preview_win.after_cancel(canvas_cfg_state["after_id"])
                except tk.TclError:
                    pass
            canvas_cfg_state["after_id"] = preview_win.after(16, _render_current_sample)

        canvas_view.bind("<MouseWheel>", _on_wheel)
        canvas_view.bind("<Button-4>", _on_wheel)
        canvas_view.bind("<Button-5>", _on_wheel)
        canvas_view.bind("<ButtonPress-1>", _on_canvas_press)
        canvas_view.bind("<B1-Motion>", _on_canvas_motion)
        canvas_view.bind("<ButtonRelease-1>", _on_canvas_release)
        canvas_view.bind("<Motion>", _on_canvas_motion)
        canvas_view.bind("<ButtonPress-2>", _on_canvas_right_click)
        canvas_view.bind("<ButtonPress-3>", _on_canvas_right_click)
        canvas_view.bind("<Configure>", _on_train_canvas_configure)

        preview_win.bind("<Left>", _prev_sample)
        preview_win.bind("<Right>", _next_sample)
        preview_win.bind("<a>", _prev_sample)
        preview_win.bind("<A>", _prev_sample)
        preview_win.bind("<d>", _next_sample)
        preview_win.bind("<D>", _next_sample)
        preview_win.bind("<space>", _toggle_exclude)
        preview_win.bind("<x>", _toggle_exclude)
        preview_win.bind("<X>", _toggle_exclude)
        canvas_view.bind("<space>", _toggle_exclude)
        canvas_view.bind("<x>", _toggle_exclude)
        canvas_view.bind("<X>", _toggle_exclude)
        preview_win.bind("<c>", _clear_current_sample_points)
        preview_win.bind("<C>", _clear_current_sample_points)
        preview_win.bind("<Delete>", _clear_current_sample_points)
        preview_win.bind("<BackSpace>", _clear_current_sample_points)
        preview_win.bind("<z>", lambda e: (var_zoom_rodent.set(not var_zoom_rodent.get()), _render_current_sample()))
        preview_win.bind("<Z>", lambda e: (var_zoom_rodent.set(not var_zoom_rodent.get()), _render_current_sample()))
        preview_win.bind("<Escape>", lambda e: preview_win.destroy())

        for k in ("0", "<p>", "<P>"):
            preview_win.bind(k, lambda e: _set_tool("pan"))
        for k in ("1", "<m>", "<M>"):
            preview_win.bind(k, lambda e: _set_tool("fore_paw_pt"))
        for k in ("2", "<h>", "<H>"):
            preview_win.bind(k, lambda e: _set_tool("hind_paw_pt"))
        for k in ("3", "<o>", "<O>"):
            preview_win.bind(k, lambda e: _set_tool("nose_pt"))
        for k in ("4", "<t>", "<T>", "<f>", "<F>"):
            preview_win.bind(k, lambda e: _set_tool("tail_base"))

        def _on_window_close():
            harvest_stop_event.set()
            train_stop_event.set()
            preview_win.destroy()

        preview_win.protocol("WM_DELETE_WINDOW", _on_window_close)

        preview_win.after(100, _start_harvest)


    def choose_output_folder(self):
        if self.is_running:
            return
        chosen = filedialog.askdirectory(initialdir=self.output_base_dir)
        if chosen:
            self.output_base_dir = os.path.abspath(chosen)
            os.makedirs(self.output_base_dir, exist_ok=True)
            max_path_chars = max(32, int((max(800, self.root.winfo_width()) - 310) / 7.2))
            self.lbl_output_dir.config(text=self._format_output_dir_text(max_path_chars))
            self.log(f"📁 Output dir: {self.output_base_dir}")
            self._try_autoload_last_profile()


    def save_calibration_json(self):
        fpath = filedialog.asksaveasfilename(
            initialdir=self.output_base_dir,
            defaultextension=".json",
            initialfile="mouse_calibration_profile.json",
            filetypes=[("JSON Profile", "*.json"), ("All files", "*.*")]
        )
        if not fpath:
            return
        try:
            with open(fpath, "w", encoding="utf-8") as f:
                json.dump(self._build_profile_dict(), f, indent=4, ensure_ascii=False)
            self.log(f"💾 Profile saved: {fpath}")
        except Exception as e:
            messagebox.showerror("Error", str(e))


    def load_calibration_json(self):
        if self.is_running:
            return
        fpath = filedialog.askopenfilename(
            initialdir=self.output_base_dir,
            filetypes=[("JSON Profile", "*.json"), ("All files", "*.*")]
        )
        if not fpath:
            return
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
            data["profile_version"] = "3.6"
            self._apply_profile_dict(data)
            self.log(f"📂 Profile loaded: {os.path.basename(fpath)}")
        except Exception as e:
            messagebox.showerror("Error", str(e))


    def load_ladder_model_json(self):
        if self.is_running:
            return
        cur_path = self.var_ladder_model_path.get().strip()
        init_dir = os.path.dirname(cur_path) if cur_path and os.path.isdir(os.path.dirname(cur_path)) else self.output_base_dir
        fpath = filedialog.askopenfilename(
            initialdir=init_dir,
            filetypes=[("Ladder Model JSON", "*.json"), ("All files", "*.*")]
        )
        if not fpath:
            return
        if lg_mod is not None:
            model = lg_mod.load_ladder_model(fpath)
            if model is None:
                messagebox.showerror(self.tr("ladder_model_invalid_title"), self.tr("ladder_model_invalid_body"))
                return
            self.var_ladder_model_path.set(fpath)
            self._refresh_kpi_cards()
            self.log(f"📏 Ladder model loaded: {os.path.basename(fpath)} ({len(model.rungs_mm)} rungs, {model.length_mm:.1f} mm)")
        else:
            self.var_ladder_model_path.set(fpath)
            self._refresh_kpi_cards()
            self.log(f"📏 Ladder model loaded: {os.path.basename(fpath)}")


    def log(self, message):
        def _append():
            if hasattr(self, "log_area"):
                self.log_area.config(state="normal")
                self.log_area.insert(tk.END, message + "\n")
                self.log_area.see(tk.END)
                self.log_area.config(state="disabled")
        try:
            self.root.after(0, _append)
        except (RuntimeError, tk.TclError) as e:
            logger.debug("log dispatch error: %s", e)


    def update_row_status(self, uid, status_text):
        def _update():
            if self.tree.exists(uid):
                vals = list(self.tree.item(uid, "values"))
                vals[2] = status_text
                self.tree.item(uid, values=vals)
        try:
            self.root.after(0, _update)
        except (RuntimeError, tk.TclError) as e:
            logger.debug("update_row_status error: %s", e)


    def increment_progress(self, total):
        def _inc():
            self.completed_videos += 1
            pct = (self.completed_videos / max(1, total)) * 100
            self.progress_bar["value"] = pct
            self.progress_lbl.config(text=self.tr("prog_run", done=self.completed_videos, total=total, pct=pct))
        try:
            self.root.after(0, _inc)
        except (RuntimeError, tk.TclError) as e:
            logger.debug("increment_progress error: %s", e)


    def browse_folder(self):
        if self.is_running:
            return
        chosen = filedialog.askdirectory(title=self.tr("btn_add_folder"))
        if not chosen:
            return
        files = discover_videos_in_folder(chosen)
        if not files:
            messagebox.showinfo(APP_NAME, f"Nem található videófájl ebben a mappában:\n{chosen}" if self.lang == "hu" else f"No video files found inside:\n{chosen}")
            return
        added = self._append_video_list(files, root_dir=chosen)
        self.log(f"+ {added} videos loaded recursively from folder: {chosen} (Total: {len(self.video_data)})")
        self.progress_lbl.config(text=self.tr("prog_idle", done=0, total=len(self.video_data)))


    def browse_videos(self):
        if self.is_running:
            return
        files = filedialog.askopenfilenames(
            filetypes=[("Video files", "*.mp4 *.mov *.avi *.mkv *.mts *.m2ts *.m4v *.MP4 *.MOV *.AVI *.MKV *.MTS *.M2TS *.M4V"), ("All files", "*.*")]
        )
        if not files:
            return
        added = self._append_video_list(files)
        self.log(f"+ {added} videos added. (Total: {len(self.video_data)})")
        self.progress_lbl.config(text=self.tr("prog_idle", done=0, total=len(self.video_data)))


    def add_url_or_teams_dialog(self):
        if self.is_running:
            return
        P = self.PALETTE
        dlg = tk.Toplevel(self.root)
        dlg.title(self.tr("url_dlg_title"))
        dlg.geometry("580x270")
        dlg.minsize(460, 250)
        dlg.configure(bg=P["bg_card"])
        dlg.resizable(True, False)
        dlg.transient(self.root)
        dlg.grab_set()

        box = tk.Frame(dlg, bg=P["bg_card"], padx=20, pady=16)
        box.pack(fill="both", expand=True)

        tk.Label(
            box, text=self.tr("url_dlg_prompt"),
            bg=P["bg_card"], fg=P["text_main"], font=(self.ui_font, 10, "bold")
        ).pack(anchor="w")

        url_entry = tk.Entry(
            box, font=(self.mono_font, 10), bg=P["bg_main"], fg=P["cyan"],
            insertbackground=P["cyan"], relief="flat", highlightthickness=1, highlightbackground=P["border"]
        )
        url_entry.pack(fill="x", pady=(6, 10), ipady=5)
        url_entry.focus_force()

        id_row = tk.Frame(box, bg=P["bg_card"])
        id_row.pack(fill="x", pady=(0, 12))
        tk.Label(id_row, text=f"{self.tr('col_id')}:", bg=P["bg_card"], fg=P["text_muted"], font=(self.ui_font, 9)).pack(side="left")
        id_entry = tk.Entry(
            id_row, width=10, font=(self.mono_font, 10, "bold"), justify="center",
            bg=P["bg_main"], fg=P["emerald"], insertbackground=P["emerald"], relief="flat"
        )
        id_entry.insert(0, str(len(self.video_data) + 1))
        id_entry.pack(side="left", padx=(8, 0), ipady=3)

        def _open_local_teams_folder():
            # Automatikusan megkeresi a gépben a szinkronizált OneDrive / Teams / SharePoint mappákat
            home = os.path.expanduser("~")
            candidates = [
                os.environ.get("OneDriveCommercial", ""),
                os.environ.get("OneDrive", ""),
                os.path.join(home, "Library", "CloudStorage"),  # macOS OneDrive / SharePoint helye
            ]
            try:
                home_entries = os.listdir(home)
            except OSError:
                home_entries = []
            for p in home_entries:
                if any(k in p.lower() for k in ("onedrive", "sharepoint", "teams")):
                    candidates.append(os.path.join(home, p))
            start_dir = next((c for c in candidates if c and os.path.exists(c)), home)
            dlg.destroy()
            files = filedialog.askopenfilenames(
                initialdir=start_dir,
                title=self.tr("url_dlg_file_title"),
                filetypes=[("Video files", "*.mp4 *.mov *.avi *.mkv *.mts *.m2ts *.MP4 *.MOV *.AVI *.MKV *.MTS *.M2TS"), ("All files", "*.*")]
            )
            if files:
                self._append_video_list(files)

        def _submit_url(event=None):
            raw_url = url_entry.get().strip()
            subj_id = id_entry.get().strip() or "1"
            if not raw_url:
                return
            dlg.destroy()

            def _bg_resolve():
                self.log(f"🌐 [Teams/URL] Előkészítés és letöltés: {raw_url}")
                try:
                    local_path = CloudVideoResolver.resolve_to_local_path(raw_url, log_cb=self.log)
                except (ValueError, RuntimeError, OSError) as exc:
                    self.log(f"❌ [Teams/URL] Letöltési hiba / elutasítva: {exc}")
                    return

                def _add_ui():
                    if self.is_running:
                        return
                    if any(item["path"] == local_path for item in self.video_data):
                        return
                    fname = os.path.basename(local_path.split("?")[0]) or "Remote_Stream.mp4"
                    uid = self._next_uid()
                    self.video_data.append({"uid": uid, "path": local_path, "name": fname, "id": subj_id})
                    self.tree.insert("", "end", iid=uid, values=(fname, subj_id, self.tr("status_waiting"), local_path))
                    self._refresh_kpi_cards()

                try:
                    self.root.after(0, _add_ui)
                except (RuntimeError, tk.TclError) as e:
                    logger.debug("URL resolve UI dispatch skipped: %s", e)

            threading.Thread(target=_bg_resolve, daemon=True).start()

        url_entry.bind("<Return>", _submit_url)
        btn_bar = tk.Frame(box, bg=P["bg_card"])
        btn_bar.pack(side="bottom", fill="x", pady=(6, 0))
        ttk.Button(btn_bar, text=self.tr("url_dlg_local_btn"), command=_open_local_teams_folder, style="Teal.TButton").pack(side="left")
        ttk.Button(btn_bar, text=self.tr("btn_cancel"), command=dlg.destroy, style="Ghost.TButton").pack(side="right", padx=(6, 0))
        ttk.Button(btn_bar, text=self.tr("url_dlg_add_btn"), command=_submit_url, style="Emerald.TButton").pack(side="right")


    def remove_selected_video(self):
        if self.is_running:
            return
        if self._inline_id_entry and self._inline_id_entry.winfo_exists():
            try:
                self._inline_id_entry.destroy()
            except (tk.TclError, AttributeError) as e:
                logger.debug("Inline id entry destroy exception: %s", e)
            self._inline_id_entry = None
            self._inline_id_uid = None
        sel = self.tree.selection()
        if not sel:
            return
        uid = sel[0]
        self.tree.delete(uid)
        self.video_data = [v for v in self.video_data if v["uid"] != uid]
        self._refresh_kpi_cards()
        self.progress_lbl.config(text=self.tr("prog_idle", done=0, total=len(self.video_data)))


    def clear_videos(self):
        if self.is_running:
            return
        if self._inline_id_entry and self._inline_id_entry.winfo_exists():
            try:
                self._inline_id_entry.destroy()
            except (tk.TclError, AttributeError) as e:
                logger.debug("Inline id entry destroy exception: %s", e)
            self._inline_id_entry = None
            self._inline_id_uid = None
        for item in self.tree.get_children():
            self.tree.delete(item)
        self.video_data.clear()
        self._refresh_kpi_cards()
        self.progress_bar["value"] = 0
        self.progress_lbl.config(text=self.tr("prog_idle", done=0, total=0))


    def edit_animal_id(self, event=None, force_dialog=False):
        """
        Interactive Subject ID Editor with comprehensive Enter key support:
        - Triggerable via Enter/Return, numpad KP_Enter, F2, double-click, or toolbar button.
        - Inline cell editing directly inside the table for immediate, seamless modification.
        - Pressing Enter inside the entry commits the change and advances selection to the next row.
        - Pressing Escape cancels editing.
        - Automatic fallback to focused modal dialog if table row is off-screen.
        """
        if self.is_running:
            return "break"

        # If triggered by mouse double-click, resolve the exact row clicked
        if event and hasattr(event, "x") and hasattr(event, "y") and event.widget == self.tree:
            row_id = self.tree.identify_row(event.y)
            if row_id:
                self.tree.selection_set(row_id)
                self.tree.focus(row_id)

        sel = self.tree.selection()
        if not sel:
            children = self.tree.get_children()
            if children:
                self.tree.selection_set(children[0])
                self.tree.focus(children[0])
                sel = [children[0]]
            else:
                messagebox.showinfo("Info", self.tr("msg_select_row"))
                return "break"

        uid = sel[0]
        current_values = list(self.tree.item(uid, "values"))
        cur_id = current_values[1]

        # Clean up any lingering inline editor
        if self._inline_id_entry and self._inline_id_entry.winfo_exists():
            try:
                self._inline_id_entry.destroy()
            except (tk.TclError, AttributeError) as e:
                logger.debug("Inline id entry cleanup exception: %s", e)
            self._inline_id_entry = None
            self._inline_id_uid = None

        bbox = self.tree.bbox(uid, "animal_id")
        if not bbox or bbox[2] <= 0 or force_dialog:
            self._open_modal_edit_id(uid, current_values)
            return "break"

        # --- Inline Cell Editing directly over the Subject ID cell ---
        x, y, w, h = bbox
        entry_h = max(24, h + 4)
        entry_y = max(0, y - 2)
        P = self.PALETTE

        entry = tk.Entry(
            self.tree,
            font=(self.ui_font, 10, "bold"),
            justify="center",
            bg=P["bg_main"],
            fg=P["emerald"],
            insertbackground=P["emerald"],
            relief="solid",
            bd=1,
            highlightthickness=1,
            highlightcolor=P["emerald"]
        )
        entry.insert(0, cur_id)
        entry.select_range(0, tk.END)
        entry.place(x=x, y=entry_y, width=w, height=entry_h)
        entry.focus_force()
        self._inline_id_entry = entry
        self._inline_id_uid = uid

        is_committing = False

        def commit_change(e=None):
            nonlocal is_committing
            if is_committing:
                return "break"
            is_committing = True

            new_id = entry.get().strip() if entry.winfo_exists() else ""
            if new_id and new_id != cur_id:
                current_values[1] = new_id
                self.tree.item(uid, values=current_values)
                for item in self.video_data:
                    if item["uid"] == uid:
                        item["id"] = new_id
                        break
                self.log(f"Subject ID updated: {current_values[0]} -> #{new_id}")

            if entry.winfo_exists():
                entry.destroy()
            self._inline_id_entry = None
            self._inline_id_uid = None
            self.tree.focus_set()

            # Advance selection to the next item for rapid sequential editing with Enter
            next_uid = self.tree.next(uid)
            if next_uid:
                self.tree.selection_set(next_uid)
                self.tree.focus(next_uid)
                self.tree.see(next_uid)
            return "break"

        def cancel_change(e=None):
            nonlocal is_committing
            if is_committing:
                return "break"
            is_committing = True
            if entry.winfo_exists():
                entry.destroy()
            self._inline_id_entry = None
            self._inline_id_uid = None
            self.tree.focus_set()
            return "break"

        entry.bind("<Return>", commit_change)
        entry.bind("<KP_Enter>", commit_change)
        entry.bind("<Escape>", cancel_change)
        entry.bind("<FocusOut>", lambda e: commit_change())
        return "break"


    def _open_modal_edit_id(self, uid, current_values):
        P = self.PALETTE
        top = tk.Toplevel(self.root)
        top.title(self.tr("edit_id_title"))
        top.geometry("380x180")
        top.configure(bg=P["bg_card"])
        top.resizable(False, False)
        top.transient(self.root)
        top.grab_set()

        tk.Label(top, text=current_values[0], bg=P["bg_card"], fg=P["text_muted"], font=(self.ui_font, 9)).pack(pady=(12, 2))
        tk.Label(top, text=self.tr("edit_id_prompt"), bg=P["bg_card"], fg=P["text_main"], font=(self.ui_font, 10, "bold")).pack(pady=2)

        entry = tk.Entry(
            top, font=(self.ui_font, 12, "bold"), justify="center",
            bg=P["bg_main"], fg=P["emerald"], insertbackground=P["emerald"], relief="flat"
        )
        entry.pack(pady=8, padx=35, fill="x", ipady=4)
        entry.insert(0, current_values[1])
        entry.select_range(0, tk.END)

        def save_id(event_key=None):
            new_id = entry.get().strip()
            if new_id:
                self.tree.item(uid, values=(current_values[0], new_id, current_values[2], current_values[3]))
                for item in self.video_data:
                    if item["uid"] == uid:
                        item["id"] = new_id
                        break
                self.log(f"Subject ID updated: {current_values[0]} -> #{new_id}")
                next_uid = self.tree.next(uid)
                if next_uid:
                    self.tree.selection_set(next_uid)
                    self.tree.focus(next_uid)
                    self.tree.see(next_uid)
            top.destroy()

        entry.bind("<Return>", save_id)
        entry.bind("<KP_Enter>", save_id)
        top.bind("<Return>", save_id)
        top.bind("<KP_Enter>", save_id)
        top.bind("<Escape>", lambda e: top.destroy())
        top.after(50, lambda: (entry.focus_force(), entry.select_range(0, tk.END)))

        btn_row = tk.Frame(top, bg=P["bg_card"])
        btn_row.pack(pady=4)
        ttk.Button(btn_row, text=self.tr("btn_cancel"), command=top.destroy, style="Ghost.TButton").pack(side="left", padx=4)
        ttk.Button(btn_row, text=self.tr("btn_save_enter"), command=save_id, style="Emerald.TButton").pack(side="left", padx=4)


    def open_results_folder(self):
        folder = os.path.abspath(self.output_base_dir)
        os.makedirs(folder, exist_ok=True)
        try:
            if sys.platform == "win32":
                startfile_fn = getattr(os, "startfile", None)
                if callable(startfile_fn):
                    startfile_fn(folder)
                else:
                    subprocess.run(["explorer", folder], check=False)
            elif sys.platform == "darwin":
                subprocess.run(["open", folder], check=False)
            else:
                subprocess.run(["xdg-open", folder], check=False)
        except (OSError, subprocess.SubprocessError):
            messagebox.showinfo("Folder", folder)


    def _set_queue_controls_state(self, state):
        for btn_attr in (
            "btn_add_folder",
            "btn_add_vid",
            "btn_edit_id",
            "btn_remove_vid",
            "btn_clear_vid",
            "btn_change_dir",
            "btn_mode_fixed",
            "btn_mode_moving",
            "btn_mode_hotpad",
        ):
            btn = getattr(self, btn_attr, None)
            if btn is not None:
                try:
                    btn.config(state=state)
                except (tk.TclError, AttributeError):
                    pass


    def start_workflow(self):
        if not self.video_data:
            messagebox.showerror(self.tr("msg_no_vid_title"), self.tr("msg_no_vid_body"))
            return

        self.is_running = True
        self.completed_videos = 0
        self.pending_results.clear()
        self._pending_overhead_results.clear()
        self.progress_bar["value"] = 0
        self.btn_start.config(state="disabled")
        self.btn_quick_start.config(state="disabled")
        self.btn_stop.config(state="normal")
        self._set_queue_controls_state("disabled")

        self.root.after(100, self.setup_and_run_parallel)


    def start_quick_workflow(self):
        if not self.video_data:
            messagebox.showerror(self.tr("msg_no_vid_title"), self.tr("msg_no_vid_body"))
            return

        self.is_running = True
        self.completed_videos = 0
        self.pending_results.clear()
        self._pending_overhead_results.clear()
        self.progress_bar["value"] = 0
        self.btn_start.config(state="disabled")
        self.btn_quick_start.config(state="disabled")
        self.btn_stop.config(state="normal")
        self._set_queue_controls_state("disabled")

        for v_item in self.video_data:
            v_item.pop("custom_calib", None)

        if getattr(self, "var_hotpad_mode", None) is not None and bool(self.var_hotpad_mode.get()):
            self.log("🔥 [Hotpad Mode] Top-view hotplate analysis active (skipping ladder calibration).")
            self._launch_processing_thread(0, 0, 1080, 1920, 100, 980)
            return

        if getattr(self, "var_moving_camera", None) is not None and bool(self.var_moving_camera.get()):
            self.log("🎥 [Moving Camera Mode] Skipping static background calibration (using dynamic rail + optical-flow odometry).")
            self._launch_processing_thread(0, 0, 1440, 1080, 120, 1320)
            return

        if self.saved_geometry and not self.var_auto_calib.get():
            g = self.saved_geometry
            self._launch_processing_thread(
                g["rx"], g["ry"], g["rw"], g["rh"],
                g["left_gate_x"], g["right_gate_x"]
            )
        else:
            first_video = self.video_data[0]["path"]
            cap = open_video_accelerated(first_video, use_hw=self.var_use_gpu.get())
            try:
                calib = self.auto_engine.auto_calibrate_from_video(cap, num_bg_samples=28)
                self.calib_dark_thresh = calib["calib_dark_thresh"]
                self.calib_diff_thresh = calib["calib_diff_thresh"]
                self.calib_ladder_thresh = calib["calib_ladder_thresh"]
                self.calib_fault_Ratio = calib["calib_fault_Ratio"]
                self.saved_geometry = {
                    "rx": calib["rx"], "ry": calib["ry"],
                    "rw": calib["rw"], "rh": calib["rh"],
                    "left_gate_x": calib["left_gate_x"],
                    "right_gate_x": calib["right_gate_x"],
                    "fault_curve_3pt": calib.get("fault_curve_3pt", (0.0, 0.0, 0.0)),
                }
                self._cached_first_video_bg = (
                    first_video,
                    (calib["rx"], calib["ry"], calib["rw"], calib["rh"]),
                    calib.get("roi_bg"),
                )
                self._refresh_kpi_cards()
                self._launch_processing_thread(
                    calib["rx"], calib["ry"], calib["rw"], calib["rh"],
                    calib["left_gate_x"], calib["right_gate_x"]
                )
            except Exception as e:
                messagebox.showerror("Auto-Calib Error", str(e))
                self.reset_ui()
            finally:
                cap.release()


    def _find_best_mouse_preview_frame(self, cap, base_gray, rx, ry, rw, rh, total_frames):
        if total_frames <= 5:
            return 0
        sample_indices = np.linspace(int(total_frames * 0.05), int(total_frames * 0.90), 24, dtype=int)
        best_idx = min(690, total_frames - 1)
        best_score = -1.0

        body_y1 = int(rh * 0.12)
        body_y2 = int(rh * 0.65)
        mid_x1 = int(rw * 0.18)
        mid_x2 = int(rw * 0.80)

        for idx in sample_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            r, f = cap.read()
            if not r or f is None:
                continue
            crop = f[ry:ry + rh, rx:rx + rw]
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
            sub_bg = base_gray[body_y1:body_y2, mid_x1:mid_x2]
            sub_g = gray[body_y1:body_y2, mid_x1:mid_x2]
            diff = cv2.subtract(sub_bg, sub_g)
            mask = (diff > 22) & (sub_g < 115)
            cnt = int(np.count_nonzero(mask))
            if 450 < cnt < (sub_g.size * 0.50):
                score = float(cnt) * float(np.mean(diff[mask]) + 15.0)
                if score > best_score:
                    best_score = score
                    best_idx = int(idx)
        return best_idx


    def _interactive_calibrate_video(self, video_item, idx, total_to_calibrate, prev_calib=None):
        """
        Opens the interactive OpenCV visual calibration preview for a single video.
        Returns a tuple `(calib_dict, apply_to_remaining)` where `calib_dict` is None if cancelled.
        Supports:
        - Left-click to reposition Start (left) or Goal (right) gate X.
        - Shift + Left-drag to draw/adjust the ladder ROI box (rx, ry, rw, rh).
        - Trackbars for Frame, Dark threshold, Motion diff threshold, Ladder mask threshold, and Fault line %.
        - Enter / Space to confirm for this video and advance to the next.
        - 'A' to confirm and apply these settings to all remaining videos in the queue.
        - 'R' to reset zoom/pan viewport.
        - Esc / closing window to cancel the calibration workflow.
        """
        video_path = video_item["path"]
        video_name = video_item.get("name", os.path.basename(video_path))
        animal_id = video_item.get("id", "1")
        uid = video_item.get("uid", "")

        if uid:
            self.update_row_status(uid, f"Calibrating ({idx}/{total_to_calibrate})...")

        cap = open_video_accelerated(video_path, use_hw=self.var_use_gpu.get())
        if not cap.isOpened():
            messagebox.showerror("Error", f"Could not open video: {video_name}")
            return None, False

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ret, first_frame = cap.read()
        if not ret or first_frame is None:
            cap.release()
            messagebox.showerror("Error", f"Could not read first video frame: {video_name}")
            return None, False

        frame_h, frame_w = first_frame.shape[:2]
        start_preview_frame = None
        base_gray = None
        auto_curve_3pt = None

        dark_t_init = int(prev_calib.get("dark_t", self.calib_dark_thresh)) if prev_calib else self.calib_dark_thresh
        diff_t_init = int(prev_calib.get("diff_t", self.calib_diff_thresh)) if prev_calib else self.calib_diff_thresh
        ladder_t_init = int(prev_calib.get("ladder_t", self.calib_ladder_thresh)) if prev_calib else self.calib_ladder_thresh
        fault_pct_init = int(prev_calib.get("fault_pct", self.calib_fault_Ratio)) if prev_calib else self.calib_fault_Ratio

        if self.var_auto_calib.get():
            try:
                calib = self.auto_engine.auto_calibrate_from_video(cap, num_bg_samples=28)
                rx, ry, rw, rh = calib["rx"], calib["ry"], calib["rw"], calib["rh"]
                left_gate_x, right_gate_x = calib["left_gate_x"], calib["right_gate_x"]
                dark_t_init = calib["calib_dark_thresh"]
                diff_t_init = calib["calib_diff_thresh"]
                ladder_t_init = calib["calib_ladder_thresh"]
                fault_pct_init = calib["calib_fault_Ratio"]
                auto_curve_3pt = calib.get("fault_curve_3pt")
                start_preview_frame = calib.get("best_preview_frame")
                base_gray = calib.get("roi_bg")
            except Exception as e:
                self.log(f"⚠ Auto-calib fallback for {video_name} ({e})")
                if prev_calib:
                    rx = min(max(0, int(prev_calib["rx"])), frame_w - 20)
                    ry = min(max(0, int(prev_calib["ry"])), frame_h - 20)
                    rw = min(max(60, int(prev_calib["rw"])), frame_w - rx)
                    rh = min(max(30, int(prev_calib["rh"])), frame_h - ry)
                    left_gate_x = int(np.clip(prev_calib["left_gate_x"], rx + 5, rx + rw - 45))
                    right_gate_x = int(np.clip(prev_calib["right_gate_x"], left_gate_x + 40, rx + rw - 5))
                else:
                    rx, ry, rw, rh = int(frame_w * 0.05), int(frame_h * 0.35), int(frame_w * 0.90), int(frame_h * 0.30)
                    left_gate_x, right_gate_x = int(rx + rw * 0.10), int(rx + rw * 0.86)
        elif prev_calib:
            rx = min(max(0, int(prev_calib["rx"])), frame_w - 20)
            ry = min(max(0, int(prev_calib["ry"])), frame_h - 20)
            rw = min(max(60, int(prev_calib["rw"])), frame_w - rx)
            rh = min(max(30, int(prev_calib["rh"])), frame_h - ry)
            left_gate_x = int(np.clip(prev_calib["left_gate_x"], rx + 5, rx + rw - 45))
            right_gate_x = int(np.clip(prev_calib["right_gate_x"], left_gate_x + 40, rx + rw - 5))
        elif self.saved_geometry:
            g = self.saved_geometry
            rx = min(max(0, int(g["rx"])), frame_w - 20)
            ry = min(max(0, int(g["ry"])), frame_h - 20)
            rw = min(max(60, int(g["rw"])), frame_w - rx)
            rh = min(max(30, int(g["rh"])), frame_h - ry)
            left_gate_x = int(np.clip(g["left_gate_x"], rx + 5, rx + rw - 45))
            right_gate_x = int(np.clip(g["right_gate_x"], left_gate_x + 40, rx + rw - 5))
        else:
            rx, ry, rw, rh = int(frame_w * 0.05), int(frame_h * 0.35), int(frame_w * 0.90), int(frame_h * 0.30)
            left_gate_x, right_gate_x = int(rx + rw * 0.10), int(rx + rw * 0.86)

        if base_gray is None or base_gray.shape[:2] != (rh, rw):
            base_gray = self._compute_clean_background(cap, rx, ry, rw, rh, num_samples=28)
        if base_gray is None:
            cap.release()
            return None, False

        if start_preview_frame is None:
            start_preview_frame = self._find_best_mouse_preview_frame(cap, base_gray, rx, ry, rw, rh, total_frames)

        init_3pt = (
            (prev_calib.get("fault_curve_3pt") if prev_calib else None)
            or auto_curve_3pt
            or (self.saved_geometry.get("fault_curve_3pt") if self.saved_geometry else None)
            or self.auto_engine.fit_static_fault_curve_3pt(base_gray, max(10, int(rh * fault_pct_init / 100.0) - 15), ladder_t_init)
        )
        curve_3pt = [float(v) for v in list(init_3pt)[:3]]
        while len(curve_3pt) < 3:
            curve_3pt.append(0.0)

        win_calib = self.tr("calib_win_title")
        cv2.namedWindow(win_calib, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_calib, min(1180, frame_w), min(820, frame_h + 120))

        vp_calib = OpenCVZoomPanViewport(frame_w, frame_h)

        def on_trackbar_change(val):
            vp_calib.dirty = True

        tb_frame = self.tr("calib_tb_frame")
        tb_dark = self.tr("calib_tb_dark")
        tb_diff = self.tr("calib_tb_diff")
        tb_ladder = self.tr("calib_tb_ladder")
        tb_fault = self.tr("calib_tb_fault")

        cv2.createTrackbar(tb_frame, win_calib, int(start_preview_frame), max(1, total_frames - 1), on_trackbar_change)
        cv2.createTrackbar(tb_dark, win_calib, int(dark_t_init), 220, on_trackbar_change)
        cv2.createTrackbar(tb_diff, win_calib, int(diff_t_init), 100, on_trackbar_change)
        cv2.createTrackbar(tb_ladder, win_calib, int(ladder_t_init), 200, on_trackbar_change)
        cv2.createTrackbar(tb_fault, win_calib, int(fault_pct_init), 96, on_trackbar_change)

        roi_drag_start = [None]
        roi_drag_preview = [None]
        curve_drag_idx = [None]

        def calib_mouse_cb(event, x, y, flags, param):
            nonlocal rx, ry, rw, rh, left_gate_x, right_gate_x, base_gray
            if vp_calib.handle_mouse(event, x, y, flags):
                return
            shift_held = bool(flags & cv2.EVENT_FLAG_SHIFTKEY)
            f_pct_now = max(25, cv2.getTrackbarPos(tb_fault, win_calib))
            fy_base_now = int(rh * (f_pct_now / 100.0))
            handle_xs = (
                rx + int(round(0.10 * (rw - 1))),
                rx + int(round(0.50 * (rw - 1))),
                rx + int(round(0.90 * (rw - 1))),
            )

            if event == cv2.EVENT_LBUTTONDOWN:
                ix, iy = vp_calib.screen_to_image(x, y)
                if shift_held:
                    roi_drag_start[0] = (ix, iy)
                    roi_drag_preview[0] = (ix, iy, ix, iy)
                else:
                    hit_h = None
                    best_hd = 20.0
                    for hi, hx in enumerate(handle_xs):
                        hy = ry + fy_base_now + curve_3pt[hi]
                        d_h = float(np.hypot(ix - hx, iy - hy))
                        if d_h <= best_hd:
                            best_hd = d_h
                            hit_h = hi
                    if hit_h is not None:
                        curve_drag_idx[0] = hit_h
                        curve_3pt[hit_h] = float(np.clip(iy - (ry + fy_base_now), -60.0, 60.0))
                    else:
                        if abs(ix - left_gate_x) <= abs(ix - right_gate_x):
                            left_gate_x = int(np.clip(ix, rx + 5, right_gate_x - 40))
                        else:
                            right_gate_x = int(np.clip(ix, left_gate_x + 40, rx + rw - 5))
                vp_calib.dirty = True
            elif event == cv2.EVENT_MOUSEMOVE:
                if curve_drag_idx[0] is not None:
                    _ix, iy = vp_calib.screen_to_image(x, y)
                    curve_3pt[curve_drag_idx[0]] = float(np.clip(iy - (ry + fy_base_now), -60.0, 60.0))
                    vp_calib.dirty = True
                elif roi_drag_start[0] is not None:
                    ix, iy = vp_calib.screen_to_image(x, y)
                    sx, sy = roi_drag_start[0]
                    roi_drag_preview[0] = (sx, sy, ix, iy)
                    vp_calib.dirty = True
            elif event == cv2.EVENT_LBUTTONUP:
                if curve_drag_idx[0] is not None:
                    curve_drag_idx[0] = None
                    vp_calib.dirty = True
                elif roi_drag_start[0] is not None:
                    ix, iy = vp_calib.screen_to_image(x, y)
                    sx, sy = roi_drag_start[0]
                    roi_drag_start[0] = None
                    roi_drag_preview[0] = None
                    x0, x1 = sorted((int(np.clip(sx, 0, frame_w - 1)), int(np.clip(ix, 0, frame_w - 1))))
                    y0, y1 = sorted((int(np.clip(sy, 0, frame_h - 1)), int(np.clip(iy, 0, frame_h - 1))))
                    if (x1 - x0) >= 80 and (y1 - y0) >= 35:
                        rx, ry, rw, rh = x0, y0, x1 - x0, y1 - y0
                        left_gate_x = int(np.clip(left_gate_x, rx + 5, rx + rw - 45))
                        right_gate_x = int(np.clip(right_gate_x, left_gate_x + 40, rx + rw - 5))
                        new_bg = self._compute_clean_background(cap, rx, ry, rw, rh, num_samples=20)
                        if new_bg is not None:
                            base_gray = new_bg
                            refit_3pt = self.auto_engine.fit_static_fault_curve_3pt(
                                base_gray, max(10, int(rh * f_pct_now / 100.0) - 15), ladder_t_init
                            )
                            curve_3pt[0], curve_3pt[1], curve_3pt[2] = [float(v) for v in refit_3pt]
                    vp_calib.dirty = True

        cv2.setMouseCallback(win_calib, calib_mouse_cb)

        last_track_frame = -1
        current_calib_frame = first_frame.copy()
        cached_disp = first_frame.copy()
        last_params = None
        apply_to_remaining = False
        confirmed = False

        while True:
            # Service Tkinter event loop to prevent OS application hang alerts
            try:
                self.root.update_idletasks()
                self.root.update()
            except (tk.TclError, RuntimeError) as e:
                logger.debug("Calibration loop update ignored: %s", e)

            if not self.is_running or not is_window_open(win_calib):
                close_opencv_windows()
                cap.release()
                return None, False

            f_idx = max(0, cv2.getTrackbarPos(tb_frame, win_calib))
            dark_t = max(50, cv2.getTrackbarPos(tb_dark, win_calib))
            diff_t = max(8, cv2.getTrackbarPos(tb_diff, win_calib))
            ladder_t = max(30, cv2.getTrackbarPos(tb_ladder, win_calib))
            fault_pct = max(25, cv2.getTrackbarPos(tb_fault, win_calib))

            curr_params = (
                f_idx, dark_t, diff_t, ladder_t, fault_pct,
                rx, ry, rw, rh, left_gate_x, right_gate_x,
                roi_drag_preview[0], tuple(round(v, 2) for v in curve_3pt),
            )

            if curr_params != last_params:
                if f_idx != last_track_frame:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                    r, f_read = cap.read()
                    if r and f_read is not None:
                        current_calib_frame = f_read
                    last_track_frame = f_idx

                disp = current_calib_frame.copy()
                crop = disp[ry:ry + rh, rx:rx + rw]

                fault_y_local = int(rh * (fault_pct / 100.0))
                fault_curve_local = build_curved_fault_from_3pt(rw, rh, fault_y_local, tuple(curve_3pt))

                ladder_mask = self._create_ladder_mask(base_gray, ladder_t, fault_y_local=fault_curve_local)
                inv_ladder_mask = cv2.bitwise_not(ladder_mask)
                detected, mask, bbox, skin_map = self._detect_mouse_on_crop(
                    crop, base_gray, inv_ladder_mask, rw, rh, dark_t, diff_t,
                    fault_y_local=fault_curve_local, return_skin=True
                )

                overlay = np.zeros_like(crop)
                overlay[ladder_mask == 255] = (255, 110, 0)
                if mask is not None:
                    overlay[mask == 255] = (0, 255, 0)
                disp[ry:ry + rh, rx:rx + rw] = cv2.addWeighted(crop, 0.65, overlay, 0.35, 0)

                xs_curve = np.linspace(0, rw - 1, 64, dtype=np.int32)
                pts_curve = np.array([[rx + int(xc), ry + int(fault_curve_local[int(xc)])] for xc in xs_curve], dtype=np.int32)
                cv2.polylines(disp, [pts_curve.reshape(-1, 1, 2)], False, (0, 0, 255), 2, cv2.LINE_AA)
                for frac in (0.10, 0.50, 0.90):
                    hx_l = int(round(frac * (rw - 1)))
                    hy_g = ry + int(fault_curve_local[hx_l])
                    cv2.circle(disp, (rx + hx_l, hy_g), 7, (255, 255, 255), -1)
                    cv2.circle(disp, (rx + hx_l, hy_g), 7, (0, 0, 255), 2)

                if detected and bbox is not None and mask is not None:
                    bx, by, bw, bh = bbox
                    cv2.rectangle(disp, (rx + bx, ry + by), (rx + bx + bw, ry + by + bh), (0, 255, 0), 2)

                    crop_g_calib = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
                    gray_eff_calib = (
                        np.clip(crop_g_calib.astype(np.float32) - 1.8 * skin_map, 0, 255).astype(np.uint8)
                        if skin_map is not None else crop_g_calib
                    )
                    is_dip, dip_x_loc, dip_y_loc, _, _, dip_meta = self._check_real_dip_below_line(
                        mask, fault_curve_local, crop=crop, bbox=bbox, inv_ladder_mask=inv_ladder_mask,
                        return_meta=True, skin_map=skin_map, gray=crop_g_calib, gray_eff=gray_eff_calib
                    )
                    anat = dip_meta.get("anatomy") if dip_meta else None
                    if anat is not None:
                        self._draw_rodent_skeleton(disp, anat, offset_x=rx, offset_y=ry)

                    if is_dip:
                        d_code = dip_meta.get("dlc_code", "PAW")
                        d_part = dip_meta.get("dlc_part", "MANCS")
                        dip_col = (0, 0, 255) if d_code == "PAW" else ((255, 220, 0) if d_code == "NOSE" else (180, 105, 255))
                        cv2.circle(disp, (rx + dip_x_loc, ry + dip_y_loc), 12, dip_col, 3)
                        cv2.putText(
                            disp, d_part, (rx + dip_x_loc - 35, ry + dip_y_loc + 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, dip_col, 2
                        )
                elif getattr(self.hybrid_locator, "is_rodent_pose", False):
                    ai_pose_cal = getattr(self.hybrid_locator._tls, "last_pose", None) or getattr(self.hybrid_locator, "last_sync_pose", None)
                    if ai_pose_cal:
                        self._draw_rodent_skeleton(disp, ai_pose_cal, offset_x=rx, offset_y=ry)

                cv2.rectangle(disp, (rx, ry), (rx + rw, ry + rh), (255, 140, 0), 2)
                if roi_drag_preview[0] is not None:
                    sx, sy, ex, ey = roi_drag_preview[0]
                    cv2.rectangle(disp, (int(sx), int(sy)), (int(ex), int(ey)), (0, 255, 255), 2)

                cv2.line(disp, (left_gate_x, ry), (left_gate_x, ry + rh), (50, 255, 50), 2)
                cv2.line(disp, (right_gate_x, ry), (right_gate_x, ry + rh), (50, 50, 255), 2)

                if total_to_calibrate > 1:
                    hint_txt = self.tr("calib_overlay_hint_multi", idx=idx, total=total_to_calibrate)
                else:
                    hint_txt = self.tr("calib_overlay_hint")

                cv2.putText(
                    disp, hint_txt,
                    (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2
                )
                banner_txt = self.tr("calib_video_banner", idx=idx, total=total_to_calibrate, name=video_name, id=animal_id)
                cv2.putText(
                    disp, banner_txt,
                    (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (50, 255, 200), 2
                )

                cached_disp = disp
                last_params = curr_params
                vp_calib.dirty = True

            if vp_calib.dirty:
                cv2.imshow(win_calib, vp_calib.render(cached_disp))
                vp_calib.dirty = False

            key = cv2.waitKey(40) & 0xFF
            if key in (13, 32):
                confirmed = True
                break
            elif key in (ord('a'), ord('A')) and total_to_calibrate > 1:
                confirmed = True
                apply_to_remaining = True
                break
            elif key in (ord('c'), ord('C')):
                refit = self.auto_engine.fit_static_fault_curve_3pt(
                    base_gray, max(10, int(rh * (fault_pct / 100.0)) - 15), ladder_t
                )
                curve_3pt[0], curve_3pt[1], curve_3pt[2] = [float(v) for v in refit]
            elif key == ord('0'):
                curve_3pt[0], curve_3pt[1], curve_3pt[2] = 0.0, 0.0, 0.0
            elif key in (ord('r'), ord('R')):
                vp_calib.reset()
            elif key == 27:
                close_opencv_windows()
                cap.release()
                return None, False

        close_opencv_windows()
        cap.release()

        if not confirmed:
            return None, False

        calib_res = {
            "rx": rx,
            "ry": ry,
            "rw": rw,
            "rh": rh,
            "left_gate_x": left_gate_x,
            "right_gate_x": right_gate_x,
            "dark_t": dark_t,
            "diff_t": diff_t,
            "ladder_t": ladder_t,
            "fault_pct": fault_pct,
            "fault_curve_3pt": tuple(round(float(v), 2) for v in curve_3pt),
            "base_gray": base_gray,
        }
        return calib_res, apply_to_remaining


    def setup_and_run_parallel(self):
        if getattr(self, "var_hotpad_mode", None) is not None and bool(self.var_hotpad_mode.get()):
            self.log("🔥 [Hotpad Mode] Top-view hotplate analysis active (skipping ladder calibration).")
            self._launch_processing_thread(0, 0, 1080, 1920, 100, 980)
            return

        if getattr(self, "var_moving_camera", None) is not None and bool(self.var_moving_camera.get()):
            self.log("🎥 [Moving Camera Mode] Dynamic per-frame ladder tracking + optical-flow odometry active.")
            self._launch_processing_thread(0, 0, 1440, 1080, 120, 1320)
            return

        per_video_mode = bool(self.var_per_video_calib.get()) and len(self.video_data) > 1
        videos_to_calibrate = list(self.video_data) if per_video_mode else [self.video_data[0]]
        total_cal = len(videos_to_calibrate)

        for v_item in self.video_data:
            v_item.pop("custom_calib", None)

        prev_calib = None
        first_calib = None

        for idx, v_item in enumerate(videos_to_calibrate, start=1):
            calib_res, apply_all = self._interactive_calibrate_video(
                v_item, idx, total_cal, prev_calib=prev_calib
            )
            if calib_res is None:
                self.reset_ui()
                return

            if idx == 1:
                first_calib = calib_res
                self._cached_first_video_bg = (
                    v_item["path"],
                    (calib_res["rx"], calib_res["ry"], calib_res["rw"], calib_res["rh"]),
                    calib_res.get("base_gray"),
                )

            self.calib_dark_thresh = calib_res["dark_t"]
            self.calib_diff_thresh = calib_res["diff_t"]
            self.calib_ladder_thresh = calib_res["ladder_t"]
            self.calib_fault_Ratio = calib_res["fault_pct"]

            if per_video_mode:
                v_item["custom_calib"] = dict(calib_res)
                if v_item.get("uid"):
                    self.update_row_status(v_item["uid"], self.tr("status_waiting"))
                self.log(
                    f"🎯 [{idx}/{total_cal}] Calibrated {v_item['name']} (#{v_item['id']}): "
                    f"Gates=[{calib_res['left_gate_x']}, {calib_res['right_gate_x']}] px, "
                    f"ROI={calib_res['rw']}x{calib_res['rh']}, Fault={calib_res['fault_pct']}%"
                )
                if apply_all and idx < total_cal:
                    for rem_item in videos_to_calibrate[idx:]:
                        rem_copy = dict(calib_res)
                        rem_copy.pop("base_gray", None)
                        rem_item["custom_calib"] = rem_copy
                        if rem_item.get("uid"):
                            self.update_row_status(rem_item["uid"], self.tr("status_waiting"))
                    self.log(f"⏭ Applied calibration settings from {v_item['name']} to remaining {total_cal - idx} video(s).")
                    break

            prev_calib = calib_res

        if first_calib is None:
            self.reset_ui()
            return

        rx = first_calib["rx"]
        ry = first_calib["ry"]
        rw = first_calib["rw"]
        rh = first_calib["rh"]
        left_gate_x = first_calib["left_gate_x"]
        right_gate_x = first_calib["right_gate_x"]

        self.saved_geometry = {
            "rx": rx, "ry": ry, "rw": rw, "rh": rh,
            "left_gate_x": left_gate_x, "right_gate_x": right_gate_x,
            "fault_curve_3pt": first_calib.get("fault_curve_3pt", (0.0, 0.0, 0.0)),
        }
        self._refresh_kpi_cards()

        try:
            default_profile_path = os.path.join(self.output_base_dir, "utolso_kalibracio.json")
            with open(default_profile_path, "w", encoding="utf-8") as f:
                json.dump(self._build_profile_dict(), f, indent=4, ensure_ascii=False)
        except OSError as e:
            logger.debug("Could not write default profile %s: %s", default_profile_path, e)

        self._launch_processing_thread(rx, ry, rw, rh, left_gate_x, right_gate_x)


    def _launch_processing_thread(self, rx, ry, rw, rh, left_gate_x, right_gate_x):
        try:
            dip_cooldown_sec = float(self.var_cooldown.get())
        except ValueError:
            dip_cooldown_sec = 0.50

        try:
            dip_min_dist_px = int(self.var_min_dist.get())
        except ValueError:
            dip_min_dist_px = 30

        try:
            gate_dist_cm = max(0.1, float(self.var_gate_cm.get()))
        except ValueError:
            gate_dist_cm = 60.0

        try:
            frame_stride = max(1, int(self.var_stride.get()))
        except ValueError:
            frame_stride = 1

        gate_px_span = max(1, right_gate_x - left_gate_x)
        px_per_cm = gate_px_span / gate_dist_cm

        roi_data = ROIConfig(
            rx=rx,
            ry=ry,
            rw=rw,
            rh=rh,
            left_gate_x=left_gate_x,
            right_gate_x=right_gate_x,
            dark_t=self.calib_dark_thresh,
            diff_t=self.calib_diff_thresh,
            ladder_t=self.calib_ladder_thresh,
            fault_pct=self.calib_fault_Ratio,
            z_active=bool(self.var_enable_zones.get()),
            kin_active=bool(self.var_enable_kinematics.get()),
            dip_cooldown_sec=dip_cooldown_sec,
            dip_min_dist_px=dip_min_dist_px,
            gate_dist_cm=gate_dist_cm,
            px_per_cm=px_per_cm,
            frame_stride=frame_stride,
            use_gpu=bool(self.var_use_gpu.get()),
            use_kalman=bool(self.var_use_kalman.get()),
            bidirectional=bool(self.var_bidirectional.get()),
            protocol_runs=self.var_protocol_runs.get(),
            lock_lr=bool(self.var_lock_lr_direction.get()),
        )

        try:
            max_workers = int(self.var_threads.get())
        except ValueError:
            max_workers = 4

        # Szálbiztos pillanatkép a Tk változókról (háttérszálak nem olvashatnak közvetlenül Tk változót)
        self._run_flags = {
            "use_gpu": bool(self.var_use_gpu.get()),
            "auto_calib": bool(self.var_auto_calib.get()),
            "moving_camera": bool(self.var_moving_camera.get()) if getattr(self, "var_moving_camera", None) is not None else False,
            "hotpad_mode": bool(self.var_hotpad_mode.get()) if getattr(self, "var_hotpad_mode", None) is not None else False,
            "hotpad_cutoff_sec": self._safe_hotpad_cutoff(),
            "hotpad_latency_mode": self._hotpad_latency_mode(),
            "hotpad_use_dlc": bool(self.var_hotpad_use_dlc.get()) if getattr(self, "var_hotpad_use_dlc", None) is not None else True,
            "hotpad_audit_video": bool(self.var_hotpad_audit_video.get()) if getattr(self, "var_hotpad_audit_video", None) is not None else True,
            "use_yolo_fusion": bool(self.var_yolo_fusion.get()),
            "dlc_superanimal": bool(self.var_dlc_superanimal.get()),
            "dlc_export_train": bool(self.var_dlc_export_train.get()),
            "enable_review": bool(self.var_enable_review.get()),
            "lock_lr_active": bool(self.var_lock_lr_direction.get()) and not bool(self.var_bidirectional.get()),
            "use_comma": bool(self.var_decimal.get().startswith(",")),
            "ladder_model_path": (self.var_ladder_model_path.get().strip() or None) if getattr(self, "var_ladder_model_path", None) is not None else None,
        }

        threading.Thread(
            target=self.execute_parallel_processing,
            args=(list(self.video_data), roi_data, max_workers),
            daemon=True
        ).start()


    # ==========================================================================
    # INTERACTIVE DIP & POSE INSPECTOR (MODERN SCIENTIFIC THEME)
    # ==========================================================================
    def open_review_window(self):
        P = self.PALETTE
        rev_win = tk.Toplevel(self.root)
        rev_win.title(f"{APP_NAME} — {self.tr('review_title')}")
        try:
            sw = rev_win.winfo_screenwidth()
            sh = rev_win.winfo_screenheight()
            rw_init = min(1240, max(740, sw - 60))
            rh_init = min(820, max(580, sh - 80))
            rev_win.geometry(f"{rw_init}x{rh_init}")
        except tk.TclError:
            rev_win.geometry("1240x820")
        rev_win.minsize(680, 520)
        rev_win.configure(bg=P["bg_main"])
        rev_win.transient(self.root)
        rev_win.grab_set()
        rev_win.lift()
        rev_win.focus_force()

        top_banner = tk.Frame(rev_win, bg=P["bg_card"], padx=18, pady=8, highlightthickness=1, highlightbackground=P["border"])
        top_banner.pack(side="top", fill="x")
        lbl_rev_help = tk.Label(
            top_banner,
            text=self.tr("review_banner_help"),
            bg=P["bg_card"], fg=P["text_muted"], font=(self.ui_font, 9),
            anchor="w", justify="left"
        )
        lbl_rev_help.pack(anchor="w", fill="x")

        # Pack bottom_bar at side="bottom" FIRST so Export button is never clipped!
        bottom_bar = tk.Frame(rev_win, bg=P["bg_main"], padx=16, pady=8)
        bottom_bar.pack(side="bottom", fill="x")

        body = tk.Frame(rev_win, bg=P["bg_main"], padx=16, pady=10)
        body.pack(side="top", fill="both", expand=True)

        left_outer, left_panel, _, _ = self._create_section_card(
            body, self.tr("events_table_title"), P["blue"], self.tr("badge_events")
        )
        left_outer.pack_propagate(False)

        cols = ("ego", "run", "sec", "part", "valid", "save")
        dip_tree = ttk.Treeview(left_panel, columns=cols, show="headings", height=10, selectmode="browse")
        dip_tree.heading("ego", text=self.tr("col_rev_id"))
        dip_tree.heading("run", text=self.tr("col_rev_run"))
        dip_tree.heading("sec", text=self.tr("col_rev_sec"))
        dip_tree.heading("part", text=self.tr("col_rev_part"))
        dip_tree.heading("valid", text=self.tr("col_rev_valid"))
        dip_tree.heading("save", text=self.tr("col_rev_save"))

        dip_tree.column("ego", width=60, minwidth=45, anchor="center")
        dip_tree.column("run", width=55, minwidth=40, anchor="center")
        dip_tree.column("sec", width=65, minwidth=50, anchor="center")
        dip_tree.column("part", width=155, minwidth=95, anchor="center")
        dip_tree.column("valid", width=85, minwidth=60, anchor="center")
        dip_tree.column("save", width=65, minwidth=45, anchor="center")
        dip_tree.pack(side="left", fill="both", expand=True)

        sb = ttk.Scrollbar(left_panel, orient="vertical", command=dip_tree.yview)
        sb.pack(side="right", fill="y")
        dip_tree.configure(yscrollcommand=sb.set)

        last_dip_tree_w = [0]

        def _on_dip_tree_configure(event=None):
            tw = dip_tree.winfo_width()
            if tw <= 60 or abs(tw - last_dip_tree_w[0]) < 4:
                return
            last_dip_tree_w[0] = tw
            avail = max(300, tw - 4)
            w_ego = max(48, int(avail * 0.12))
            w_run = max(44, int(avail * 0.11))
            w_sec = max(54, int(avail * 0.13))
            w_val = max(64, int(avail * 0.17))
            w_sav = max(48, int(avail * 0.12))
            w_prt = max(95, avail - w_ego - w_run - w_sec - w_val - w_sav)
            dip_tree.column("ego", width=w_ego)
            dip_tree.column("run", width=w_run)
            dip_tree.column("sec", width=w_sec)
            dip_tree.column("part", width=w_prt)
            dip_tree.column("valid", width=w_val)
            dip_tree.column("save", width=w_sav)

        dip_tree.bind("<Configure>", _on_dip_tree_configure)

        right_outer, right_panel, _, _ = self._create_section_card(
            body, self.tr("inspector_canvas_title"), P["teal"], self.tr("badge_inspector")
        )
        right_outer.pack_propagate(False)

        # Pack ctrl_box at side="bottom" FIRST so inspector buttons are never pushed off by canvas!
        ctrl_box = tk.Frame(right_panel, bg=P["bg_card"])
        ctrl_box.pack(side="bottom", fill="x")

        canvas_view = tk.Canvas(right_panel, bg=P["bg_main"], highlightthickness=0, cursor="crosshair")
        canvas_view.pack(side="top", fill="both", expand=True, pady=(0, 8))

        dip_lookup = {}
        ordered_iids = []
        item_counter = 0
        for res in self.pending_results:
            for r in res["runs"]:
                for d in r["dips"]:
                    iid = f"dip_{item_counter}"
                    item_counter += 1
                    ordered_iids.append(iid)
                    dip_lookup[iid] = (res, r, d)
                    val_str = self.tr("val_valid") if d["valid"] else self.tr("val_ignored")
                    save_str = self.tr("val_yes") if d["save_crop"] else self.tr("val_no")
                    dip_tree.insert(
                        "", "end", iid=iid,
                        values=(
                            f"#{res['animal_id']}",
                            f"#{r['run_num']}",
                            f"{d['sec']:.2f}s",
                            d.get("dlc_part", "MANCS (Lábhiba)"),
                            val_str,
                            save_str
                        )
                    )

        current_iid = [None]
        photo_ref = [None]

        view_state = {
            "zoom": 1.0,
            "cx": 0.5,
            "cy": 0.5,
            "drag_start": None
        }

        def render_preview(iid=None):
            if not rev_win.winfo_exists():
                return
            if iid is None:
                iid = current_iid[0]
            if not iid or iid not in dip_lookup:
                return
            res, _, d = dip_lookup[iid]
            rx, ry, rw, rh, _, _, _, _, _, fault_pct, *_ = res["roi_data"]
            fault_y_glob = ry + int(rh * (fault_pct / 100.0))

            raw_frame = decode_frame_compressed(d["frame_buf"])
            if raw_frame is None:
                return
            disp = raw_frame.copy()
            fh, fw = disp.shape[:2]

            if d.get("fault_curve_poly") is not None:
                f_curve = eval_fault_curve_poly_local(d["fault_curve_poly"], fw, fh)
                xs_c = np.linspace(0, fw - 1, 72, dtype=np.int32)
                pts_c = np.array([[int(x), int(f_curve[int(x)])] for x in xs_c], dtype=np.int32)
                cv2.polylines(disp, [pts_c.reshape(-1, 1, 2)], False, (0, 0, 255), 2, cv2.LINE_AA)
            elif "fault_y_at_dip" in d:
                fy_d = int(round(d["fault_y_at_dip"]))
                cv2.line(disp, (rx, fy_d), (rx + rw, fy_d), (0, 0, 255), 2)
            else:
                cv2.line(disp, (rx, fault_y_glob), (rx + rw, fault_y_glob), (0, 0, 255), 2)

            anat = d.get("anatomy")
            ox, oy = d.get("roi_offset", (rx, ry))
            if anat is not None:
                self._draw_rodent_skeleton(disp, anat, offset_x=ox, offset_y=oy)

            part_str = d.get("dlc_part", "MANCS (Lábhiba)")
            dx, dy = int(d["x"]), int(d["y"])

            if d["valid"]:
                cv2.circle(disp, (dx, dy), 18, (0, 0, 255), 3)
                status_str = f"VALID ({d['sec']:.2f}s) -> [{part_str}]"
                if d["save_crop"]:
                    status_str += " [SNAPSHOT]"
                cv2.putText(disp, status_str, (25, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
            else:
                cv2.circle(disp, (dx, dy), 18, (128, 128, 128), 2)
                cv2.putText(
                    disp, f"IGNORED ({d['sec']:.2f}s) [{part_str}]",
                    (25, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (160, 160, 160), 2
                )

            z = view_state["zoom"]
            if z > 1.01:
                vw = max(40.0, fw / z)
                vh = max(30.0, fh / z)
                cx_px = view_state["cx"] * fw
                cy_px = view_state["cy"] * fh
                x1 = int(np.clip(cx_px - vw / 2.0, 0, max(0, fw - vw)))
                y1 = int(np.clip(cy_px - vh / 2.0, 0, max(0, fh - vh)))
                view_state["cx"] = (x1 + vw / 2.0) / float(fw)
                view_state["cy"] = (y1 + vh / 2.0) / float(fh)
                disp = disp[y1:y1 + int(vh), x1:x1 + int(vw)]

            cw = max(120, canvas_view.winfo_width())
            ch = max(100, canvas_view.winfo_height())
            scale = min(cw / float(disp.shape[1]), ch / float(disp.shape[0]))
            tw = max(10, int(disp.shape[1] * scale))
            th = max(10, int(disp.shape[0] * scale))

            resized = cv2.resize(disp, (tw, th), interpolation=cv2.INTER_LINEAR)
            if tw >= 250 and th >= 45:
                cv2.rectangle(resized, (8, th - 32), (240, th - 8), (18, 22, 28), -1)
                cv2.putText(resized, f"Zoom: {z:.2f}x (Wheel / Drag)", (15, th - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (16, 185, 129), 1)

            ok, buf = cv2.imencode(".ppm", resized)
            if ok:
                photo = tk.PhotoImage(data=buf.tobytes())
                photo_ref[0] = photo
                canvas_view.delete("all")
                canvas_view.create_image(cw // 2, ch // 2, image=photo, anchor="center")

        def on_canvas_wheel(event):
            if getattr(event, "num", None) == 4 or getattr(event, "delta", 0) > 0:
                factor = 1.25
            else:
                factor = 1.0 / 1.25

            old_z = view_state["zoom"]
            new_z = float(np.clip(old_z * factor, 1.0, 8.0))
            if abs(new_z - old_z) > 1e-3:
                cw = max(1, canvas_view.winfo_width())
                ch = max(1, canvas_view.winfo_height())
                rel_x = (event.x / float(cw)) - 0.5
                rel_y = (event.y / float(ch)) - 0.5
                view_state["cx"] = float(np.clip(view_state["cx"] + rel_x * (1.0 / old_z - 1.0 / new_z), 0.05, 0.95))
                view_state["cy"] = float(np.clip(view_state["cy"] + rel_y * (1.0 / old_z - 1.0 / new_z), 0.05, 0.95))
                view_state["zoom"] = new_z
                render_preview()

        def on_canvas_drag_start(event):
            view_state["drag_start"] = (event.x, event.y, view_state["cx"], view_state["cy"])

        def on_canvas_drag_move(event):
            if view_state["drag_start"] is None or view_state["zoom"] <= 1.01:
                return
            sx, sy, scx, scy = view_state["drag_start"]
            cw = max(1, canvas_view.winfo_width())
            ch = max(1, canvas_view.winfo_height())
            dx_norm = (event.x - sx) / float(cw * view_state["zoom"])
            dy_norm = (event.y - sy) / float(ch * view_state["zoom"])
            view_state["cx"] = float(np.clip(scx - dx_norm, 0.05, 0.95))
            view_state["cy"] = float(np.clip(scy - dy_norm, 0.05, 0.95))
            render_preview()

        def reset_zoom(event=None):
            iid = current_iid[0]
            if iid and iid in dip_lookup:
                _, _, d = dip_lookup[iid]
                raw = decode_frame_compressed(d["frame_buf"])
                if raw is not None:
                    fh, fw = raw.shape[:2]
                    view_state["cx"] = d["x"] / float(fw)
                    view_state["cy"] = d["y"] / float(fh)
            else:
                view_state["cx"], view_state["cy"] = 0.5, 0.5
            view_state["zoom"] = 1.0
            render_preview()
            return "break"

        def zoom_to_dip(factor=2.4):
            iid = current_iid[0]
            if iid and iid in dip_lookup:
                _, _, d = dip_lookup[iid]
                raw = decode_frame_compressed(d["frame_buf"])
                if raw is not None:
                    fh, fw = raw.shape[:2]
                    view_state["cx"] = d["x"] / float(fw)
                    view_state["cy"] = d["y"] / float(fh)
            view_state["zoom"] = factor if view_state["zoom"] < 1.5 else 1.0
            render_preview()
            return "break"

        rev_canvas_cfg = {"w": 0, "h": 0, "after_id": None}

        def _on_rev_canvas_configure(event):
            if abs(event.width - rev_canvas_cfg["w"]) < 2 and abs(event.height - rev_canvas_cfg["h"]) < 2:
                return
            rev_canvas_cfg["w"] = event.width
            rev_canvas_cfg["h"] = event.height
            if rev_canvas_cfg["after_id"] is not None:
                try:
                    rev_win.after_cancel(rev_canvas_cfg["after_id"])
                except tk.TclError:
                    pass
            rev_canvas_cfg["after_id"] = rev_win.after(16, render_preview)

        canvas_view.bind("<MouseWheel>", on_canvas_wheel)
        canvas_view.bind("<Button-4>", on_canvas_wheel)
        canvas_view.bind("<Button-5>", on_canvas_wheel)
        canvas_view.bind("<ButtonPress-1>", on_canvas_drag_start)
        canvas_view.bind("<B1-Motion>", on_canvas_drag_move)
        canvas_view.bind("<ButtonPress-3>", on_canvas_drag_start)
        canvas_view.bind("<B3-Motion>", on_canvas_drag_move)
        canvas_view.bind("<Configure>", _on_rev_canvas_configure)

        def update_tree_row(iid):
            res, r, d = dip_lookup[iid]
            val_str = self.tr("val_valid") if d["valid"] else self.tr("val_ignored")
            save_str = self.tr("val_yes") if d["save_crop"] else self.tr("val_no")
            dip_tree.item(
                iid,
                values=(
                    f"#{res['animal_id']}",
                    f"#{r['run_num']}",
                    f"{d['sec']:.2f}s",
                    d.get("dlc_part", "MANCS (Lábhiba)"),
                    val_str,
                    save_str
                )
            )

        def on_select(event=None):
            sel = dip_tree.selection()
            if not sel:
                return
            iid = sel[0]
            current_iid[0] = iid
            _, _, d = dip_lookup[iid]
            raw = decode_frame_compressed(d["frame_buf"])
            if raw is not None:
                fh, fw = raw.shape[:2]
                view_state["cx"] = d["x"] / float(fw)
                view_state["cy"] = d["y"] / float(fh)
            render_preview(iid)

        def step_selection(delta):
            if not ordered_iids:
                return
            curr = current_iid[0]
            if curr in ordered_iids:
                idx = ordered_iids.index(curr)
                new_idx = max(0, min(len(ordered_iids) - 1, idx + delta))
            else:
                new_idx = 0
            target = ordered_iids[new_idx]
            dip_tree.selection_set(target)
            dip_tree.focus(target)
            dip_tree.see(target)
            on_select()

        def hotkey_toggle_valid(event=None):
            iid = current_iid[0]
            if not iid:
                return
            _, _, d = dip_lookup[iid]
            d["valid"] = not d["valid"]
            if not d["valid"]:
                d["save_crop"] = False
            update_tree_row(iid)
            render_preview(iid)
            return "break"

        def hotkey_cycle_part(event=None):
            iid = current_iid[0]
            if not iid:
                return
            _, _, d = dip_lookup[iid]
            subcode = DLCAddonManager.resolve_limb_subtype(
                d.get("dlc_code", "PAW"),
                d.get("dlc_part", "MELLSŐ LÁB (Lábhiba)"),
                d.get("dlc_subcode"),
            )
            if subcode == "FOREPAW":
                d["dlc_code"] = "PAW"
                d["dlc_subcode"] = "HINDPAW"
                d["dlc_part"] = "HÁTSÓ LÁB (Lábhiba)"
            elif subcode == "HINDPAW":
                d["dlc_code"] = "NOSE"
                d["dlc_subcode"] = "NOSE"
                d["dlc_part"] = "ORR (Exploráció)"
            elif subcode == "NOSE":
                d["dlc_code"] = "HIND_TAIL"
                d["dlc_subcode"] = "HIND_TAIL"
                d["dlc_part"] = "FAROK (Billenés)"
            else:
                d["dlc_code"] = "PAW"
                d["dlc_subcode"] = "FOREPAW"
                d["dlc_part"] = "MELLSŐ LÁB (Lábhiba)"
            update_tree_row(iid)
            render_preview(iid)
            return "break"

        def set_part_forepaw(event=None):
            iid = current_iid[0]
            if not iid:
                return "break"
            _, _, d = dip_lookup[iid]
            d["dlc_code"] = "PAW"
            d["dlc_subcode"] = "FOREPAW"
            d["dlc_part"] = "MELLSŐ LÁB (Lábhiba)"
            d["valid"] = True
            update_tree_row(iid)
            render_preview(iid)
            return "break"

        def set_part_hindpaw(event=None):
            iid = current_iid[0]
            if not iid:
                return "break"
            _, _, d = dip_lookup[iid]
            d["dlc_code"] = "PAW"
            d["dlc_subcode"] = "HINDPAW"
            d["dlc_part"] = "HÁTSÓ LÁB (Lábhiba)"
            d["valid"] = True
            update_tree_row(iid)
            render_preview(iid)
            return "break"

        def set_part_nose(event=None):
            iid = current_iid[0]
            if not iid:
                return "break"
            _, _, d = dip_lookup[iid]
            d["dlc_code"] = "NOSE"
            d["dlc_subcode"] = "NOSE"
            d["dlc_part"] = "ORR (Exploráció)"
            d["valid"] = True
            update_tree_row(iid)
            render_preview(iid)
            return "break"

        def set_part_tail(event=None):
            iid = current_iid[0]
            if not iid:
                return "break"
            _, _, d = dip_lookup[iid]
            d["dlc_code"] = "HIND_TAIL"
            d["dlc_subcode"] = "HIND_TAIL"
            d["dlc_part"] = "FAROK (Billenés)"
            d["valid"] = True
            update_tree_row(iid)
            render_preview(iid)
            return "break"

        def on_canvas_shift_click(event):
            iid = current_iid[0]
            if not iid or iid not in dip_lookup:
                return
            _, _, d = dip_lookup[iid]
            raw_frame = decode_frame_compressed(d["frame_buf"])
            if raw_frame is None:
                return
            fh, fw = raw_frame.shape[:2]

            cw = max(120, canvas_view.winfo_width())
            ch = max(100, canvas_view.winfo_height())
            z = view_state["zoom"]
            if z > 1.01:
                vw = max(40.0, fw / z)
                vh = max(30.0, fh / z)
                cx_px = view_state["cx"] * fw
                cy_px = view_state["cy"] * fh
                x1 = int(np.clip(cx_px - vw / 2.0, 0, max(0, fw - vw)))
                y1 = int(np.clip(cy_px - vh / 2.0, 0, max(0, fh - vh)))
                disp_w, disp_h = int(vw), int(vh)
            else:
                x1, y1 = 0, 0
                disp_w, disp_h = fw, fh

            scale = min(cw / float(disp_w), ch / float(disp_h))
            tw = max(10, int(disp_w * scale))
            th = max(10, int(disp_h * scale))
            img_left = (cw - tw) / 2.0
            img_top = (ch - th) / 2.0

            rx = event.x - img_left
            ry = event.y - img_top
            if 0 <= rx < tw and 0 <= ry < th:
                orig_x = int(np.clip(x1 + rx / scale, 0, fw - 1))
                orig_y = int(np.clip(y1 + ry / scale, 0, fh - 1))
                d["x"] = orig_x
                d["y"] = orig_y
                d["manual_relocated"] = True
                d["valid"] = True
                update_tree_row(iid)
                render_preview(iid)

        def hotkey_toggle_save(event=None):
            iid = current_iid[0]
            if not iid:
                return
            _, _, d = dip_lookup[iid]
            d["save_crop"] = not d["save_crop"]
            if d["save_crop"]:
                d["valid"] = True
            update_tree_row(iid)
            render_preview(iid)
            return "break"

        quick_btn_row = tk.Frame(ctrl_box, bg=P["bg_panel"], pady=5, padx=6)
        quick_btn_row.pack(fill="x")

        btn_r_prev = ttk.Button(quick_btn_row, text=self.tr("btn_prev"), command=lambda: step_selection(-1), style="Ghost.TButton")
        ToolTip(btn_r_prev, lambda: self.tr("tt_rev_prev"))

        btn_r_next = ttk.Button(quick_btn_row, text=self.tr("btn_next"), command=lambda: step_selection(1), style="Ghost.TButton")
        ToolTip(btn_r_next, lambda: self.tr("tt_rev_next"))

        btn_r_valid = ttk.Button(quick_btn_row, text=self.tr("btn_toggle_valid"), command=hotkey_toggle_valid, style="SoftRed.TButton")
        ToolTip(btn_r_valid, lambda: self.tr("tt_rev_valid"))

        btn_r_part = ttk.Button(quick_btn_row, text=self.tr("btn_cycle_part"), command=hotkey_cycle_part, style="Teal.TButton")
        ToolTip(btn_r_part, lambda: self.tr("tt_rev_part"))

        btn_r_zoom = ttk.Button(quick_btn_row, text="2.5× [Z]", command=lambda: zoom_to_dip(2.5), style="Ghost.TButton")
        ToolTip(btn_r_zoom, lambda: self.tr("tt_rev_zoom"))

        btn_r_reset = ttk.Button(quick_btn_row, text="1.0× [R]", command=reset_zoom, style="Ghost.TButton")
        ToolTip(btn_r_reset, lambda: self.tr("tt_rev_reset"))

        btn_r_crop = ttk.Button(quick_btn_row, text=self.tr("btn_toggle_crop"), command=hotkey_toggle_save, style="Primary.TButton")
        ToolTip(btn_r_crop, lambda: self.tr("tt_rev_crop"))

        rev_qbtn_mode = [None]

        def _apply_rev_qbtn_layout(mode):
            if rev_qbtn_mode[0] == mode:
                return
            rev_qbtn_mode[0] = mode
            all_qbtns = (btn_r_prev, btn_r_next, btn_r_valid, btn_r_part, btn_r_zoom, btn_r_reset, btn_r_crop)
            for b in all_qbtns:
                b.grid_forget()
            if mode == "1row":
                for c in range(7):
                    quick_btn_row.grid_columnconfigure(c, weight=1)
                for idx, b in enumerate(all_qbtns):
                    b.grid(row=0, column=idx, sticky="ew", padx=2, pady=0)
            else:
                for c in range(4):
                    quick_btn_row.grid_columnconfigure(c, weight=1)
                for c in range(4, 7):
                    quick_btn_row.grid_columnconfigure(c, weight=0)
                btn_r_prev.grid(row=0, column=0, sticky="ew", padx=2, pady=(0, 3))
                btn_r_next.grid(row=0, column=1, sticky="ew", padx=2, pady=(0, 3))
                btn_r_valid.grid(row=0, column=2, sticky="ew", padx=2, pady=(0, 3))
                btn_r_part.grid(row=0, column=3, sticky="ew", padx=2, pady=(0, 3))
                btn_r_zoom.grid(row=1, column=0, sticky="ew", padx=2)
                btn_r_reset.grid(row=1, column=1, sticky="ew", padx=2)
                btn_r_crop.grid(row=1, column=2, columnspan=2, sticky="ew", padx=2)

        _apply_rev_qbtn_layout("2row")

        direct_part_row = tk.Frame(ctrl_box, bg=P["bg_panel"], pady=4, padx=6)
        direct_part_row.pack(fill="x", pady=(2, 0))

        part_btns_line = tk.Frame(direct_part_row, bg=P["bg_panel"])
        part_btns_line.pack(fill="x")

        tk.Label(
            part_btns_line, text=self.tr("rev_quick_part_lbl"),
            bg=P["bg_panel"], fg=P["text_muted"], font=(self.ui_font, 8, "bold")
        ).pack(side="left", padx=(0, 6))

        btn_dp_fore = ttk.Button(part_btns_line, text=self.tr("rev_fore_btn"), command=set_part_forepaw, style="Ghost.TButton")
        btn_dp_fore.pack(side="left", fill="x", expand=True, padx=2)
        ToolTip(btn_dp_fore, lambda: self.tr("tt_rev_fore"))

        btn_dp_hind = ttk.Button(part_btns_line, text=self.tr("rev_hind_btn"), command=set_part_hindpaw, style="Ghost.TButton")
        btn_dp_hind.pack(side="left", fill="x", expand=True, padx=2)
        ToolTip(btn_dp_hind, lambda: self.tr("tt_rev_hind"))

        btn_dp_nose = ttk.Button(part_btns_line, text=self.tr("rev_nose_btn"), command=set_part_nose, style="Ghost.TButton")
        btn_dp_nose.pack(side="left", fill="x", expand=True, padx=2)
        ToolTip(btn_dp_nose, lambda: self.tr("tt_rev_nose"))

        btn_dp_tail = ttk.Button(part_btns_line, text=self.tr("rev_tail_btn"), command=set_part_tail, style="Ghost.TButton")
        btn_dp_tail.pack(side="left", fill="x", expand=True, padx=2)
        ToolTip(btn_dp_tail, lambda: self.tr("tt_rev_tail"))

        tk.Label(
            direct_part_row, text=self.tr("rev_shift_hint"),
            bg=P["bg_panel"], fg=P["cyan"], font=(self.ui_font, 8), anchor="w"
        ).pack(fill="x", pady=(3, 0))

        rev_layout_state = {"mode": None, "last_w": 0}

        def _apply_rev_body_layout(mode, win_w):
            left_w = min(530, max(350, int(win_w * 0.42)))
            if rev_layout_state["mode"] != mode:
                rev_layout_state["mode"] = mode
                left_outer.grid_forget()
                right_outer.grid_forget()
                if mode == "split":
                    body.grid_rowconfigure(0, weight=1, minsize=260)
                    body.grid_rowconfigure(1, weight=0, minsize=0)
                    body.grid_columnconfigure(0, weight=0, minsize=left_w)
                    body.grid_columnconfigure(1, weight=1, minsize=340)
                    left_outer.config(width=left_w)
                    left_outer.grid(row=0, column=0, sticky="nsew", padx=(0, 10), pady=0)
                    right_outer.grid(row=0, column=1, sticky="nsew", padx=0, pady=0)
                else:
                    body.grid_rowconfigure(0, weight=2, minsize=175)
                    body.grid_rowconfigure(1, weight=3, minsize=250)
                    body.grid_columnconfigure(0, weight=1, minsize=280)
                    body.grid_columnconfigure(1, weight=0, minsize=0)
                    left_outer.config(width=max(280, win_w - 32))
                    left_outer.grid(row=0, column=0, sticky="nsew", padx=0, pady=(0, 8))
                    right_outer.grid(row=1, column=0, sticky="nsew", padx=0, pady=0)
            elif mode == "split":
                cur_min = body.grid_columnconfigure(0).get("minsize", 0)
                if abs(left_w - cur_min) >= 6:
                    body.grid_columnconfigure(0, weight=0, minsize=left_w)
                    left_outer.config(width=left_w)

        _apply_rev_body_layout("split", 1240)

        def _on_rev_win_configure(event=None):
            if event is not None and event.widget is not rev_win:
                return
            w = rev_win.winfo_width()
            if w <= 100 or abs(w - rev_layout_state["last_w"]) < 4:
                return
            rev_layout_state["last_w"] = w
            lbl_rev_help.config(wraplength=max(260, w - 40))

            target_mode = rev_layout_state["mode"] or "split"
            if target_mode == "split" and w < 860:
                target_mode = "stacked"
            elif target_mode == "stacked" and w >= 890:
                target_mode = "split"
            _apply_rev_body_layout(target_mode, w)

            right_avail_w = (w - 32) if target_mode == "stacked" else (w - min(530, max(350, int(w * 0.42))) - 44)
            if rev_qbtn_mode[0] == "1row" and right_avail_w < 760:
                _apply_rev_qbtn_layout("2row")
            elif rev_qbtn_mode[0] == "2row" and right_avail_w >= 790:
                _apply_rev_qbtn_layout("1row")

        rev_win.bind("<Configure>", _on_rev_win_configure)

        canvas_view.bind("<Shift-Button-1>", on_canvas_shift_click)

        dip_tree.bind("<<TreeviewSelect>>", on_select)
        if ordered_iids:
            dip_tree.selection_set(ordered_iids[0])
            dip_tree.focus(ordered_iids[0])
            rev_win.after(80, on_select)

        def save_to_training_db():
            target_dir = os.path.join(self.output_base_dir, "DLC_Tanitokepek_Export")
            n_exp = self.dlc_addon.export_training_dataset(self.pending_results, target_dir)
            messagebox.showinfo(
                APP_NAME,
                self.tr("msg_rev_exported", n=n_exp, path=target_dir),
                parent=rev_win
            )

        btn_r_train = ttk.Button(
            bottom_bar, text=self.tr("rev_save_train_btn"),
            command=save_to_training_db, style="Teal.TButton"
        )
        btn_r_train.pack(side="left")
        ToolTip(btn_r_train, lambda: self.tr("rev_save_train_tt"))

        def confirm_and_close(event=None):
            try:
                rev_win.grab_release()
            except (tk.TclError, RuntimeError) as e:
                logger.debug("Review window grab release skipped: %s", e)
            rev_win.destroy()
            self.finalize_and_export_all()

        for k in ("<Up>", "<Left>"):
            rev_win.bind(k, lambda e: (step_selection(-1), "break")[1])
        for k in ("<Down>", "<Right>"):
            rev_win.bind(k, lambda e: (step_selection(1), "break")[1])
        for k in ("<a>", "<A>"):
            rev_win.bind(k, lambda e: step_selection(-1))
        for k in ("<d>", "<D>"):
            rev_win.bind(k, lambda e: step_selection(1))
        for k in ("<space>", "<Delete>", "<BackSpace>", "<x>", "<X>"):
            rev_win.bind(k, hotkey_toggle_valid)
        for k in ("<t>", "<T>"):
            rev_win.bind(k, hotkey_cycle_part)
        for k in ("1", "<m>", "<M>"):
            rev_win.bind(k, set_part_forepaw)
        for k in ("2", "<h>", "<H>"):
            rev_win.bind(k, set_part_hindpaw)
        for k in ("3", "<o>", "<O>"):
            rev_win.bind(k, set_part_nose)
        for k in ("4", "<f>", "<F>"):
            rev_win.bind(k, set_part_tail)
        for k in ("<s>", "<S>"):
            rev_win.bind(k, hotkey_toggle_save)
        for k in ("<z>", "<Z>"):
            rev_win.bind(k, lambda e: zoom_to_dip(2.5))
        for k in ("<r>", "<R>"):
            rev_win.bind(k, reset_zoom)
        rev_win.bind("<Return>", confirm_and_close)

        btn_r_export = ttk.Button(
            bottom_bar, text=self.tr("btn_confirm_export"),
            command=confirm_and_close, style="Emerald.TButton"
        )
        btn_r_export.pack(side="right")
        ToolTip(btn_r_export, lambda: self.tr("tt_rev_export"))

        rev_win.protocol("WM_DELETE_WINDOW", confirm_and_close)


    def open_hotpad_review_window(self):
        if hpe is None:
            self.finalize_and_export_all()
            return
        P = self.PALETTE
        rev_win = tk.Toplevel(self.root)
        rev_win.title(f"{APP_NAME} — {self.tr('hp_review_title')}")
        try:
            sw = rev_win.winfo_screenwidth()
            sh = rev_win.winfo_screenheight()
            rev_win.geometry(f"{min(1240, max(760, sw - 60))}x{min(820, max(580, sh - 80))}")
        except tk.TclError:
            rev_win.geometry("1240x820")
        rev_win.minsize(700, 520)
        rev_win.configure(bg=P["bg_main"])
        rev_win.transient(self.root)
        rev_win.grab_set()
        rev_win.lift()
        rev_win.focus_force()

        top_banner = tk.Frame(rev_win, bg=P["bg_card"], padx=18, pady=8, highlightthickness=1, highlightbackground=P["border"])
        top_banner.pack(side="top", fill="x")
        tk.Label(
            top_banner, text=self.tr("hp_review_banner"),
            bg=P["bg_card"], fg=P["text_muted"], font=(self.ui_font, 9), anchor="w", justify="left"
        ).pack(anchor="w", fill="x")

        bottom_bar = tk.Frame(rev_win, bg=P["bg_main"], padx=16, pady=8)
        bottom_bar.pack(side="bottom", fill="x")

        body = tk.Frame(rev_win, bg=P["bg_main"], padx=16, pady=10)
        body.pack(side="top", fill="both", expand=True)
        body.grid_rowconfigure(0, weight=1)
        body.grid_columnconfigure(0, weight=5)
        body.grid_columnconfigure(1, weight=7)

        left_outer, left_panel, _, _ = self._create_section_card(
            body, self.tr("events_table_title"), P["blue"], self.tr("badge_events")
        )
        left_outer.grid(row=0, column=0, sticky="nsew", padx=(0, 8))

        # Per-subject t0 control bar
        t0_bar = tk.Frame(left_panel, bg=P["bg_panel"], padx=8, pady=6, highlightthickness=1, highlightbackground=P["border"])
        t0_bar.pack(side="top", fill="x", pady=(0, 8))

        hotpad_results = [r for r in self.pending_results if r.get("mode") == "hotpad"]
        if not hotpad_results:
            rev_win.destroy()
            self.finalize_and_export_all()
            return

        subj_names = [f"#{r['animal_id']} ({r['video_name']})" for r in hotpad_results]
        var_subj = tk.StringVar(value=subj_names[0])
        var_t0_info = tk.StringVar(value="")

        tk.Label(t0_bar, text=self.tr("hp_t0_label"), bg=P["bg_panel"], fg=P["text_muted"], font=(self.ui_font, 8, "bold")).pack(side="left", padx=(0, 6))
        combo_subj = ttk.Combobox(t0_bar, textvariable=var_subj, values=subj_names, state="readonly", width=22)
        combo_subj.pack(side="left", padx=(0, 6))
        lbl_t0_val = tk.Label(t0_bar, textvariable=var_t0_info, bg=P["bg_panel"], fg=P["emerald"], font=(self.mono_font, 9, "bold"))
        lbl_t0_val.pack(side="left", padx=(0, 6))

        cols = ("ego", "type", "start", "end", "dur", "valid")
        ev_tree = ttk.Treeview(left_panel, columns=cols, show="headings", height=12, selectmode="browse")
        for col_k, tr_k, w_c in [
            ("ego", "hp_col_id", 75),
            ("type", "hp_col_type", 130),
            ("start", "hp_col_start", 75),
            ("end", "hp_col_end", 75),
            ("dur", "hp_col_dur", 65),
            ("valid", "hp_col_valid", 80),
        ]:
            ev_tree.heading(col_k, text=self.tr(tr_k))
            ev_tree.column(col_k, width=w_c, minwidth=50, anchor="center")
        ev_tree.pack(side="left", fill="both", expand=True)

        sb = ttk.Scrollbar(left_panel, orient="vertical", command=ev_tree.yview)
        sb.pack(side="right", fill="y")
        ev_tree.configure(yscrollcommand=sb.set)

        right_outer, right_panel, _, _ = self._create_section_card(
            body, self.tr("inspector_canvas_title"), P["teal"], self.tr("badge_inspector")
        )
        right_outer.grid(row=0, column=1, sticky="nsew")

        ctrl_box = tk.Frame(right_panel, bg=P["bg_card"])
        ctrl_box.pack(side="bottom", fill="x")
        canvas_view = tk.Canvas(right_panel, bg=P["bg_main"], highlightthickness=0, cursor="crosshair")
        canvas_view.pack(side="top", fill="both", expand=True, pady=(0, 8))

        ev_lookup = {}
        ordered_iids = []
        current_iid = [None]
        showing_t0_frame = [False]
        photo_ref = [None]

        def active_subject_res():
            idx = subj_names.index(var_subj.get()) if var_subj.get() in subj_names else 0
            return hotpad_results[idx]

        def refresh_t0_label():
            r_cur = active_subject_res()
            sm_cur = r_cur.get("summary") or {}
            at_txt = ""
            if sm_cur.get("animal_time_s") is not None:
                at_txt = f" | Állat ideje: {sm_cur['animal_time_s']:.2f}s ({sm_cur.get('animal_time_source', '')})"
            var_t0_info.set(f"t0={r_cur['t0_sec']:.2f}s | {r_cur['measured_duration_s']:.2f}s{at_txt}")

        def rebuild_tree(select_iid=None):
            ev_tree.delete(*ev_tree.get_children())
            ev_lookup.clear()
            ordered_iids.clear()
            cnt = 0
            for res in hotpad_results:
                for ev in res.get("events", []):
                    iid = f"hp_{cnt}"
                    cnt += 1
                    ordered_iids.append(iid)
                    ev_lookup[iid] = (res, ev)
                    lbl_t = ev["type_label_hu"] if self.lang == "hu" else ev["type_label_en"]
                    val_str = self.tr("val_valid") if ev.get("valid", True) else self.tr("val_ignored")
                    ev_tree.insert(
                        "", "end", iid=iid,
                        values=(f"#{res['animal_id']}", lbl_t, f"{ev['start_rel_s']:.2f}s", f"{ev['end_rel_s']:.2f}s", f"{ev['duration_s']:.2f}s", val_str)
                    )
            if select_iid and select_iid in ev_lookup:
                ev_tree.selection_set(select_iid)
                ev_tree.focus(select_iid)
                ev_tree.see(select_iid)
                current_iid[0] = select_iid
            elif ordered_iids:
                ev_tree.selection_set(ordered_iids[0])
                ev_tree.focus(ordered_iids[0])
                current_iid[0] = ordered_iids[0]
            else:
                current_iid[0] = None
                showing_t0_frame[0] = True
            refresh_t0_label()

        def render_preview():
            if not rev_win.winfo_exists():
                return
            if showing_t0_frame[0] or not current_iid[0] or current_iid[0] not in ev_lookup:
                res = active_subject_res()
                raw = hpe.decode_frame_jpg(res.get("t0_frame_buf"))
                if raw is None:
                    return
                disp = raw.copy()
                hpe.draw_topview_skeleton(disp, res.get("t0_keypoints"))
                bx, by, bw, bh = res.get("plate_bbox", (0, 0, disp.shape[1], disp.shape[0]))
                cv2.rectangle(disp, (bx, by), (bx + bw, by + bh), (16, 185, 129), 2)
                cv2.putText(
                    disp, f"ID #{res['animal_id']} | t0 START = {res['t0_sec']:.2f}s (Timer 0.00s)",
                    (24, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (16, 255, 160), 2
                )
            else:
                res, ev = ev_lookup[current_iid[0]]
                raw = hpe.decode_frame_jpg(ev.get("frame_buf"))
                if raw is None:
                    return
                disp = raw.copy()
                hpe.draw_topview_skeleton(disp, ev.get("keypoints"))
                col = hpe.EVENT_COLORS_BGR.get(ev["type_code"], (0, 200, 255)) if ev.get("valid", True) else (150, 150, 150)
                st_tag = "VALID" if ev.get("valid", True) else "IGNORED"
                lbl_t = ev["type_label_en"] if self.lang == "en" else ev["type_code"]
                cv2.putText(
                    disp,
                    f"ID #{res['animal_id']} | {st_tag} | {lbl_t} ({ev['start_rel_s']:.2f}s - {ev['end_rel_s']:.2f}s)",
                    (24, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.78, col, 2
                )

            cw = max(120, canvas_view.winfo_width())
            ch = max(100, canvas_view.winfo_height())
            scale = min(cw / float(disp.shape[1]), ch / float(disp.shape[0]))
            tw = max(10, int(disp.shape[1] * scale))
            th = max(10, int(disp.shape[0] * scale))
            resized = cv2.resize(disp, (tw, th), interpolation=cv2.INTER_LINEAR)
            ok, buf = cv2.imencode(".ppm", resized)
            if ok:
                photo = tk.PhotoImage(data=buf.tobytes())
                photo_ref[0] = photo
                canvas_view.delete("all")
                canvas_view.create_image(cw // 2, ch // 2, image=photo, anchor="center")

        def on_select(_event=None):
            sel = ev_tree.selection()
            if not sel:
                return
            current_iid[0] = sel[0]
            showing_t0_frame[0] = False
            res, _ev = ev_lookup[sel[0]]
            idx = hotpad_results.index(res)
            var_subj.set(subj_names[idx])
            refresh_t0_label()
            render_preview()

        def step_selection(delta):
            if not ordered_iids:
                return
            curr = current_iid[0]
            idx = ordered_iids.index(curr) if curr in ordered_iids else 0
            nxt = ordered_iids[max(0, min(len(ordered_iids) - 1, idx + delta))]
            ev_tree.selection_set(nxt)
            ev_tree.focus(nxt)
            ev_tree.see(nxt)
            on_select()

        def nudge_t0(delta_s):
            res = active_subject_res()
            hpe.recompute_hotpad_timings(res, new_t0_sec=res["t0_sec"] + delta_s)
            rebuild_tree(select_iid=current_iid[0])
            render_preview()

        def toggle_valid(_event=None):
            iid = current_iid[0]
            if not iid or iid not in ev_lookup:
                return "break"
            res, ev = ev_lookup[iid]
            ev["valid"] = not ev.get("valid", True)
            hpe.recompute_hotpad_timings(res)
            rebuild_tree(select_iid=iid)
            render_preview()
            return "break"

        def set_event_type(code):
            iid = current_iid[0]
            if not iid or iid not in ev_lookup:
                return "break"
            res, ev = ev_lookup[iid]
            ev["type_code"] = code
            ev["valid"] = True
            hpe.recompute_hotpad_timings(res)
            rebuild_tree(select_iid=iid)
            render_preview()
            return "break"

        def show_t0_preview():
            showing_t0_frame[0] = True
            render_preview()

        ttk.Button(t0_bar, text="-0.1s", width=6, command=lambda: nudge_t0(-0.1), style="Ghost.TButton").pack(side="left", padx=2)
        ttk.Button(t0_bar, text="+0.1s", width=6, command=lambda: nudge_t0(0.1), style="Ghost.TButton").pack(side="left", padx=2)
        ttk.Button(t0_bar, text=self.tr("hp_btn_t0_view"), command=show_t0_preview, style="Primary.TButton").pack(side="right")

        btn_row = tk.Frame(ctrl_box, bg=P["bg_card"])
        btn_row.pack(fill="x", pady=(4, 0))
        ttk.Button(btn_row, text=self.tr("btn_prev"), command=lambda: step_selection(-1), style="Ghost.TButton").pack(side="left", padx=(0, 4))
        ttk.Button(btn_row, text=self.tr("btn_next"), command=lambda: step_selection(1), style="Ghost.TButton").pack(side="left", padx=(0, 8))
        ttk.Button(btn_row, text=self.tr("btn_toggle_valid"), command=toggle_valid, style="SoftRed.TButton").pack(side="left", padx=(0, 8))
        ttk.Button(btn_row, text=self.tr("hp_btn_rear"), command=lambda: set_event_type(hpe.EVENT_REARING), style="Ghost.TButton").pack(side="left", padx=2)
        ttk.Button(btn_row, text=self.tr("hp_btn_lick"), command=lambda: set_event_type(hpe.EVENT_PAW_LICKING), style="Ghost.TButton").pack(side="left", padx=2)
        ttk.Button(btn_row, text=self.tr("hp_btn_jump"), command=lambda: set_event_type(hpe.EVENT_JUMP_FLINCH), style="Ghost.TButton").pack(side="left", padx=2)

        def confirm_and_close(_event=None):
            try:
                rev_win.grab_release()
            except (tk.TclError, RuntimeError):
                pass
            rev_win.destroy()
            self.finalize_and_export_all()

        ttk.Button(bottom_bar, text=self.tr("btn_confirm_export"), command=confirm_and_close, style="Emerald.TButton").pack(side="right")

        combo_subj.bind("<<ComboboxSelected>>", lambda _e: (refresh_t0_label(), show_t0_preview()))
        ev_tree.bind("<<TreeviewSelect>>", on_select)
        canvas_view.bind("<Configure>", lambda _e: render_preview())
        for k in ("<Up>", "<Left>"):
            rev_win.bind(k, lambda _e: (step_selection(-1), "break")[1])
        for k in ("<Down>", "<Right>"):
            rev_win.bind(k, lambda _e: (step_selection(1), "break")[1])
        rev_win.bind("<a>", lambda _e: step_selection(-1))
        rev_win.bind("<d>", lambda _e: step_selection(1))
        rev_win.bind("<space>", toggle_valid)
        rev_win.bind("1", lambda _e: set_event_type(hpe.EVENT_REARING))
        rev_win.bind("2", lambda _e: set_event_type(hpe.EVENT_PAW_LICKING))
        rev_win.bind("3", lambda _e: set_event_type(hpe.EVENT_JUMP_FLINCH))
        rev_win.bind("<Return>", confirm_and_close)
        rev_win.protocol("WM_DELETE_WINDOW", confirm_and_close)

        rebuild_tree()
        rev_win.after(80, render_preview)


    def reset_ui(self):
        self.is_running = False
        self.btn_start.config(state="normal")
        self.btn_quick_start.config(state="normal")
        self.btn_stop.config(state="disabled")
        self._set_queue_controls_state("normal")
        self._refresh_kpi_cards()


def main():
    import multiprocessing
    multiprocessing.freeze_support()

    engine.configure_native_os_identity()
    engine.SAFE_BASE_DIR = engine.setup_safe_working_directory()
    root = tk.Tk()
    _app = PerVideoIDTrackerGUI(root)

    root.lift()
    root.attributes("-topmost", True)
    root.after(250, lambda: root.attributes("-topmost", False))
    root.focus_force()

    try:
        root.mainloop()
    except KeyboardInterrupt:
        engine.close_opencv_windows()
