import os
import gc
import re
import sys
import csv
import json
import time
import queue
import shutil
import ctypes
import logging
import tempfile
import threading
import unicodedata
import importlib.util
from pathlib import Path
from dataclasses import dataclass, fields as dc_fields
from concurrent.futures import ThreadPoolExecutor
try:  # tkinter belongs to the optional GUI (MouseTrackerGUI.py); the analysis engine works without it
    from tkinter import TclError
except ImportError:  # pragma: no cover - Python builds without Tk
    class TclError(Exception):
        """Stand-in so ``except TclError`` clauses stay valid without tkinter."""
import cv2
import numpy as np

try:
    import moving_camera_engine as mce
except ImportError:
    mce = None

try:
    import hotpad_engine as hpe
except ImportError:
    hpe = None

try:
    import ladder_geometry as lg_mod
except ImportError:
    lg_mod = None

# Pixel thresholds of the ladder detection were set on recordings of about 20 px/cm (a 1440 px wide frame with the gates
# 60 cm apart). They are physical sizes: this factor turns them into the pixels of a video with another scale, so a
# different camera distance or resolution does not change what counts as a mouse, a standstill or the same fault.
REF_PX_PER_CM = 20.0


def px_scale(px_per_cm: float) -> float:
    """Linear factor from the reference scale to this video's (limited to 0.25 ... 4, a safeguard against a bad scale)."""
    try:
        k = float(px_per_cm) / REF_PX_PER_CM
    except (TypeError, ValueError):
        return 1.0
    if not k > 0.0:
        return 1.0
    return max(0.25, min(4.0, k))


REF_GRAY_MEDIAN = 110.0


def exposure_gain(gray_roi, ref=REF_GRAY_MEDIAN):
    """Factor that brings a video's brightness to the reference exposure (1.0 = unchanged).

    The grey-level limits of the quality filter were chosen for an image whose median is about ``ref``;
    a darker or brighter recording scales them (brightness limits by the factor, brightness differences
    by the factor, the Laplacian variance by its square). Within +-15 % nothing changes; the range is 0.6 - 1.7."""
    try:
        if gray_roi is None or getattr(gray_roi, "size", 0) == 0:
            return 1.0
        med = float(np.median(gray_roi))
    except (TypeError, ValueError):
        return 1.0
    if not (med > 1.0):
        return 1.0
    g = float(ref) / med
    if abs(g - 1.0) <= 0.15:
        return 1.0
    return max(0.6, min(1.7, g))


AUTO_STRIDE_TARGET_HZ = 60.0


def auto_stride(fps, target_hz=AUTO_STRIDE_TARGET_HZ):
    """Time-based frame step: about `target_hz` analysed frames per second.

    30 and 60 fps recordings are read frame by frame (step 1), 120 fps with every
    second, 240 fps with every fourth frame, so the time resolution does not depend
    on what the camera happened to record. Bad or missing fps gives 1."""
    try:
        f = float(fps)
    except (TypeError, ValueError):
        return 1
    if not (f > 0) or f != f:
        return 1
    return max(1, int(round(f / float(target_hz))))


def dip_limb_key(ev: dict) -> str:
    """The limb a dip belongs to (FOREPAW / HINDPAW / ...): only dips of one limb are one event."""
    return str(ev.get("dlc_subcode") or ev.get("dlc_code") or "")


# A second dip of the same limb continues the first one only when it follows within this many seconds, i.e. the paw did
# not come up above the rung line in between. The same value is used by moving_camera_engine (tests keep them equal).
SAME_LIMB_MERGE_S = 0.30
# Consecutive dip detections closer than this (reference pixels, about 1.5 cm) are one lowering of one paw, whatever label
# each frame got: the fore/hind label is an anatomical heuristic that can flip within one lowering. Two paws that dip at
# the same time are further apart than this.
SAME_DIP_DX_REF_PX = 30.0


def dip_merges_into_previous(dt_active: float, dt_prev: float, dx_prev: float, in_event: bool,
                             eff_cooldown: float, eff_min_dist: int, merge_s: float = SAME_LIMB_MERGE_S) -> bool:
    """Whether a dip detection continues the previous dip *of the same limb* (the caller picks that previous dip).

    It does when the dip is still going on, or when the paw was away for less than ``merge_s`` (0.3 s, never longer than
    the user's cooldown). A paw that came up and went down again later is a new fault even at the same rung: two real
    faults (slip, put back, slip again) are two events. A fore paw and a hind paw at one rung are always two faults."""
    return bool(in_event or dt_active < min(float(eff_cooldown), float(merge_s)))


limb_of = dip_limb_key  # short name for the event label used in the per-frame loop


def dip_label_vote(votes: dict[str, int], limb: str, first: str) -> str:
    """Adds one vote for ``limb`` and returns the limb label of one continuous lowering: the majority of its frames
    (a tie keeps the label the lowering started with), so a flipping per-frame label does not change the count."""
    votes[limb] = votes.get(limb, 0) + 1
    best = max(votes.values())
    if votes.get(first, 0) == best:
        return first
    return next(k for k, v in votes.items() if v == best)


# Configure standard application logger without clobbering existing test/host handlers
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )
logger = logging.getLogger("MouseTracker")

try:
    from numba import njit, prange
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False
    prange = range

    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

APP_NAME = "MouseAnalyzer PRO"
APP_ID = "io.github.mousekinetics.mouseanalyzer"
APP_VERSION = "3.6"


@dataclass(frozen=True)
class ROIConfig:
    """
    Immutable, self-documenting configuration for ROI geometry and kinematic parameters.
    Supports both named attribute access and legacy 22-element positional tuple unpacking.
    """
    rx: int
    ry: int
    rw: int
    rh: int
    left_gate_x: int
    right_gate_x: int
    dark_t: int
    diff_t: int
    ladder_t: int
    fault_pct: int
    z_active: bool = True
    kin_active: bool = True
    dip_cooldown_sec: float = 0.50
    dip_min_dist_px: int = 30
    gate_dist_cm: float = 60.0
    px_per_cm: float = 10.0
    frame_stride: int = 1
    use_gpu: bool = False
    use_kalman: bool = True
    bidirectional: bool = False
    protocol_runs: str = "3"
    lock_lr: bool = True

    def as_tuple(self):
        return tuple(getattr(self, f.name) for f in dc_fields(self))

    def __iter__(self):
        return iter(self.as_tuple())

    def __len__(self):
        return len(dc_fields(self))

    def __getitem__(self, item):
        return self.as_tuple()[item]

    @property
    def target_runs(self) -> int:
        try:
            return max(1, int(str(self.protocol_runs).split()[0]))
        except (ValueError, IndexError, AttributeError):
            return 3

    @classmethod
    def from_sequence(cls, seq):
        if isinstance(seq, cls):
            return seq
        items = tuple(seq)
        field_names = [f.name for f in dc_fields(cls)]
        kwargs = {field_names[i]: items[i] for i in range(min(len(items), len(field_names)))}
        return cls(**kwargs)


# Single cached torch reference to prevent repeated import probes across hot paths
_TORCH_MODULE = None
_TORCH_CHECKED = False


def ensure_safe_torchvision_nms():
    """
    Guarantees torchvision.ops.nms never crashes training or validation with:
    'RuntimeError: operator torchvision::nms does not exist'
    in frozen PyInstaller executables (.exe/.app/.dmg) or environments where torchvision
    C++ binaries are mismatched, missing, or lack GPU kernels.
    Seamlessly falls back to pure PyTorch vectorized NMS matching torchvision behavior.
    """
    try:
        import torchvision
        import torchvision.ops
    except Exception:
        return

    orig_nms = getattr(torchvision.ops, "nms", None)
    if getattr(orig_nms, "_is_safe_wrapper", False):
        return

    def safe_nms(boxes, scores, iou_threshold: float):
        if orig_nms is not None:
            try:
                return orig_nms(boxes, scores, iou_threshold)
            except Exception as e:
                logger.debug("Native torchvision::nms operator unavailable, falling back to pure PyTorch NMS: %s", e)

        try:
            from ultralytics.utils.nms import TorchNMS
            return TorchNMS.nms(boxes, scores, float(iou_threshold))
        except Exception:
            pass

        # Pure PyTorch vectorized NMS fallback matching torchvision behavior exactly
        if boxes.numel() == 0:
            import torch
            return torch.empty((0,), dtype=torch.int64, device=boxes.device)

        import torch
        x1, y1, x2, y2 = boxes.unbind(1)
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort(0, descending=True)
        keep = torch.zeros(order.numel(), dtype=torch.int64, device=boxes.device)
        keep_idx = 0
        iou_thresh = float(iou_threshold)
        while order.numel() > 0:
            i = order[0]
            keep[keep_idx] = i
            keep_idx += 1
            if order.numel() == 1:
                break
            rest = order[1:]
            xx1 = torch.maximum(x1[i], x1[rest])
            yy1 = torch.maximum(y1[i], y1[rest])
            xx2 = torch.minimum(x2[i], x2[rest])
            yy2 = torch.minimum(y2[i], y2[rest])
            w = (xx2 - xx1).clamp_(min=0)
            h = (yy2 - yy1).clamp_(min=0)
            inter = w * h
            if inter.sum() == 0:
                order = rest
                continue
            iou = inter / (areas[i] + areas[rest] - inter)
            order = rest[iou <= iou_thresh]
        return keep[:keep_idx]

    safe_nms._is_safe_wrapper = True
    try:
        torchvision.ops.nms = safe_nms
        if hasattr(torchvision.ops, "boxes"):
            torchvision.ops.boxes.nms = safe_nms
    except Exception as e:
        logger.debug("Failed to patch torchvision.ops.nms: %s", e)


def _ensure_writable_yolo_config_dir():
    """Ensures YOLO_CONFIG_DIR points to a writable directory to avoid permission errors in sandboxes/macOS."""
    appdata = os.environ.get("APPDATA")
    if appdata:
        u_dir = Path(appdata) / "Ultralytics"
    else:
        base_dir = globals().get("SAFE_BASE_DIR") or tempfile.gettempdir()
        u_dir = Path(base_dir) / "Ultralytics"
    try:
        u_dir.mkdir(parents=True, exist_ok=True)
        if not os.environ.get("YOLO_CONFIG_DIR"):
            os.environ["YOLO_CONFIG_DIR"] = str(u_dir)
    except OSError as e:
        logger.debug("Could not initialize YOLO_CONFIG_DIR at %s: %s", u_dir, e)
    return u_dir


def _allowlist_ultralytics_torch_globals():
    """Allowlists Ultralytics model classes for PyTorch 2.6+ weights_only=True unpickling."""
    try:
        os.environ.setdefault("YOLO_OFFLINE", "true")
        _ensure_writable_yolo_config_dir()
        import torch
        from ultralytics.nn.tasks import PoseModel, DetectionModel
        if hasattr(torch, "serialization") and hasattr(torch.serialization, "add_safe_globals"):
            torch.serialization.add_safe_globals([PoseModel, DetectionModel])
    except Exception as e:
        logger.debug("Ultralytics safe globals allowlist skipped: %s", e)


def _get_torch():
    global _TORCH_MODULE, _TORCH_CHECKED
    if not _TORCH_CHECKED:
        _TORCH_CHECKED = True
        try:
            import torch
            _TORCH_MODULE = torch
            ensure_safe_torchvision_nms()
            _allowlist_ultralytics_torch_globals()
        except (ImportError, AttributeError, OSError) as e:
            logger.debug("PyTorch unavailable on this system: %s", e)
            _TORCH_MODULE = None
    return _TORCH_MODULE


_WINDOWS_SYSTEM_ARIAL_FONT = "C:/Windows/Fonts/arial.ttf"


def ensure_ultralytics_font():
    """Ensures Arial.ttf exists in Ultralytics config dir to prevent HTTP 416 download crashes,
    configures Ultralytics offline mode, and monkeypatches check_font as a fail-safe."""
    try:
        appdata = os.environ.get("APPDATA") or os.path.expanduser("~")
        u_dir = Path(appdata) / "Ultralytics"
        u_dir.mkdir(parents=True, exist_ok=True)
        cfg_dir = _ensure_writable_yolo_config_dir()
        if os.environ.get("APPDATA"):
            os.environ["YOLO_CONFIG_DIR"] = str(u_dir)
        target_dirs = [u_dir]
        if cfg_dir != u_dir:
            target_dirs.append(cfg_dir)

        for t_dir in target_dirs:
            t_dir.mkdir(parents=True, exist_ok=True)
            target_font = t_dir / "Arial.ttf"

            # Purge 0-byte or corrupted partial files (< 10 KB) that trigger HTTP 416
            if target_font.exists() and target_font.stat().st_size < 10000:
                target_font.unlink(missing_ok=True)

            if not target_font.exists():
                # 1. Try native Windows font
                win_font = Path(_WINDOWS_SYSTEM_ARIAL_FONT)
                if win_font.exists():
                    shutil.copy2(win_font, target_font)
                else:
                    # 2. Try bundled assets folder
                    bundled = Path(get_resource_path("Arial.ttf"))
                    if bundled.exists():
                        shutil.copy2(bundled, target_font)
    except Exception as e:
        logger.debug("Font pre-seed exception: %s", e)

    os.environ.setdefault("YOLO_OFFLINE", "true")
    try:
        from ultralytics import settings
        settings.update({"sync": False, "offline": True})
    except Exception as e:
        logger.debug("Ultralytics settings update exception: %s", e)

    try:
        import ultralytics.utils.checks as _u_checks
        orig_check_font = getattr(_u_checks, "check_font", None)
        if orig_check_font is not None and getattr(orig_check_font, "_is_safe_wrapper", None) is not True:
            def _safe_check_font(font="Arial.ttf", *args, **kwargs):
                try:
                    return orig_check_font(font, *args, **kwargs)
                except Exception as exc:
                    logger.warning("Ultralytics check_font failed for '%s', continuing without font download: %s", font, exc)
                    return None

            _safe_check_font._is_safe_wrapper = True
            _u_checks.check_font = _safe_check_font
            for _mod_name in ("ultralytics.data.utils", "ultralytics.utils.plotting"):
                _mod = sys.modules.get(_mod_name)
                if _mod is not None and hasattr(_mod, "check_font"):
                    _mod.check_font = _safe_check_font
    except Exception as e:
        logger.debug("Ultralytics check_font patch exception: %s", e)

# ==============================================================================
# RESOURCE PATH & NATIVE OS BRANDING
# ==============================================================================
def get_resource_path(relative_path):
    """Finds bundled resources (icon.ico, icon.icns, .pt models) in dev, assets/, cwd, and PyInstaller builds."""
    search_dirs = []
    if hasattr(sys, "_MEIPASS"):
        search_dirs.append(sys._MEIPASS)
        search_dirs.append(os.path.join(sys._MEIPASS, "assets"))
    script_dir = os.path.dirname(os.path.abspath(__file__))
    search_dirs.append(script_dir)
    search_dirs.append(os.path.join(script_dir, "assets"))
    search_dirs.append(os.getcwd())
    search_dirs.append(os.path.join(os.getcwd(), "assets"))
    for base_path in search_dirs:
        candidate = os.path.join(base_path, relative_path)
        if os.path.exists(candidate):
            return candidate
    return os.path.join(script_dir, "assets", relative_path)


def configure_native_os_identity():
    """Configures native OS app identity and High-DPI awareness for Windows taskbars and macOS Dock."""
    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
        except (AttributeError, OSError) as e:
            logger.debug("Win32 AppUserModelID configuration failed: %s", e)
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except (AttributeError, OSError) as e:
                logger.debug("Win32 DPI awareness configuration skipped: %s", e)
    elif sys.platform == "darwin":
        try:
            from Foundation import NSBundle
            bundle = NSBundle.mainBundle()
            if bundle:
                info = bundle.localizedInfoDictionary() or bundle.infoDictionary()
                if info is not None:
                    info["CFBundleName"] = APP_NAME
                    info["CFBundleDisplayName"] = APP_NAME
        except (ImportError, AttributeError, KeyError) as e:
            logger.debug("macOS NSBundle branding configuration failed: %s", e)




# ==============================================================================
# SAFE WORKING DIRECTORY SETUP & HARDWARE ACCELERATION
# ==============================================================================
def get_safe_base_dir(folder_name="MouseAnalyzer_Eredmenyek"):
    """
    Returns an absolute, writable directory path for application results and cache.
    Prefers ~/Documents/MouseAnalyzer_Eredmenyek (or OneDrive/Documents on Windows),
    falling back to ~ or tempdir if needed. Does not mutate process working directory.
    """
    home_dir = os.path.expanduser("~")
    docs_dir = os.path.join(home_dir, "Documents")
    if not os.path.exists(docs_dir) or not os.access(docs_dir, os.W_OK):
        onedrive_docs = os.path.join(home_dir, "OneDrive", "Documents")
        if os.path.exists(onedrive_docs) and os.access(onedrive_docs, os.W_OK):
            docs_dir = onedrive_docs
        else:
            docs_dir = home_dir
    safe_dir = os.path.join(docs_dir, folder_name)
    try:
        os.makedirs(safe_dir, exist_ok=True)
    except OSError as e:
        logger.debug("Failed creating safe dir in %s (%s), falling back to tempdir", safe_dir, e)
        safe_dir = os.path.join(tempfile.gettempdir(), folder_name)
        os.makedirs(safe_dir, exist_ok=True)
    return os.path.abspath(safe_dir)


def setup_safe_working_directory(folder_name="MouseAnalyzer_Eredmenyek"):
    safe_dir = get_safe_base_dir(folder_name)
    if hasattr(sys, "_MEIPASS") or not os.access(os.getcwd(), os.W_OK):
        try:
            os.chdir(safe_dir)
        except OSError as e:
            logger.debug("Could not chdir to safe_dir: %s", e)
    return safe_dir


SAFE_BASE_DIR = get_safe_base_dir()

_CACHED_COMPUTE_DEVICE = None

def get_optimal_compute_device():
    """
    Centralized multi-tiered hardware acceleration detection (cached).
    Evaluates NVIDIA CUDA, Apple Silicon MPS (Metal), and OpenCL in prioritized order.
    Returns:
        dict with keys: 'device' ('cuda:0'|'mps'|'cpu'), 'name', 'type', 'has_gpu', 'opencl_available'
    """
    global _CACHED_COMPUTE_DEVICE
    if _CACHED_COMPUTE_DEVICE is not None:
        return _CACHED_COMPUTE_DEVICE.copy()

    info = {
        "device": "cpu",
        "name": "CPU",
        "type": "cpu",
        "has_gpu": False,
        "opencl_available": False,
    }
    try:
        if cv2.ocl.haveOpenCL():
            info["opencl_available"] = True
    except (cv2.error, AttributeError) as e:
        logger.debug("OpenCL query exception: %s", e)

    torch = _get_torch()
    if torch is not None:
        try:
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() and sys.platform == "darwin":
                info["device"] = "mps"
                info["name"] = "Apple Silicon Metal (MPS)"
                info["type"] = "mps"
                info["has_gpu"] = True
                _CACHED_COMPUTE_DEVICE = info
                return info.copy()
            if torch.cuda.is_available():
                dev_name = torch.cuda.get_device_name(0) if torch.cuda.device_count() > 0 else "CUDA Device"
                info["device"] = "cuda:0"
                info["name"] = f"NVIDIA CUDA ({dev_name})"
                info["type"] = "cuda"
                info["has_gpu"] = True
                _CACHED_COMPUTE_DEVICE = info
                return info.copy()
        except (AttributeError, OSError) as e:
            logger.debug("Torch device probe exception: %s", e)

    if info["opencl_available"]:
        try:
            dev = cv2.ocl.Device.getDefault()
            dev_name = dev.name() if dev is not None else "Generic"
            info["name"] = f"OpenCL ({dev_name})"
            info["type"] = "opencl"
            info["has_gpu"] = True
        except (cv2.error, AttributeError) as e:
            logger.debug("OpenCL device query exception: %s", e)

    _CACHED_COMPUTE_DEVICE = info
    return info.copy()

cv2.setUseOptimized(True)
try:
    cv2.ocl.setUseOpenCL(True)
except (cv2.error, AttributeError) as e:
    logger.debug("Failed setting OpenCL active: %s", e)


# ==============================================================================
# BILINGUAL TRANSLATION DICTIONARY (HU / EN)
# ==============================================================================
TRANSLATIONS = {
    "hu": {
        "subtitle": "Klinikai Viselkedés- és Kinematikai Elemző Munkaállomás",
        "out_dir_prefix": "Kimenet:",
        "btn_change_dir": "Kimeneti mappa",
        "btn_open_dir": "Eredmények",
        "btn_settings": "Haladó beállítások",
        "kpi_videos": "FELVÉTELEK A SORBAN",
        "kpi_calib": "KALIBRÁCIÓ / MÓD",
        "kpi_engine": "ELEMZŐ MOTOR",
        "kpi_dlc": "HARDVERES GYORSÍTÁS",
        "kpi_vid_val": "{n} felvétel",
        "kpi_cal_none": "Automatikus (Adaptív)",
        "kpi_cal_active": "Rögzített ({w}×{h} px)",
        "sec1_title": "Vizsgálati Felvételek (Mappa vagy Fájlok)",
        "btn_add_folder": "Mappa betöltése...",
        "tt_add_folder": "Felső szintű mappa kiválasztása: rekurzívan összegyűjti az összes benne és almappáiban lévő videót.",
        "btn_add_vid": "Fájlok...",
        "btn_edit_id": "Egyed ID",
        "btn_remove_vid": "Eltávolítás",
        "btn_clear_vid": "Lista ürítése",
        "col_fname": "Fájlnév",
        "col_id": "Egyed ID",
        "col_status": "Állapot",
        "col_path": "Elérési útvonal",
        "status_waiting": "Várakozik",
        "sec2_title": "Elemzési Mód és Vezérlés",
        "badge_mode": "MÓDVÁLASZTÓ",
        "sub_mode_select": "VIZSGÁLATI PARADIGMA KIVÁLASZTÁSA",
        "mode_fixed_btn": "Rögzített kamerás létra",
        "mode_moving_btn": "Mozgó kamerás létra + Felülnézet",
        "mode_hotpad_btn": "Hotpad (Forrólap / Felülnézet)",
        "mode_fixed_desc": "Aktív: Statikus oldalnézeti létra, görbülő hibavonal és 9-pontos pózelemzés.",
        "mode_moving_desc": "Aktív: Pásztázó kamera (.MTS) panoráma-összeillesztéssel és felülnézeti drift párosítással.",
        "mode_hotpad_desc": "Aktív: Felülnézeti forrólap automatikus t0 kéz-kivétellel, 30s cutoff-fal és eseménykereséssel.",
        "menu_file": "Fájl",
        "menu_settings": "Beállítások",
        "menu_tools": "Eszközök",
        "menu_lang": "Nyelv",
        "menu_add_url": "Teams / Web URL videó...",
        "menu_adv_settings": "Haladó paraméterek és hardver...",
        "menu_exit": "Kilépés",
        "sub_calib": "DETEKTÁLÁSI ÉS ELLENŐRZÉSI MODULOK",
        "sub_params": "KINEMATIKAI ÉS SZŰRÉSI PARAMÉTEREK",
        "sub_profile": "PROFIL KEZELÉS",
        "sub_exec": "VÉGREHAJTÁS",
        "chk_rev": "Interaktív esemény-ellenőrző ablak megnyitása",
        "chk_auto_calib": "Automatikus adaptív létra- és alany-kalibráció",
        "chk_per_video_calib": "Videónkénti egyedi kalibráció kérése (kapuk, ROI, küszöbök)",
        "chk_moving_cam": "Mozgó kamera mód (követő oldalnézet / .MTS)",
        "chk_hotpad_mode": "Hotpad (Forrólap) mód (felülnézet / DLC TopView)",
        "chk_hotpad_dlc": "Hotpad: DeepLabCut SuperAnimal-TopViewMouse pózbecslés",
        "chk_hotpad_audit": "Hotpad: Jelölt audit videó (.mp4) mentése",
        "lbl_hotpad_cutoff": "Hotpad cutoff (mp):",
        "lbl_hotpad_latency": "Hotpad állat ideje:",
        "chk_yolo_fusion": "YOLO + anatómiai 9-pontos csontváz illesztés",
        "chk_lock_lr": "Bal -> Jobb anatómiai tengely rögzítése (100% orr/farok pontosság)",
        "chk_bidirectional": "Kétirányú és teljes mozgáskövetés (100% lefedettség)",
        "chk_zones": "Pálya szektorokra bontása (Start / Közép / Cél)",
        "chk_kin": "Kinematikai számítások (cm/s) és sebesség-hőtérképek",
        "chk_gpu": "Hardveres gyorsítás (GPU dekódolás & UMat)",
        "chk_kalman": "Kálmán-szűrő és elasztikus létragörbület-követés",
        "chk_dlc_sa": "Anatómiai testrész-osztályozás (Láb vs. Orr vs. Farok)",
        "chk_dlc_exp": "Aktív tanítóképek (DLC / YOLO) kigyűjtése",
        "lbl_runs_target": "Futások száma (videó):",
        "lbl_threads": "Feldolgozó szálak:",
        "lbl_stride": "Képkocka-lépésköz:",
        "lbl_cooldown": "Refrakter idő (mp):",
        "lbl_mindist": "Min. távolság (px):",
        "lbl_gatecm": "Kaputávolság (cm):",
        "lbl_dec": "CSV tizedesjel:",
        "btn_load_prof": "Profil betöltése...",
        "btn_save_prof": "Profil mentése...",
        "btn_load_ladder_model": "Létra modell (JSON) betöltése...",
        "btn_clear_ladder_model": "Létra modell alaphelyzetbe (Auto)",
        "lbl_ladder_model": "Létra modell (JSON):",
        "ladder_model_auto": "Automatikus (videó mappa / beépített alapértelmezett)",
        "ladder_model_invalid_title": "Érvénytelen létra modell",
        "ladder_model_invalid_body": "A kiválasztott fájl nem érvényes Ladder Calibrator JSON modell (legalább 4 fok szükséges).",
        "btn_train_ai": "AI Tanítás és Előnézet...",
        "tt_train_ai": "Interaktív előnézeti ablak megnyitása: egérminták ellenőrzése, kizárása és az AI modell betanítása.",
        "train_preview_title": "Rodent AI Tanítás és Adathalmaz Előnézet",
        "train_preview_banner": "Ellenőrizze az egér detektálási kereteket (BBox), anatómiai vázat és zárja ki a hibás mintákat betanítás előtt.",
        "lbl_sample_nav": "Minta navigáció:",
        "btn_prev_sample": "< Előző",
        "btn_next_sample": "Következő >",
        "btn_exclude_sample": "Minta kizárása (Szóköz)",
        "btn_include_sample": "Minta visszavétele",
        "btn_auto_clean": "Gyanúsak kizárása",
        "tt_auto_clean": "Automatikusan kizárja a határértéken lévő, homályos vagy kapuhoz közeli mintákat.",
        "btn_rescan_samples": "Újrakeresés",
        "lbl_ds_telemetry": "Adathalmaz Összegzés",
        "lbl_tot_samples": "Összes kinyert minta:",
        "lbl_act_samples": "Aktív tanító minta:",
        "lbl_excl_samples": "Kizárt minták száma:",
        "lbl_src_videos": "Forrásvideók száma:",
        "lbl_train_params": "Tréning Hiperparaméterek",
        "lbl_epochs": "Korszakok (Epochs):",
        "lbl_device": "Számítási eszköz:",
        "btn_start_training": "AI Betanítás Indítása",
        "btn_test_model": "Modell Tesztelése",
        "lbl_training_prog": "Tréning folyamat:",
        "chk_zoom_rodent": "Egérre zoomolt nézet",
        "chk_show_ai": "AI detektálás mutatása",
        "lbl_annot_tool_title": "Kézi Pontozó:",
        "chk_auto_advance": "Auto-léptetés",
        "btn_clear_pts": "Pontok törlése",
        "tt_clear_pts": "Minden kézi kulcspont törlése erről a mintáról [C / Del]",
        "lbl_annot_hint_default": "[Kattints vagy húzd a pontot a képen! (0-4 eszközök, Z: Zoom, C: Törlés, Jobb-klikk: törlés)]",
        "tool_pan": "Pásztázás (0)",
        "tool_forepaw": "Mellső mancs (1)",
        "tool_hindpaw": "Hátsó mancs (2)",
        "tool_nose": "Orr (3)",
        "tool_tail": "Faroktő (4)",
        "status_harvesting": "Minták gyűjtése a videókból...",
        "status_ready": "Minták betöltve. Ellenőrizze a detektálásokat, majd indítsa a betanítást.",
        "status_training": "YOLOv8 egér detektor betanítása folyamatban...",
        "status_train_success": "Betanítás sikeres! Új modell mentve és aktiválva: rodent_detector.pt",
        "status_train_fail": "A betanítás sikertelen volt. Ellenőrizze a naplót.",
        "btn_start": "Kalibrálás és Elemzés Indítása",
        "btn_quick": "Gyors Indítás (Előnézet nélkül)",
        "btn_stop": "Leállítás",
        "prog_idle": "Rendszerállapot: Kész  |  Feldolgozva: {done} / {total} felvétel",
        "prog_run": "Rendszerállapot: Feldolgozás folyamatban  |  {done} / {total} felvétel ({pct:.0f}%)",
        "sec3_title": "Rendszerállapot és Eseménynapló",
        "msg_no_vid_title": "Hiányzó felvételek",
        "msg_no_vid_body": "Az elemzés indítása előtt adjon hozzá legalább egy videófájlt a listához.",
        "msg_select_row": "Kérjük, előbb jelöljön ki egy sort a táblázatban.",
        "edit_id_title": "Egyed Azonosító (ID) Módosítása",
        "edit_id_prompt": "Új egyed-azonosító megadása:",
        "btn_save_enter": "Alkalmaz (Enter)",
        "settings_title": "Részletes Elemzési és Hardver Beállítások",
        "btn_close_settings": "Alkalmaz és bezárás",
        "tt_add_vid": "Videófájlok (.mp4, .avi, .mov, .mkv) hozzáadása a kötegelt feldolgozási sorhoz.",
        "tt_edit_id": "A kijelölt felvétel Egyed ID-jának módosítása (Enter gomb, dupla kattintás vagy gomb).",
        "tt_remove_vid": "A kijelölt felvétel eltávolítása a munkaterületről.",
        "tt_clear_vid": "A teljes felvétellista ürítése.",
        "tt_auto_calib": "Automatikusan detektálja a létrát, kapukat, létragörbületet és optimális paramétereket.",
        "tt_per_video_calib": "Bekapcsolva minden egyes felvételhez külön megnyitja a vizuális kalibrációs előnézetet (kapupozíciók, ROI, küszöbértékek).",
        "tt_moving_cam": "Kamerakövetéses (pásztázó) oldalnézeti felvételekhez (.MTS/.MOV): optikai folyam alapú kamera-odometria és dinamikus létravonal-követés.",
        "tt_hotpad_mode": "Forrólapos (hotpad) felülnézeti felvételekhez: automatikus t0 (kéz kivétele, 4 láb lent), 30s cutoff, ágaskodás, lábnyalogatás és ugrás detektálása.",
        "tt_yolo": "YOLO objektumdetekció és 9-pontos anatómiai csontváz illesztés.",
        "tt_rev": "Az elemzés végén nagyítható ellenőrző ablakot nyit meg az események áttekintéséhez.",
        "tt_gatecm": "A Start és Cél kapu közötti fizikai távolság centiméterben a valós sebességszámításhoz.",
        "tt_settings": "Hardveres szálak, képkocka-lépésköz, GPU gyorsítás és CSV formátum beállítása.",
        "tt_start": "Interaktív vizuális előnézetben ellenőrizheti a kapukat és a létrát, majd elindítja a mérést.",
        "tt_quick": "Előnézeti ablak nélkül, azonnal elindítja az elemzést adaptív paraméterekkel.",
        "tt_stop": "Azonnal megszakítja az aktív elemző szálakat.",
        "tt_change_dir": "A kimeneti CSV fájlok és hőtérképek célkönyvtárának módosítása.",
        "tt_open_dir": "Az eredmények mappájának megnyitása a fájlkezelőben.",
        "review_title": "Kinematikai Esemény-Ellenőrző Munkaállomás",
        "review_banner_help": "Navigáció: [↑]/[↓] vagy [A]/[D] | Érvényesség: [Szóköz] | Gyors Testrész: [1]=Mellső, [2]=Hátsó, [3]=Orr, [4]=Farok | Shift+Kattintás: Pont áthelyezése | Zoom: [Z]/[R] | Kész: [Enter]",
        "events_table_title": "Detektált Események Listája",
        "inspector_canvas_title": "Létra és Alany Részletes Előnézet",
        "btn_prev": "◀ Előző (A)",
        "btn_next": "Következő (D) ▶",
        "btn_toggle_valid": "Érvényesség váltása [Szóköz]",
        "btn_cycle_part": "Testrész váltása [T]",
        "btn_toggle_crop": "Képkivágás mentése [S]",
        "btn_confirm_export": "✔ Jóváhagyás & Exportálás (Enter)",
        "col_rev_id": "Alany ID",
        "col_rev_run": "Futás",
        "col_rev_sec": "Időpont",
        "col_rev_part": "Testrész [T]",
        "col_rev_valid": "Állapot",
        "col_rev_save": "Kép [S]",
        "val_valid": "ÉRVÉNYES",
        "val_ignored": "KIZÁRVA",
        "val_yes": "Igen",
        "val_no": "Nem",
        "btn_close": "Bezárás",
        "btn_cancel": "Mégse (Esc)",
        "app_window_title": "{app_name} v{version} — Tudományos Kinematikai és Viselkedéselemző Munkaállomás",
        "preview_inspector_title": "Adathalmaz és Detektálási Előnézet",
        "preview_trainer_title": "AI Modell Betanító Központ",
        "badge_queue": "FELVÉTELEK",
        "badge_controls": "VEZÉRLÉS",
        "badge_log": "ÁLLAPOT & NAPLÓ",
        "badge_inspector": "ELŐNÉZET",
        "badge_trainer": "TRÉNING",
        "badge_events": "ESEMÉNYEK",
        "lbl_sample_counter": "Minta: {cur} / {tot}",
        "status_waiting_samples": "Várakozás mintákra...",
        "lbl_img_size": "Képméret / BBox:",
        "lbl_model_type": "Modell típus:",
        "val_model_type": "9-pontos Pose AI (Mancs fókusz)",
        "sample_status_excluded": "❌ KIZÁRVA (A modell nem használja)",
        "sample_status_valid": "✔ ÉRVÉNYES TANÍTÓ MINTA",
        "tt_lang": "Nyelv váltása (Magyar / English)",
        "tt_lock_lr": "Rögzíti a szigorú balról jobbra haladási irányt (kiküszöböli az orr és farok felcserélését).",
        "tt_bidirectional": "Engedélyezi a kétirányú mozgáskövetést a teljes pályán.",
        "tt_cooldown": "Két lábhiba közötti minimális időablak (másodperc).",
        "tt_mindist": "Két különálló lábhiba közötti minimális távolság (pixel).",
        "tt_threads": "Párhuzamos feldolgozó processzorszálak száma.",
        "tt_load_prof": "Mentett kalibrációs profil (.json) betöltése a lemezről.",
        "tt_save_prof": "Jelenlegi beállítások mentése JSON profilként.",
        "tt_rescan_samples": "Videók újbóli átvizsgálása és minták kigyűjtése a beállítások alapján.",
        "calib_win_title": "Kalibracios Elonezet (Gorgo=Zoom, Jobb gomb=Mozgatas, Bal gomb=Kapu, ENTER=Inditas)",
        "calib_tb_frame": "Kepkocka",
        "calib_tb_dark": "Fenyero Kuszob",
        "calib_tb_diff": "Mozgas Kuszob",
        "calib_tb_ladder": "Letra Maszk",
        "calib_tb_fault": "Hibavonal %",
        "calib_overlay_hint": "ZOLD=Start | PIROS KAPU=Cel | FEHER PONTOK=Gorbe huzas | C=Auto-gorbe | 0=Egyenes | ENTER=Inditas",
        "calib_overlay_hint_multi": "ZOLD/PIROS=Kapuk | FEHER PONTOK=Gorbe | SHIFT+Bal=ROI | C=Auto | ENTER=Kov ({idx}/{total}) | A=Mindhez",
        "calib_video_banner": "VIDEO [{idx}/{total}]: {name} (ID: #{id})",
        "tt_rev_prev": "Ugrás az előző detektált lábhibára / eseményre [A]",
        "tt_rev_next": "Ugrás a következő detektált lábhibára / eseményre [D]",
        "tt_rev_valid": "Esemény érvényességének váltása: ÉRVÉNYES / KIZÁRVA [Szóköz]",
        "tt_rev_part": "Detektált testrész átminősítése (Mellső láb, Hátsó láb, Orr, Farok) [T]",
        "tt_rev_crop": "Képkivágás pillanatkép mentése a megerősített eseményről [S]",
        "tt_rev_export": "Összes eredmény véglegesítése, kinematikai táblázatok és hőtérképek exportálása [Enter]",
        "tt_rev_zoom": "Nagyítás a hiba helyére (2.5×) [Z]",
        "tt_rev_reset": "Nagyítás és pozíció visszaállítása alaphelyzetbe (1.0×) [R]",
        "url_dlg_title": "Teams / SharePoint / Web Videó Hozzáadása",
        "url_dlg_prompt": "Videó URL (Direct MP4 / OneDrive / SharePoint / Google Drive):",
        "url_dlg_local_btn": "Helyi Teams / OneDrive mappa",
        "url_dlg_add_btn": "URL Hozzáadása (Enter)",
        "url_dlg_file_title": "Válassz videót a szinkronizált Teams / OneDrive mappából",
        "rev_quick_part_lbl": "Testrész javítás [1-kattintás]:",
        "rev_fore_btn": "Mellső (1/M)",
        "rev_hind_btn": "Hátsó (2/H)",
        "rev_nose_btn": "Orr (3/O)",
        "rev_tail_btn": "Farok (4/F)",
        "tt_rev_fore": "Kijelölt esemény besorolása mellső lábhibának [1 / M]",
        "tt_rev_hind": "Kijelölt esemény besorolása hátsó lábhibának [2 / H]",
        "tt_rev_nose": "Kijelölt esemény besorolása orr-lenézésnek (exploráció) [3 / O]",
        "tt_rev_tail": "Kijelölt esemény besorolása farok-billenésnek [4 / F]",
        "rev_shift_hint": "Tipp: Shift+Kattintás a képen = Pont áthelyezése a mancsra",
        "rev_save_train_btn": "Mentés Tanítóadatbázisba",
        "rev_save_train_tt": "A felülvizsgált, pontosított hibaképek exportálása a tanítóadatbázisba (Active Learning)",
        "msg_rev_exported": "{n} képkocka sikeresen exportálva ide:\n{path}",
        "train_searching_canvas": "Minták keresése a videókból folyamatban...",
        "train_searching_status": "Minták keresése és kinyerése...",
        "train_samples_ready_status": "{n} minta kész a betanításra!",
        "train_no_samples_warn": "Nem található érvényes egérminta a videókban.",
        "train_insufficient_samples": "Nincs elegendő minta a tréninghez.",
        "train_min_samples_msg": "Legalább 6 aktív tanítóminta szükséges a betanításhoz!\n(Jelenleg: {act} aktív, {excl} kizárva)",
        "train_preparing_status": "AI modell előkészítése és tréning...",
        "train_no_model_msg": "Még nincs betanított AI modell. Indítsa el a tréninget!",
        "train_testing_log": "Modell tesztelése: {name}...\n",
        "train_test_done_log": "Sikeresen detektálva {det} / {act} aktív mintán! ({omitted} kizárt minta mellőzve)\n",
        "train_test_err_log": "Hiba a tesztelés során: {err}\n",
        "train_auto_clean_log": "{n} db alacsony minőségű/határeset minta automatikusan kizárva!\n",
        "hp_review_title": "Hotpad Esemény-Ellenőrző Munkaállomás",
        "hp_review_banner": "Navigáció: [↑]/[↓] vagy [A]/[D] | Érvényes: [Szóköz] | Típus: [1]=Ágaskodás, [2]=Lábnyalogatás, [3]=Ugrás/Rángás | t0 finomítás | Kész: [Enter]",
        "hp_col_id": "Alany ID",
        "hp_col_type": "Esemény típus",
        "hp_col_start": "Kezdet (rel)",
        "hp_col_end": "Vég (rel)",
        "hp_col_dur": "Hossz",
        "hp_col_valid": "Állapot",
        "hp_t0_label": "Kezdőpont (t0):",
        "hp_btn_rear": "Ágaskodás [1]",
        "hp_btn_lick": "Lábnyalogatás [2]",
        "hp_btn_jump": "Ugrás/Rángás [3]",
        "hp_btn_t0_view": "t0 Képkocka",
        "hp_no_events": "Nem történt anomália (Cutoff elérve / t0 ellenőrzése)",
    },
    "en": {
        "subtitle": "Clinical Rodent Kinematic & Behavioral Analysis Workstation",
        "out_dir_prefix": "Output:",
        "btn_change_dir": "Output Folder",
        "btn_open_dir": "Results",
        "btn_settings": "Advanced Settings",
        "kpi_videos": "QUEUED RECORDINGS",
        "kpi_calib": "CALIBRATION / MODE",
        "kpi_engine": "DETECTION ENGINE",
        "kpi_dlc": "HARDWARE ACCELERATION",
        "kpi_vid_val": "{n} recordings",
        "kpi_cal_none": "Automatic (Adaptive)",
        "kpi_cal_active": "Locked ({w}×{h} px)",
        "sec1_title": "Study Recordings (Folder or Files)",
        "btn_add_folder": "Add Folder...",
        "tt_add_folder": "Select a parent folder to recursively extract all video files inside it and its subfolders.",
        "btn_add_vid": "Files...",
        "btn_edit_id": "Edit ID",
        "btn_remove_vid": "Remove",
        "btn_clear_vid": "Clear List",
        "col_fname": "Filename",
        "col_id": "Subject ID",
        "col_status": "Status",
        "col_path": "File Path",
        "status_waiting": "Queued",
        "sec2_title": "Analysis Mode & Control",
        "badge_mode": "MODE SELECT",
        "sub_mode_select": "SELECT EXPERIMENTAL PARADIGM",
        "mode_fixed_btn": "Fixed Camera Ladder",
        "mode_moving_btn": "Moving Camera Ladder + Overhead",
        "mode_hotpad_btn": "Hotpad (Hotplate / Top-View)",
        "mode_fixed_desc": "Active: Static side-view ladder tracking with curved fault line & 9-keypoint pose.",
        "mode_moving_desc": "Active: Panning camera (.MTS) cylindrical panorama stitching & overhead drift pairing.",
        "mode_hotpad_desc": "Active: Top-view hotplate with auto t0 hand-exit, 30s cutoff & event classification.",
        "menu_file": "File",
        "menu_settings": "Settings",
        "menu_tools": "Tools",
        "menu_lang": "Language",
        "menu_add_url": "Add Teams / Web URL Video...",
        "menu_adv_settings": "Advanced Parameters & Hardware...",
        "menu_exit": "Exit",
        "sub_calib": "DETECTION & VALIDATION MODULES",
        "sub_params": "KINEMATIC & FILTERING PARAMETERS",
        "sub_profile": "PROFILE MANAGEMENT",
        "sub_exec": "EXECUTION CONTROL",
        "chk_rev": "Open interactive event verification window",
        "chk_auto_calib": "Automatic adaptive ladder & subject calibration",
        "chk_per_video_calib": "Ask for per-video calibration settings (gates, ROI, thresholds)",
        "chk_moving_cam": "Moving camera mode (panning side-view / .MTS)",
        "chk_hotpad_mode": "Hotpad (Hotplate) mode (top-view / DLC TopView)",
        "chk_hotpad_dlc": "Hotpad: DeepLabCut SuperAnimal-TopViewMouse pose",
        "chk_hotpad_audit": "Hotpad: Save annotated audit video (.mp4)",
        "lbl_hotpad_cutoff": "Hotpad cutoff (s):",
        "lbl_hotpad_latency": "Hotpad animal time:",
        "chk_yolo_fusion": "YOLO + anatomical 9-point skeleton fitting",
        "chk_lock_lr": "Lock Left -> Right anatomical heading (prevents nose/tail flip)",
        "chk_bidirectional": "Bidirectional & continuous tracking (100% movement capture)",
        "chk_zones": "Partition track into sectors (Start / Mid / Goal)",
        "chk_kin": "Compute kinematics (cm/s) & velocity heatmaps",
        "chk_gpu": "Hardware acceleration (GPU decoding & UMat)",
        "chk_kalman": "Kalman filter & elastic ladder track compensation",
        "chk_dlc_sa": "Anatomical classification (Fore/Hind limb vs. Snout vs. Tail)",
        "chk_dlc_exp": "Export active-learning training crops (DLC / YOLO)",
        "lbl_runs_target": "Protocol Runs / Video:",
        "lbl_threads": "Worker threads:",
        "lbl_stride": "Frame stride:",
        "lbl_cooldown": "Refractory (s):",
        "lbl_mindist": "Min. distance (px):",
        "lbl_gatecm": "Gate span (cm):",
        "lbl_dec": "CSV decimal:",
        "btn_load_prof": "Load Profile...",
        "btn_save_prof": "Save Profile...",
        "btn_load_ladder_model": "Load Ladder Model (JSON)...",
        "btn_clear_ladder_model": "Reset Ladder Model (Auto)",
        "lbl_ladder_model": "Ladder Model (JSON):",
        "ladder_model_auto": "Auto (video folder / bundled default)",
        "ladder_model_invalid_title": "Invalid Ladder Model",
        "ladder_model_invalid_body": "The selected file is not a valid Ladder Calibrator JSON model (at least 4 rungs required).",
        "btn_train_ai": "AI Training & Preview...",
        "tt_train_ai": "Open interactive preview window: inspect harvested rodent frames, exclude bad samples, and train AI model.",
        "train_preview_title": "Rodent AI Training & Dataset Preview",
        "train_preview_banner": "Inspect rodent bounding boxes (BBox), skeleton keypoints, and exclude invalid frames before fine-tuning the model.",
        "lbl_sample_nav": "Sample Navigation:",
        "btn_prev_sample": "< Prev",
        "btn_next_sample": "Next >",
        "btn_exclude_sample": "Exclude Sample (Space)",
        "btn_include_sample": "Include Sample",
        "btn_auto_clean": "Exclude Suspicious",
        "tt_auto_clean": "Automatically exclude borderline, blurred, or gate-adjacent samples.",
        "btn_rescan_samples": "Rescan",
        "lbl_ds_telemetry": "Dataset Telemetry",
        "lbl_tot_samples": "Total frames collected:",
        "lbl_act_samples": "Active training samples:",
        "lbl_excl_samples": "Excluded samples:",
        "lbl_src_videos": "Source videos:",
        "lbl_train_params": "Training Hyperparameters",
        "lbl_epochs": "Epochs:",
        "lbl_device": "Compute device:",
        "btn_start_training": "Start AI Training",
        "btn_test_model": "Test Trained Model",
        "lbl_training_prog": "Training Progress:",
        "chk_zoom_rodent": "Focus on Rodent",
        "chk_show_ai": "Show AI Detection",
        "lbl_annot_tool_title": "Manual Keypoint Tool:",
        "chk_auto_advance": "Auto-advance",
        "btn_clear_pts": "Clear Points",
        "tt_clear_pts": "Clear all manual keypoints on this sample [C / Del]",
        "lbl_annot_hint_default": "[Click or drag keypoint on image! (0-4: tools, Z: Zoom, C: Clear, Right-click: delete)]",
        "tool_pan": "Pan View (0)",
        "tool_forepaw": "Forepaw (1)",
        "tool_hindpaw": "Hindpaw (2)",
        "tool_nose": "Snout (3)",
        "tool_tail": "Tail Base (4)",
        "status_harvesting": "Harvesting frames from videos...",
        "status_ready": "Samples loaded! Inspect detections and click Start AI Training.",
        "status_training": "Fine-tuning YOLOv8 rodent detector...",
        "status_train_success": "Training successful! New model saved & activated: rodent_detector.pt",
        "status_train_fail": "Training failed. Check application logs!",
        "btn_start": "Start Calibration & Analysis",
        "btn_quick": "Quick Start (Skip Preview)",
        "btn_stop": "Stop",
        "prog_idle": "System Status: Ready  |  Processed: {done} / {total} recordings",
        "prog_run": "System Status: Processing  |  {done} / {total} recordings ({pct:.0f}%)",
        "sec3_title": "System Status & Event Log",
        "msg_no_vid_title": "No Recordings Queued",
        "msg_no_vid_body": "Please add at least one video file before starting analysis.",
        "msg_select_row": "Please select a recording row in the table first.",
        "edit_id_title": "Modify Subject Identifier (ID)",
        "edit_id_prompt": "Enter new Subject ID:",
        "btn_save_enter": "Apply (Enter)",
        "settings_title": "Advanced Analysis & Hardware Configuration",
        "btn_close_settings": "Apply & Close",
        "tt_add_vid": "Add video files (.mp4, .avi, .mov, .mkv) to batch queue.",
        "tt_edit_id": "Modify Subject ID for selected row (press Enter, double-click, or edit button).",
        "tt_remove_vid": "Remove selected recording from queue.",
        "tt_clear_vid": "Clear all recordings from queue.",
        "tt_auto_calib": "Automatically detects ladder ROI, gates, sag, and optimal thresholds.",
        "tt_per_video_calib": "When enabled, prompts you on each video in the queue to configure gate positions, ROI, and thresholds individually.",
        "tt_moving_cam": "For panning/tracking side-view recordings (.MTS/.MOV): uses optical-flow camera odometry and per-frame dynamic ladder line tracking.",
        "tt_hotpad_mode": "For top-view hotplate/hotpad recordings: auto t0 (hand exit, 4 paws down), 30s cutoff, rearing, paw licking, and jump/flinch timestamps.",
        "tt_yolo": "Combines YOLO detection with 9-point articulated rodent skeleton fitting.",
        "tt_rev": "Opens zoomable inspector window to review and validate detected slips.",
        "tt_gatecm": "Physical distance between Start and Goal gates in cm for velocity scaling.",
        "tt_settings": "Configure worker threads, frame stride, GPU acceleration, and CSV formats.",
        "tt_start": "Opens interactive visual preview to inspect gates and ladder before running.",
        "tt_quick": "Starts batch analysis immediately using adaptive parameters without preview.",
        "tt_stop": "Immediately terminates all active analysis worker threads.",
        "tt_change_dir": "Select output directory for CSV tables and heatmaps.",
        "tt_open_dir": "Open active results directory in file manager.",
        "review_title": "Kinematic Event Inspector & Verification Workstation",
        "review_banner_help": "Navigation: [↑]/[↓] or [A]/[D] | Toggle Valid: [Space] | Quick Body Part: [1]=Forepaw, [2]=Hindpaw, [3]=Nose, [4]=Tail | Shift+Click: Relocate point | Zoom: [Z]/[R] | Done: [Enter]",
        "events_table_title": "Detected Events List",
        "inspector_canvas_title": "Detailed Ladder & Rodent Inspector",
        "btn_prev": "◀ Prev (A)",
        "btn_next": "Next (D) ▶",
        "btn_toggle_valid": "Toggle Valid [Space]",
        "btn_cycle_part": "Cycle Body Part [T]",
        "btn_toggle_crop": "Save Snapshot [S]",
        "btn_confirm_export": "✔ Confirm & Export Metrics (Enter)",
        "col_rev_id": "Subject ID",
        "col_rev_run": "Run",
        "col_rev_sec": "Time",
        "col_rev_part": "Body Part [T]",
        "col_rev_valid": "Status",
        "col_rev_save": "Snap [S]",
        "val_valid": "VALID",
        "val_ignored": "IGNORED",
        "val_yes": "Yes",
        "val_no": "No",
        "btn_close": "Close",
        "btn_cancel": "Cancel (Esc)",
        "app_window_title": "{app_name} v{version} — Scientific Kinematic & Behavioral Workstation",
        "preview_inspector_title": "Dataset & Detection Inspector",
        "preview_trainer_title": "AI Model Training Center",
        "badge_queue": "DATA QUEUE",
        "badge_controls": "CONTROLS",
        "badge_log": "STATUS & LOG",
        "badge_inspector": "INSPECTOR",
        "badge_trainer": "TRAINER",
        "badge_events": "EVENTS",
        "lbl_sample_counter": "Sample: {cur} / {tot}",
        "status_waiting_samples": "Waiting for samples...",
        "lbl_img_size": "Image Size / BBox:",
        "lbl_model_type": "Model Type:",
        "val_model_type": "9-Keypoint Pose AI (Paw-Focused)",
        "sample_status_excluded": "❌ EXCLUDED (Omitted from AI training)",
        "sample_status_valid": "✔ VALID TRAINING SAMPLE",
        "tt_lang": "Switch language (Hungarian / English)",
        "tt_lock_lr": "Locks strict left-to-right heading per experimental protocol (prevents nose/tail inversions).",
        "tt_bidirectional": "Enables bidirectional tracking across entire track.",
        "tt_cooldown": "Minimum refractory time between consecutive foot slips (seconds).",
        "tt_mindist": "Minimum spatial distance between distinct foot slips (pixels).",
        "tt_threads": "Number of parallel worker CPU threads.",
        "tt_load_prof": "Load saved calibration profile (.json) from disk.",
        "tt_save_prof": "Save active calibration parameters to JSON profile.",
        "tt_rescan_samples": "Rescan queued recordings and harvest fresh rodent samples.",
        "calib_win_title": "Calibration Preview (Wheel=Zoom, RightDrag=Pan, LeftClick=Move Gate, ENTER=Start)",
        "calib_tb_frame": "Frame",
        "calib_tb_dark": "Brightness",
        "calib_tb_diff": "Motion Diff",
        "calib_tb_ladder": "Rung Mask",
        "calib_tb_fault": "Fault Line %",
        "calib_overlay_hint": "GREEN/RED=Gates | WHITE CIRCLES=Bend Curve | C=Auto-curve | 0=Flat | ENTER=Start",
        "calib_overlay_hint_multi": "GREEN/RED=Gates | CIRCLES=Curve | SHIFT+Drag=ROI | C=Auto | ENTER=Next ({idx}/{total}) | A=All",
        "calib_video_banner": "VIDEO [{idx}/{total}]: {name} (ID: #{id})",
        "tt_rev_prev": "Jump to previous detected foot fault or event [A]",
        "tt_rev_next": "Jump to next detected foot fault or event [D]",
        "tt_rev_valid": "Toggle event validity: VALID / IGNORED [Space]",
        "tt_rev_part": "Cycle classified body part (Forepaw, Hindpaw, Snout, Tail) [T]",
        "tt_rev_crop": "Save cropped image snapshot of this event [S]",
        "tt_rev_export": "Confirm all events and export kinematic tables & heatmaps [Enter]",
        "tt_rev_zoom": "Zoom into slip location (2.5×) [Z]",
        "tt_rev_reset": "Reset zoom and position to fit overview (1.0×) [R]",
        "url_dlg_title": "Add Teams / SharePoint / Web Video",
        "url_dlg_prompt": "Video URL (Direct MP4 / OneDrive / SharePoint / Google Drive):",
        "url_dlg_local_btn": "Local Teams / OneDrive Folder",
        "url_dlg_add_btn": "Add URL (Enter)",
        "url_dlg_file_title": "Select video from synced Teams / OneDrive folder",
        "rev_quick_part_lbl": "Quick Body Part [1-click]:",
        "rev_fore_btn": "Forepaw (1/M)",
        "rev_hind_btn": "Hindpaw (2/H)",
        "rev_nose_btn": "Snout (3/O)",
        "rev_tail_btn": "Tail (4/F)",
        "tt_rev_fore": "Classify selected event as Forepaw fault [1 / M]",
        "tt_rev_hind": "Classify selected event as Hindpaw fault [2 / H]",
        "tt_rev_nose": "Classify selected event as Snout exploration [3 / O]",
        "tt_rev_tail": "Classify selected event as Tail dip [4 / F]",
        "rev_shift_hint": "Tip: Shift+Click on image = Relocate point to paw",
        "rev_save_train_btn": "Save to Training DB",
        "rev_save_train_tt": "Export verified and corrected slip frames to training dataset (Active Learning)",
        "msg_rev_exported": "{n} frames exported to:\n{path}",
        "train_searching_canvas": "Scanning videos for rodent samples...",
        "train_searching_status": "Searching and harvesting samples...",
        "train_samples_ready_status": "{n} samples ready for training!",
        "train_no_samples_warn": "No valid rodent samples found in queued videos.",
        "train_insufficient_samples": "Insufficient samples for training.",
        "train_min_samples_msg": "At least 6 active training samples are required!\n(Currently: {act} active, {excl} excluded)",
        "train_preparing_status": "Preparing AI model and starting training...",
        "train_no_model_msg": "No trained AI model found yet. Please run training first!",
        "train_testing_log": "Testing model: {name}...\n",
        "train_test_done_log": "Detected on {det} / {act} active samples! ({omitted} excluded samples skipped)\n",
        "train_test_err_log": "Error during model testing: {err}\n",
        "train_auto_clean_log": "{n} low-quality/borderline samples automatically excluded!\n",
        "hp_review_title": "Hotpad Behavioral Event Review Workstation",
        "hp_review_banner": "Nav: [↑]/[↓] or [A]/[D] | Valid: [Space] | Type: [1]=Rearing, [2]=Paw Licking, [3]=Jump/Flinch | t0 nudge | Done: [Enter]",
        "hp_col_id": "Subject ID",
        "hp_col_type": "Event Type",
        "hp_col_start": "Start (rel)",
        "hp_col_end": "End (rel)",
        "hp_col_dur": "Duration",
        "hp_col_valid": "Status",
        "hp_t0_label": "Start (t0):",
        "hp_btn_rear": "Rearing [1]",
        "hp_btn_lick": "Paw Licking [2]",
        "hp_btn_jump": "Jump/Flinch [3]",
        "hp_btn_t0_view": "t0 Frame",
        "hp_no_events": "No anomalies detected (Cutoff / Check t0)",
    }
}


class HeadlessVar:
    """Stand-in for a tkinter ``Variable`` so the engine (and the batch scripts) need no Tk window.

    Same ``get`` / ``set`` / ``trace_add("write", cb)`` behaviour as the part of tkinter the engine uses.
    """

    def __init__(self, value=None):
        self._value = self._coerce(value)
        self._write_callbacks = []

    @staticmethod
    def _coerce(value):
        return value

    def get(self):
        return self._value

    def set(self, value):
        self._value = self._coerce(value)
        for callback in list(self._write_callbacks):
            callback("", "", "write")

    def trace_add(self, mode, callback):
        if mode in ("write", "w") or "write" in (mode if isinstance(mode, (list, tuple)) else ()):
            self._write_callbacks.append(callback)
        return f"headless_trace_{len(self._write_callbacks)}"


class HeadlessBoolVar(HeadlessVar):
    @staticmethod
    def _coerce(value):
        return bool(value)


class HeadlessStringVar(HeadlessVar):
    @staticmethod
    def _coerce(value):
        return "" if value is None else str(value)




# ==============================================================================
# HELPER UTILITIES & KALMAN FILTER TRACKER
# ==============================================================================
def save_image_unicode(path, img):
    try:
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        ext = os.path.splitext(path)[1] or ".jpg"
        is_success, im_buf_arr = cv2.imencode(ext, img)
        if is_success:
            im_buf_arr.tofile(path)
            return True
    except (OSError, cv2.error) as e:
        logger.debug("imwrite_unicode exception on %s: %s", path, e)
    return False


def read_image_unicode(path, flags=cv2.IMREAD_COLOR):
    try:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size > 0:
            return cv2.imdecode(data, flags)
    except (OSError, cv2.error) as e:
        logger.debug("imread_unicode exception on %s: %s", path, e)
    return None


def encode_frame_compressed(img, quality=94):
    if img is None:
        return None
    if isinstance(img, np.ndarray) and img.ndim == 1:
        return img
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return buf if ok else None


@njit(fastmath=True, nogil=True)
def _skin_chromaticity_numba_core(crop_bgr, lab, amb_rg, amb_rb, amb_a, out):
    h, w = crop_bgr.shape[0], crop_bgr.shape[1]
    for y in range(h):
        for x in range(w):
            b = float(crop_bgr[y, x, 0])
            g = float(crop_bgr[y, x, 1])
            r = float(crop_bgr[y, x, 2])

            raw_rg = r - g
            raw_rb = r - b

            ex_rg = raw_rg - amb_rg
            if ex_rg < 0.0:
                ex_rg = 0.0

            ex_rb = raw_rb - amb_rb
            if ex_rb < 0.0:
                ex_rb = 0.0

            a_star = float(lab[y, x, 1]) - 128.0
            b_star = float(lab[y, x, 2]) - 128.0

            b_excess = b_star - 10.0
            if b_excess < 0.0:
                b_excess = 0.0

            bio_a = (a_star - amb_a) - 0.25 * b_excess
            if bio_a < 0.0:
                bio_a = 0.0

            out[y, x] = 0.65 * ex_rg + 0.40 * ex_rb + 0.85 * bio_a


def decode_frame_compressed(buf):
    if buf is None:
        return None
    if isinstance(buf, np.ndarray) and buf.ndim == 3:
        return buf
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)

def encode_mask_compressed(mask):
    if mask is None:
        return None
    ok, buf = cv2.imencode(".png", mask)
    return buf if ok else None


def decode_mask_compressed(buf):
    if buf is None:
        return None
    if isinstance(buf, np.ndarray) and buf.ndim == 2:
        return buf
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


def unpack_sample_images(sample):
    """On-demand lazy decoder for training preview samples (saves ~90% RAM)."""
    crop = sample.get("crop")
    if crop is None and sample.get("crop_buf") is not None:
        crop = decode_frame_compressed(sample["crop_buf"])
    mask = sample.get("mask")
    if mask is None and sample.get("mask_buf") is not None:
        mask = decode_mask_compressed(sample["mask_buf"])
    return crop, mask

def close_opencv_windows():
    cv2.destroyAllWindows()
    for _ in range(10):
        cv2.waitKey(1)


def is_window_open(win_name):
    try:
        return cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False


VIDEO_EXTENSIONS = (".mp4", ".mov", ".avi", ".mkv", ".m4v", ".mts", ".m2ts")


def _is_overhead_video_name(name):
    norm = unicodedata.normalize("NFKD", str(name or "")).encode("ascii", "ignore").decode("ascii").lower()
    return any(tok in norm for tok in ("felulrol", "overhead", "topview", "top_view"))


def discover_videos_in_folder(folder_path):
    """Recursively collects all valid video files inside `folder_path`, skipping hidden/result folders."""
    root_abs = os.path.abspath(os.path.expanduser(folder_path))
    if not os.path.isdir(root_abs):
        return []
    skip_dirs = {"__macosx", "dlc_tanitokepek_export", "yolo_pose_dataset", "_audit", "proxy"}
    found = []
    for cur_root, dirs, files in os.walk(root_abs):
        dirs[:] = sorted(
            d for d in dirs
            if not d.startswith(".")
            and d.lower() not in skip_dirs
            and not (d.startswith("Egyed_") and (d.endswith("_eredmenyek") or d.endswith("_hotpad")))
        )
        for fn in sorted(files):
            if fn.startswith(".") or fn.startswith("._"):
                continue
            low = fn.lower()
            if os.path.splitext(low)[1] in VIDEO_EXTENSIONS:
                found.append(os.path.join(cur_root, fn))
    return found


def eval_fault_curve_poly_local(poly, width, frame_h=1080):
    """Evaluates serialized [c2, c1, c0, local_dy, fault_offset_px, orig_fw] across x=0..width-1."""
    c2, c1, c0, local_dy, fault_off, orig_fw = [float(v) for v in poly[:6]]
    half_w = max(1.0, 0.5 * orig_fw)
    xs = np.arange(width, dtype=np.float64)
    xn = (xs - half_w) / half_w
    vals = c2 * (xn * xn) + c1 * xn + c0 + local_dy + fault_off
    return np.clip(np.round(vals), 4, frame_h - 4).astype(np.int32)


def build_curved_fault_from_3pt(rw, rh, base_fault_y_local, offsets_3pt=(0.0, 0.0, 0.0)):
    """Builds a 1D quadratic fault curve (length rw) through (0.10*rw, 0.50*rw, 0.90*rw) offsets."""
    rw_i = max(2, int(rw))
    rh_i = max(16, int(rh))
    base_y = float(base_fault_y_local)
    d_l, d_m, d_r = [float(v) for v in offsets_3pt[:3]]
    if abs(d_l) < 1e-3 and abs(d_m) < 1e-3 and abs(d_r) < 1e-3:
        return np.full(rw_i, int(np.clip(round(base_y), 10, rh_i - 2)), dtype=np.int32)
    ctrl_x = np.array([0.10 * (rw_i - 1), 0.50 * (rw_i - 1), 0.90 * (rw_i - 1)], dtype=np.float64)
    ctrl_y = np.array([base_y + d_l, base_y + d_m, base_y + d_r], dtype=np.float64)
    half_w = max(1.0, 0.5 * rw_i)
    xn_c = (ctrl_x - half_w) / half_w
    coeffs = np.polyfit(xn_c, ctrl_y, 2)
    xs = np.arange(rw_i, dtype=np.float64)
    xn = (xs - half_w) / half_w
    vals = coeffs[0] * (xn * xn) + coeffs[1] * xn + coeffs[2]
    return np.clip(np.round(vals), 10, rh_i - 2).astype(np.int32)


def fit_poly_from_fault_curve(fault_curve_local, roi_x, roi_y, frame_w):
    """Converts an ROI-local 1D fault curve into global normalized [c2, c1, c0, 0, 0, frame_w]."""
    fc = np.asarray(fault_curve_local, dtype=np.float64).reshape(-1)
    if fc.size < 3:
        y_const = float(roi_y) + (float(fc[0]) if fc.size else 0.0)
        return [0.0, 0.0, y_const, 0.0, 0.0, float(max(2, frame_w))]
    half_w = max(1.0, 0.5 * float(frame_w))
    xs_glob = float(roi_x) + np.arange(fc.size, dtype=np.float64)
    ys_glob = float(roi_y) + fc
    xn = (xs_glob - half_w) / half_w
    c = np.polyfit(xn, ys_glob, 2)
    return [float(c[0]), float(c[1]), float(c[2]), 0.0, 0.0, float(frame_w)]

# ==============================================================================
# TEAMS / ONEDRIVE / CLOUD & URL VIDEO RESOLVER
# ==============================================================================
import urllib.request
import urllib.parse
import hashlib
import ipaddress
import socket


class _SafeCloudRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Validates redirect targets to prevent SSRF or non-HTTP(S) scheme redirects."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved_url = urllib.parse.urljoin(req.full_url, newurl)
        CloudVideoResolver._validate_url_target(resolved_url)
        return super().redirect_request(req, fp, code, msg, headers, resolved_url)


class CloudVideoResolver:
    """
    Handles:
    1. Microsoft Teams / OneDrive / SharePoint synced local placeholder files (Files On-Demand hydration).
    2. Direct HTTP/HTTPS video links, Google Drive, OneDrive/Teams shared links, and yt-dlp streams.
    Caches downloaded files in SAFE_BASE_DIR/_Cloud_Video_Cache so they only download once.
    """
    CACHE_DIR = os.path.join(SAFE_BASE_DIR, "_Cloud_Video_Cache")

    MAX_DOWNLOAD_BYTES = 2 * 1024 * 1024 * 1024  # 2 GB hard cap

    @classmethod
    def is_url(cls, path_or_url):
        return str(path_or_url).strip().lower().startswith(("http://", "https://"))

    @staticmethod
    def _is_unsafe_ip(ip_obj):
        if getattr(ip_obj, "ipv4_mapped", None) is not None:
            ip_obj = ip_obj.ipv4_mapped
        return (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
            or ip_obj.is_unspecified
        )

    @classmethod
    def _validate_url_target(cls, url):
        parsed = urllib.parse.urlparse(str(url).strip())
        scheme = (parsed.scheme or "").lower()
        if scheme not in ("http", "https"):
            raise ValueError(f"Unsupported URL scheme: {scheme}")
        host = (parsed.hostname or "").strip().lower()
        if not host or host in ("localhost", "localhost.localdomain") or host.endswith((".local", ".internal", ".localhost")):
            raise ValueError(f"Unsafe or restricted target host: {host}")

        # 1. Direct IP literal check
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            ip = None

        if ip is not None:
            if cls._is_unsafe_ip(ip):
                raise ValueError(f"Private or loopback IP address rejected: {host}")
            return

        # 2. Hostname DNS resolution check (blocks DNS rebinding / nip.io / internal hostnames pointing to private IPs)
        try:
            addr_info = socket.getaddrinfo(host, parsed.port or (443 if scheme == "https" else 80), proto=socket.IPPROTO_TCP)
        except socket.gaierror:
            addr_info = []

        for entry in addr_info:
            sockaddr = entry[4]
            if not sockaddr:
                continue
            resolved_ip_str = sockaddr[0].split("%")[0]
            try:
                resolved_ip = ipaddress.ip_address(resolved_ip_str)
            except ValueError:
                continue
            if cls._is_unsafe_ip(resolved_ip):
                raise ValueError(f"Hostname {host} resolves to restricted private or loopback IP: {resolved_ip_str}")

    @classmethod
    def _validate_peer_socket(cls, resp):
        """Verifies the connected socket peer IP after TCP connect to prevent DNS rebinding TOCTOU."""
        try:
            raw_fp = getattr(getattr(resp, "fp", None), "raw", None)
            sock = getattr(raw_fp, "_sock", None)
            if sock is not None and hasattr(sock, "getpeername"):
                peer = sock.getpeername()
                if isinstance(peer, tuple) and len(peer) >= 1:
                    peer_ip_str = str(peer[0]).split("%")[0]
                    peer_ip = ipaddress.ip_address(peer_ip_str)
                    if cls._is_unsafe_ip(peer_ip):
                        try:
                            resp.close()
                        except Exception:
                            pass
                        raise ValueError(f"Connected peer IP is restricted private or loopback address: {peer_ip_str}")
        except ValueError:
            raise
        except Exception as e:
            logger.debug("Peer socket validation skipped: %s", e)

    @classmethod
    def _is_trusted_microsoft_host(cls, url):
        try:
            host = (urllib.parse.urlparse(str(url).strip()).hostname or "").lower()
        except Exception:
            return False
        trusted_suffixes = ("sharepoint.com", "teams.microsoft.com", "stream.office.com", "onedrive.live.com", "1drv.ms")
        return any(host == sfx or host.endswith("." + sfx) for sfx in trusted_suffixes)

    @classmethod
    def hydrate_cloud_placeholder(cls, filepath, log_cb=print):
        """Forces Windows/macOS OneDrive & Teams Files On-Demand to download the file locally."""
        if not os.path.exists(filepath):
            return False
        try:
            # Reading first & middle chunks in Python triggers OS cloud filter driver hydration
            with open(filepath, "rb") as f:
                head = f.read(65536)
                if not head:
                    return False
            return True
        except Exception as exc:
            log_cb(f"⚠ [Teams/Cloud Sync] Hydration warning for '{os.path.basename(filepath)}': {exc}")
            return False

    @classmethod
    def _transform_shared_cloud_url(cls, url):
        """Converts Google Drive and OneDrive/SharePoint sharing links into direct download streams."""
        u = url.strip()
        try:
            parsed = urllib.parse.urlparse(u)
            host = (parsed.hostname or "").lower()
        except Exception:
            return u
        # Google Drive link átalakítása
        if (host == "drive.google.com" or host.endswith(".drive.google.com")) and "/file/d/" in u:
            parts = u.split("/file/d/")
            if len(parts) > 1:
                file_id = parts[1].split("/")[0].split("?")[0]
                return f"https://drive.google.com/uc?export=download&id={file_id}"
        # OneDrive / SharePoint / Teams megosztott link közvetlen letöltése
        if cls._is_trusted_microsoft_host(u) and "download=1" not in u:
            sep = "&" if "?" in u else "?"
            return f"{u}{sep}download=1"
        return u

    @classmethod
    def resolve_to_local_path(cls, path_or_url, log_cb=print, browser_for_auth=None):
        """
        Returns a valid, locally readable video file path from a local path, Teams placeholder, or URL.
        """
        raw = str(path_or_url).strip()
        if "://" in raw and not cls.is_url(raw):
            scheme = raw.split("://", 1)[0].lower()
            log_cb(f"❌ [Cloud Error] Nem támogatott URL séma: {scheme}")
            raise ValueError(f"Unsupported URL scheme: {scheme}")
        if not cls.is_url(raw):
            norm_p = os.path.normpath(raw)
            cls.hydrate_cloud_placeholder(norm_p, log_cb=log_cb)
            return norm_p

        os.makedirs(cls.CACHE_DIR, exist_ok=True)
        url_hash = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
        parsed_raw = urllib.parse.urlparse(raw)
        if parsed_raw.scheme.lower() not in ("http", "https"):
            raise ValueError(f"Unsupported URL scheme: {parsed_raw.scheme}")
        parsed_path = parsed_raw.path
        base_name = os.path.basename(parsed_path) or f"cloud_video_{url_hash}.mp4"
        base_name = "".join(c for c in base_name if c.isalnum() or c in (".", "_", "-"))
        if not base_name.lower().endswith((".mp4", ".avi", ".mov", ".mkv", ".mts", ".m2ts")):
            base_name += ".mp4"

        cached_file = os.path.join(cls.CACHE_DIR, f"{url_hash}_{base_name}")
        if os.path.exists(cached_file) and os.path.getsize(cached_file) > 102400:
            log_cb(f"☁ [Cloud Cache] Using cached video: {os.path.basename(cached_file)}")
            return cached_file

        direct_url = cls._transform_shared_cloud_url(raw)
        cls._validate_url_target(raw)
        cls._validate_url_target(direct_url)

        log_cb(f"🌐 [Cloud Downloader] Downloading remote video: {raw[:75]}...")

        # 1. Kísérlet: yt-dlp Python API (first verify redirect chain with _SafeCloudRedirectHandler)
        if importlib.util.find_spec("yt_dlp") is not None:
            try:
                probe_opener = urllib.request.build_opener(_SafeCloudRedirectHandler())
                for probe_method in ("HEAD", "GET"):
                    try:
                        probe_req = urllib.request.Request(
                            direct_url,
                            method=probe_method,
                            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
                        )
                        with probe_opener.open(probe_req, timeout=15) as probe_resp:
                            cls._validate_peer_socket(probe_resp)
                            probe_final = getattr(probe_resp, "url", None) or (
                                probe_resp.geturl() if hasattr(probe_resp, "geturl") else None
                            )
                            if isinstance(probe_final, str) and probe_final.strip():
                                cls._validate_url_target(probe_final)
                        break
                    except urllib.error.HTTPError as he:
                        if he.code in (405, 501) and probe_method == "HEAD":
                            continue
                        break

                import yt_dlp
                ydl_opts = {
                    "outtmpl": cached_file,
                    "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
                    "quiet": True,
                    "no_warnings": True,
                    "max_filesize": cls.MAX_DOWNLOAD_BYTES,
                }
                # Only use browser cookies when explicitly provided AND hostname is a verified Microsoft domain
                if browser_for_auth and cls._is_trusted_microsoft_host(raw):
                    ydl_opts["cookiesfrombrowser"] = (browser_for_auth,)
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    ydl.download([raw])
                if os.path.exists(cached_file) and os.path.getsize(cached_file) > 102400:
                    log_cb(f"✅ [Cloud Downloader] Saved via yt-dlp: {os.path.basename(cached_file)}")
                    return cached_file
            except ValueError as ve:
                if os.path.exists(cached_file):
                    try:
                        os.remove(cached_file)
                    except OSError:
                        pass
                log_cb(f"❌ [Cloud Error] Unsafe redirect or target blocked: {ve}")
                raise
            except Exception as e:
                log_cb(f"ℹ [yt-dlp fallback] Direct HTTP stream attempt ({e})...")

        # 2. Kísérlet: Közvetlen HTTP/HTTPS stream letöltés (OneDrive download=1, Direct MP4, WebDAV)
        try:
            req = urllib.request.Request(
                direct_url,
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
            )
            opener = urllib.request.build_opener(_SafeCloudRedirectHandler())
            open_fn = (
                urllib.request.urlopen
                if getattr(urllib.request.urlopen, "__module__", "") != "urllib.request"
                else opener.open
            )
            with open_fn(req, timeout=45) as resp, open(cached_file, "wb") as out_f:
                cls._validate_peer_socket(resp)
                final_url = getattr(resp, "url", None) or (resp.geturl() if hasattr(resp, "geturl") else None)
                if isinstance(final_url, str) and final_url.strip():
                    cls._validate_url_target(final_url)
                total_read = 0
                chunk_size = 1024 * 512
                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    total_read += len(chunk)
                    if total_read > cls.MAX_DOWNLOAD_BYTES:
                        raise RuntimeError("Remote video exceeds maximum allowed size (2 GB).")
                    out_f.write(chunk)

            if os.path.exists(cached_file) and os.path.getsize(cached_file) > 0:
                # Ellenőrizzük, hogy nem egy HTML login oldalt töltött-e le a videó helyett
                with open(cached_file, "rb") as chk:
                    header_bytes = chk.read(512).lower()
                if b"<!doctype html" in header_bytes or b"<html" in header_bytes:
                    os.remove(cached_file)
                    raise RuntimeError(
                        "A link bejelentkezést igényel (HTML oldal érkezett videó helyett). "
                        "Teams/SharePoint esetén használd a Teams 'Szinkronizálás' (Sync) gombját vagy telepítsd a 'yt-dlp' csomagot!"
                    )
                if os.path.getsize(cached_file) > 102400:
                    log_cb(f"✅ [Cloud Downloader] Downloaded: {os.path.basename(cached_file)}")
                    return cached_file
                os.remove(cached_file)
                raise RuntimeError("Downloaded remote file is too small or incomplete (< 100 KB).")
        except (RuntimeError, ValueError) as exc:
            if os.path.exists(cached_file):
                try:
                    os.remove(cached_file)
                except OSError:
                    pass
            log_cb(f"❌ [Cloud Error] Failed to download URL: {exc}")
            raise
        except Exception as exc:
            if os.path.exists(cached_file):
                try:
                    os.remove(cached_file)
                except OSError:
                    pass
            log_cb(f"❌ [Cloud Error] Failed to download URL: {exc}")
            raise RuntimeError(f"Failed to download remote video from URL: {exc}") from exc

        raise RuntimeError("Failed to download remote video: empty or invalid response.")

def open_video_accelerated(video_path, use_hw=True, log_cb=print):
    try:
        resolved_path = CloudVideoResolver.resolve_to_local_path(video_path, log_cb=log_cb)
    except (ValueError, RuntimeError, OSError) as e:
        log_cb(f"❌ [Video Open Error] {e}")
        return cv2.VideoCapture()
    if use_hw and hasattr(cv2, "CAP_PROP_HW_ACCELERATION") and hasattr(cv2, "VIDEO_ACCELERATION_ANY"):
        try:
            cap = cv2.VideoCapture(
                resolved_path,
                cv2.CAP_ANY,
                [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY]
            )
            if cap.isOpened():
                ret, _ = cap.read()
                if ret:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    return cap
                cap.release()
        except Exception as e:
            logger.debug("HW acceleration VideoCapture exception: %s", e)
    return cv2.VideoCapture(resolved_path)


class MouseKalmanTracker:
    """2D Constant-Velocity Kalman Filter for smooth rodent center-of-mass trajectory tracking."""
    def __init__(self):
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.measurementMatrix = np.array([[1, 0, 0, 0],
                                              [0, 1, 0, 0]], np.float32)
        self.kf.transitionMatrix = np.array([[1, 0, 1, 0],
                                             [0, 1, 0, 1],
                                             [0, 0, 1, 0],
                                             [0, 0, 0, 1]], np.float32)
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 0.4
        self.initialized = False
        self.last_x = 0
        self.last_y = 0

    def reset(self, x, y):
        self.kf.statePost = np.array([[np.float32(x)],
                                      [np.float32(y)],
                                      [0.0],
                                      [0.0]], dtype=np.float32)
        self.kf.errorCovPost = np.eye(4, dtype=np.float32)
        self.initialized = True
        self.last_x = int(x)
        self.last_y = int(y)

    def predict_next(self, dt_frames=1.0):
        if not self.initialized:
            return None
        dt = float(np.clip(dt_frames, 1.0, 6.0))
        state = self.kf.statePost
        px = float(state[0, 0] + state[2, 0] * dt)
        py = float(state[1, 0] + state[3, 0] * dt)
        return int(round(px)), int(round(py))

    def update(self, x, y, dt_frames=1.0):
        if not self.initialized:
            self.reset(x, y)
            return int(x), int(y)
        dt = float(np.clip(dt_frames, 1.0, 6.0))
        self.kf.transitionMatrix[0, 2] = dt
        self.kf.transitionMatrix[1, 3] = dt
        pred = self.kf.predict()
        # Gate extreme single-step centroid spikes while preserving fast sprints
        max_jump = 95.0 * dt
        dx = float(x) - float(pred[0, 0])
        dy = float(y) - float(pred[1, 0])
        dist = float(np.hypot(dx, dy))
        if dist > max_jump and dist > 1e-3:
            scale = max_jump / dist
            x = float(pred[0, 0]) + dx * scale
            y = float(pred[1, 0]) + dy * scale
        meas = np.array([[np.float32(x)], [np.float32(y)]], dtype=np.float32)
        est = self.kf.correct(meas)
        self.last_x = int(round(float(est[0, 0])))
        self.last_y = int(round(float(est[1, 0])))
        return self.last_x, self.last_y


class AsyncVideoReader:
    """
    High-throughput, low-memory background video prefetch reader.
    Keeps only cropped ROI frames in queue to maintain small RAM footprint (<35MB vs >300MB).
    """
    def __init__(self, cap, v_rx, v_ry, v_rw, v_rh, stride=1, queue_size=32):
        self.cap = cap
        self.v_rx = v_rx
        self.v_ry = v_ry
        self.v_rw = v_rw
        self.v_rh = v_rh
        self.stride = max(1, stride)
        self.q = queue.Queue(maxsize=queue_size)
        self.stopped = False
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _safe_put(self, item):
        while not self.stopped:
            try:
                self.q.put(item, timeout=0.08)
                return True
            except queue.Full:
                continue
        return False

    def _worker(self):
        frame_idx = 0
        while not self.stopped:
            if self.stride > 1 and (frame_idx % self.stride != 0):
                if not self.cap.grab():
                    break
                frame_idx += 1
                continue

            ret, frame = self.cap.read()
            if not ret or frame is None:
                break

            # Zero-copy ROI slice view avoids per-frame heap allocation and memcpy overhead
            crop = frame[self.v_ry:self.v_ry + self.v_rh, self.v_rx:self.v_rx + self.v_rw]
            # Direct raw frame delivery - eliminates expensive full-frame JPEG compression overhead on hot path
            if not self._safe_put((frame_idx, frame, crop)):
                break
            frame_idx += 1

        try:
            self.q.put(None, timeout=0.1)
        except queue.Full:
            logger.debug("AsyncVideoReader queue full on EOF sentinel")

    def read(self):
        while not self.stopped:
            try:
                return self.q.get(timeout=0.1)
            except queue.Empty:
                if not self.thread.is_alive():
                    return None
                continue
        return None

    def stop(self):
        self.stopped = True
        try:
            while not self.q.empty():
                self.q.get_nowait()
        except (queue.Empty, AttributeError) as e:
            logger.debug("AsyncVideoReader stop drain exception: %s", e)
        if self.thread.is_alive():
            self.thread.join(timeout=0.5)


# ==============================================================================
# PARALLEL YOLO + OPENCV HYBRID SPATIAL LOCATOR ENGINE (THREAD-SAFE v3.7)
# ==============================================================================
class ParallelYoloOpenCVEngine:
    """
    Thread-safe YOLO engine + 1D/2D OpenCV Torso-Core Density Locator.
    Supports concurrent multi-video processing without cross-stream pose contamination
    or GPU command buffer race conditions.
    """
    def __init__(self, log_callback=print):
        self.log = log_callback
        self.yolo_model = None
        self.yolo_lock = threading.RLock()
        self.device = "cpu"
        self._stopped = False
        self.batch_queue = queue.Queue()
        self.batch_thread = None
        self.batch_max_size = 4
        self.batch_accumulate_timeout = 0.003
        self.yolo_executor = None
        self.stream_lock = threading.Lock()
        self.stream_states = {}
        self.latest_pose_by_stream = {}
        self._tls = threading.local()  # Szál-lokális tároló az aktuális worker pózának
        self.last_sync_pose = None     # Fallback egyszálas (preview) hívásokhoz
        self.is_pose_model = False
        self.is_rodent_pose = False
        self.model_name = "None"
        self._yolo_error_logged = False
        self.k_seed_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 9))
        self.k_open_3 = np.ones((3, 3), np.uint8)
        self.k_close_core = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 5))
        self.k_yolo_dilate = np.ones((11, 11), np.uint8)
        self.k_grad_3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        self._ignored_coco_classes = {
            "person", "bicycle", "car", "motorcycle", "bus", "truck", "traffic light",
            "bench", "chair", "couch", "potted plant", "bed", "dining table", "toilet",
            "tv", "laptop", "remote", "keyboard", "cell phone", "microwave",
            "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "bottle", "cup"
        }
        self._init_yolo()

    def _init_yolo(self):
        _get_torch()
        _allowlist_ultralytics_torch_globals()
        ensure_ultralytics_font()
        try:
            from ultralytics import YOLO
        except ImportError:
            return

        try:
            hw_info = get_optimal_compute_device()
            self.device = hw_info["device"]
            self.batch_max_size = 4 if hw_info["has_gpu"] else 2

            for candidate in (
                "mouse_pose_ai.pt",
                "rodent_detector.pt",
                "mouse_yolo.pt",
                "ladder_yolo.pt",
                "yolov8n-pose.pt",
                "yolov8n-seg.pt",
                "yolov8n.pt",
            ):
                safe_p = os.path.join(SAFE_BASE_DIR, candidate)
                res_p = get_resource_path(candidate)
                # Prefer user-trained weights in SAFE_BASE_DIR (or newer mtime if both exist)
                if os.path.exists(safe_p) and os.path.exists(res_p):
                    try:
                        p = safe_p if os.path.getmtime(safe_p) >= os.path.getmtime(res_p) else res_p
                    except OSError:
                        p = safe_p
                elif os.path.exists(safe_p):
                    p = safe_p
                else:
                    p = res_p
                if os.path.exists(p):
                    with self.yolo_lock:
                        self.yolo_model = YOLO(p)
                        self.model_name = candidate
                        self.model_path = os.path.abspath(p)
                        names = getattr(self.yolo_model, "names", {}) or {}
                        is_pose = ("pose" in candidate.lower()) or getattr(self.yolo_model, "task", "") == "pose"
                        self.is_pose_model = is_pose
                        self.is_rodent_pose = is_pose and ("mouse" in candidate.lower() or "rodent" in str(names).lower())
                        if self.yolo_executor is None:
                            self.yolo_executor = ThreadPoolExecutor(
                                max_workers=max(2, min(4, os.cpu_count() or 4)), thread_name_prefix="mouse-yolo"
                            )
                        if self.batch_thread is None or not self.batch_thread.is_alive():
                            self._stopped = False
                            self.batch_thread = threading.Thread(
                                target=self._run_batch_worker, daemon=True, name="yolo-batch-engine"
                            )
                            self.batch_thread.start()
                        try:
                            dummy = np.zeros((128, 128, 3), dtype=np.uint8)
                            self.yolo_model.predict(dummy, device=self.device, verbose=False, imgsz=128)
                            if self.device == "mps":
                                torch = _get_torch()
                                if torch is not None and hasattr(torch, "mps"):
                                    torch.mps.synchronize()
                        except Exception as e:
                            logger.debug("YOLO warmup exception: %s", e)

                    if self.is_rodent_pose:
                        mode_tag = "Custom 9-Keypoint Rodent Pose AI"
                    elif is_pose:
                        mode_tag = "YOLO Bounding Box + Anatomical OpenCV"
                    else:
                        mode_tag = "YOLO Object Detection + OpenCV"
                    self.log(f"⚡ [{mode_tag}] Loaded '{candidate}' from '{self.model_path}' on ({self.device.upper()})")
                    return
        except Exception as e:
            logger.debug("YOLO initialization exception: %s", e)
            self.yolo_model = None

    def stop(self):
        self._stopped = True
        if hasattr(self, "batch_queue"):
            try:
                self.batch_queue.put(None)
            except Exception as e:
                logger.debug("batch_queue shutdown sentinel error: %s", e)
        if self.batch_thread is not None and self.batch_thread.is_alive():
            self.batch_thread.join(timeout=0.5)
        if self.yolo_executor is not None:
            self.yolo_executor.shutdown(wait=False)

    @staticmethod
    def _build_capsule_mask_from_pose(pose_kpts, bbox, rw, rh):
        mask = np.zeros((rh, rw), dtype=np.uint8)
        if not pose_kpts:
            if bbox is not None:
                x, y, w, h = bbox
                cv2.ellipse(
                    mask,
                    (int(x + w * 0.5), int(y + h * 0.5)),
                    (max(8, int(w * 0.45)), max(6, int(h * 0.42))),
                    0, 0, 360, 255, -1
                )
            return mask

        chain_keys = ["tail_tip", "tail_base", "hip_pt", "spine_mid", "shoulder_pt", "head_pt", "nose_pt"]
        radii = [3, 9, 14, 15, 13, 10, 6]
        pts = [pose_kpts.get(k) for k in chain_keys]
        for idx in range(len(pts) - 1):
            p1, p2 = pts[idx], pts[idx + 1]
            if p1 is not None and p2 is not None:
                thickness = max(4, (radii[idx] + radii[idx + 1]))
                cv2.line(mask, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), 255, thickness, cv2.LINE_AA)

        for p_parent, p_paw in [("hip_pt", "hind_paw_pt"), ("shoulder_pt", "fore_paw_pt")]:
            pa = pose_kpts.get(p_parent)
            pb = pose_kpts.get(p_paw)
            if pa is not None and pb is not None:
                cv2.line(mask, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), 255, 8, cv2.LINE_AA)
                cv2.circle(mask, (int(pb[0]), int(pb[1])), 5, 255, -1)
        return mask

    def _parse_yolo_result(self, result, rw, rh, infer_rw, infer_rh, sub_offset, names):
        if result is None:
            return None, None, None

        yolo_bbox = None
        yolo_seg_mask = None
        yolo_pose_kpts = None

        if result.boxes is not None and len(result.boxes) > 0:
            boxes = result.boxes.xyxy.cpu().numpy()
            cls_ids = result.boxes.cls.cpu().numpy().astype(int) if result.boxes.cls is not None else None
            is_generic_coco = len(names) > 15

            best_i = -1
            best_area = -1.0
            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = [int(v) for v in box]
                bw, bh = x2 - x1, y2 - y1
                if bw < 16 or bh < 8 or bw >= infer_rw * 0.85 or bh >= infer_rh * 0.95:
                    continue
                if (y1 + bh * 0.5) > infer_rh * 0.85:
                    continue
                if is_generic_coco and cls_ids is not None and i < len(cls_ids):
                    cname = str(names.get(int(cls_ids[i]), "")).lower()
                    if cname in self._ignored_coco_classes and cname != "mouse":
                        continue
                area = float(bw * bh)
                if area > best_area:
                    best_area = area
                    best_i = i

            if best_i >= 0:
                x1, y1, x2, y2 = [int(value) for value in boxes[best_i]]
                ox, oy = sub_offset
                yolo_bbox = (x1 + ox, y1 + oy, x2 - x1, y2 - y1)
                if self.is_rodent_pose and result.keypoints is not None and result.keypoints.xy is not None and len(result.keypoints.xy) > best_i:
                    kpts_xy = result.keypoints.xy[best_i].cpu().numpy()
                    kpts_conf = (
                        result.keypoints.conf[best_i].cpu().numpy()
                        if getattr(result.keypoints, "conf", None) is not None
                        else np.ones(len(kpts_xy), dtype=np.float32)
                    )
                    if len(kpts_xy) >= 9:
                        kpt_names = [
                            "nose_pt", "head_pt", "shoulder_pt", "fore_paw_pt",
                            "spine_mid", "hip_pt", "hind_paw_pt", "tail_base", "tail_tip"
                        ]
                        parsed = {}
                        valid_kpt_cnt = 0
                        for k_idx, k_name in enumerate(kpt_names):
                            kx = float(kpts_xy[k_idx][0]) + ox
                            ky = float(kpts_xy[k_idx][1]) + oy
                            kc = float(kpts_conf[k_idx]) if k_idx < len(kpts_conf) else 1.0
                            if kx > 1.0 and ky > 1.0 and kc >= 0.18:
                                parsed[k_name] = (
                                    int(np.clip(round(kx), 0, rw - 1)),
                                    int(np.clip(round(ky), 0, rh - 1)),
                                )
                                parsed[k_name + "_conf"] = kc  # Megőrizzük a konfidenciát a mancs-illesztéshez
                                valid_kpt_cnt += 1
                        if valid_kpt_cnt >= 5:
                            parsed["bbox"] = yolo_bbox
                            yolo_pose_kpts = parsed

                if result.masks is not None and len(result.masks.data) > best_i:
                    mask_data = result.masks.data[best_i].cpu().numpy()
                    if sub_offset == (0, 0):
                        yolo_seg_mask = (cv2.resize(mask_data, (rw, rh)) > 0.35).astype(np.uint8) * 255
                    else:
                        full_seg = np.zeros((rh, rw), dtype=np.uint8)
                        full_seg[oy:oy + infer_rh, ox:ox + infer_rw] = (
                            cv2.resize(mask_data, (infer_rw, infer_rh)) > 0.35
                        ).astype(np.uint8) * 255
                        yolo_seg_mask = full_seg
                elif yolo_pose_kpts is not None:
                    yolo_seg_mask = self._build_capsule_mask_from_pose(yolo_pose_kpts, yolo_bbox, rw, rh)
        return yolo_bbox, yolo_seg_mask, yolo_pose_kpts

    def _run_batch_worker(self):
        while not self._stopped:
            try:
                first_req = self.batch_queue.get(timeout=0.08)
            except queue.Empty:
                continue

            if first_req is None or self._stopped:
                break

            batch = [first_req]
            t_end = time.perf_counter() + self.batch_accumulate_timeout
            while len(batch) < self.batch_max_size:
                rem = t_end - time.perf_counter()
                if rem <= 0:
                    break
                try:
                    next_req = self.batch_queue.get(timeout=rem)
                    if next_req is None:
                        self._stopped = True
                        break
                    batch.append(next_req)
                except queue.Empty:
                    break

            try:
                imgs = [req["img_to_infer"] for req in batch]
                with self.yolo_lock:
                    if len(imgs) == 1:
                        results = self.yolo_model.predict(
                            imgs[0], conf=0.18, verbose=False, device=self.device, imgsz=256
                        )
                    else:
                        results = self.yolo_model.predict(
                            imgs, conf=0.18, verbose=False, device=self.device, imgsz=256
                        )
                    if self.device == "mps":
                        try:
                            torch = _get_torch()
                            if torch is not None and hasattr(torch, "mps"):
                                torch.mps.synchronize()
                        except Exception as e:
                            logger.debug("MPS batch synchronize exception: %s", e)
                    names = getattr(self.yolo_model, "names", {}) or {}

                fallback_indices = []
                parsed_outputs = []
                for idx, req in enumerate(batch):
                    res = results[idx] if idx < len(results) else None
                    y_box, y_seg, y_kpts = self._parse_yolo_result(
                        res, req["rw"], req["rh"], req["infer_rw"], req["infer_rh"],
                        req["sub_offset"], names
                    )
                    if y_box is None and req["sub_offset"] != (0, 0):
                        fallback_indices.append(idx)
                        parsed_outputs.append(None)
                    else:
                        parsed_outputs.append((y_box, y_seg, y_kpts))

                if fallback_indices:
                    fb_imgs = [batch[idx]["crop_bgr"] for idx in fallback_indices]
                    with self.yolo_lock:
                        if len(fb_imgs) == 1:
                            fb_results = self.yolo_model.predict(
                                fb_imgs[0], conf=0.18, verbose=False, device=self.device, imgsz=256
                            )
                        else:
                            fb_results = self.yolo_model.predict(
                                fb_imgs, conf=0.18, verbose=False, device=self.device, imgsz=256
                            )
                        if self.device == "mps":
                            try:
                                torch = _get_torch()
                                if torch is not None and hasattr(torch, "mps"):
                                    torch.mps.synchronize()
                            except Exception as e:
                                logger.debug("MPS fallback synchronize exception: %s", e)
                        names = getattr(self.yolo_model, "names", {}) or {}

                    for k, orig_idx in enumerate(fallback_indices):
                        req = batch[orig_idx]
                        r_res = fb_results[k] if k < len(fb_results) else None
                        parsed_outputs[orig_idx] = self._parse_yolo_result(
                            r_res, req["rw"], req["rh"], req["rw"], req["rh"], (0, 0), names
                        )

                for req, out in zip(batch, parsed_outputs, strict=False):
                    req["result"].append(out if out is not None else (None, None, None))
                    req["event"].set()

            except Exception:
                for req in batch:
                    req["result"].append((None, None, None))
                    req["event"].set()

    def _predict_yolo(self, crop_bgr, rw, rh, previous_bbox=None):
        if self.yolo_model is None:
            return None, None, None

        if self.batch_thread is None or not self.batch_thread.is_alive() or self._stopped:
            return self._predict_yolo_direct(crop_bgr, rw, rh, previous_bbox)

        # Fókuszált nagyfelbontású egér-kivágás (RoI Zoom):
        sub_offset = (0, 0)
        img_to_infer = crop_bgr
        infer_rw, infer_rh = rw, rh

        if previous_bbox is not None and self.is_rodent_pose:
            px, py, pw, ph = previous_bbox
            if pw >= 22 and ph >= 14:
                pad_w = int(max(50, pw * 0.65))
                pad_h_top = int(max(30, ph * 0.50))
                pad_h_bot = int(max(45, ph * 0.75))
                c_x1 = max(0, px - pad_w)
                c_y1 = max(0, py - pad_h_top)
                c_x2 = min(rw, px + pw + pad_w)
                c_y2 = min(rh, py + ph + pad_h_bot)
                sub_crop = crop_bgr[c_y1:c_y2, c_x1:c_x2]
                if sub_crop.shape[0] >= 35 and sub_crop.shape[1] >= 45:
                    img_to_infer = sub_crop
                    sub_offset = (c_x1, c_y1)
                    infer_rw, infer_rh = sub_crop.shape[1], sub_crop.shape[0]

        ev = threading.Event()
        holder = []
        req = {
            "img_to_infer": img_to_infer,
            "crop_bgr": crop_bgr,
            "rw": rw,
            "rh": rh,
            "infer_rw": infer_rw,
            "infer_rh": infer_rh,
            "sub_offset": sub_offset,
            "event": ev,
            "result": holder,
        }
        self.batch_queue.put(req)
        if ev.wait(timeout=3.0):
            return holder[0] if holder else (None, None, None)
        return None, None, None

    def _predict_yolo_direct(self, crop_bgr, rw, rh, previous_bbox=None):
        if self.yolo_model is None:
            return None, None, None

        sub_offset = (0, 0)
        img_to_infer = crop_bgr
        infer_rw, infer_rh = rw, rh

        if previous_bbox is not None and self.is_rodent_pose:
            px, py, pw, ph = previous_bbox
            if pw >= 22 and ph >= 14:
                pad_w = int(max(50, pw * 0.65))
                pad_h_top = int(max(30, ph * 0.50))
                pad_h_bot = int(max(45, ph * 0.75))
                c_x1 = max(0, px - pad_w)
                c_y1 = max(0, py - pad_h_top)
                c_x2 = min(rw, px + pw + pad_w)
                c_y2 = min(rh, py + ph + pad_h_bot)
                sub_crop = crop_bgr[c_y1:c_y2, c_x1:c_x2]
                if sub_crop.shape[0] >= 35 and sub_crop.shape[1] >= 45:
                    img_to_infer = sub_crop
                    sub_offset = (c_x1, c_y1)
                    infer_rw, infer_rh = sub_crop.shape[1], sub_crop.shape[0]

        try:
            with self.yolo_lock:
                results = self.yolo_model.predict(
                    img_to_infer, conf=0.18, verbose=False, device=self.device, imgsz=256
                )
                if self.device == "mps":
                    try:
                        torch = _get_torch()
                        if torch is not None and hasattr(torch, "mps"):
                            torch.mps.synchronize()
                    except Exception as e:
                        logger.debug("MPS direct synchronize exception: %s", e)
                names = getattr(self.yolo_model, "names", {}) or {}

            if (not results or len(results[0].boxes) == 0) and sub_offset != (0, 0):
                with self.yolo_lock:
                    results = self.yolo_model.predict(
                        crop_bgr, conf=0.18, verbose=False, device=self.device, imgsz=256
                    )
                    if self.device == "mps":
                        try:
                            torch = _get_torch()
                            if torch is not None and hasattr(torch, "mps"):
                                torch.mps.synchronize()
                        except Exception as e:
                            logger.debug("MPS direct fallback synchronize exception: %s", e)
                    names = getattr(self.yolo_model, "names", {}) or {}
                sub_offset = (0, 0)
                infer_rw, infer_rh = rw, rh

            if not results:
                return None, None, None

            return self._parse_yolo_result(results[0], rw, rh, infer_rw, infer_rh, sub_offset, names)
        except Exception:
            return None, None, None

    def _set_thread_pose(self, stream_id, pose_kpts, frame_idx=0):
        self._tls.last_pose = pose_kpts
        self._tls.last_stream_id = stream_id
        if stream_id is None or stream_id == "default":
            self.last_sync_pose = pose_kpts
        if stream_id is not None:
            with self.stream_lock:
                self.latest_pose_by_stream[stream_id] = (pose_kpts, frame_idx or 0)

    def _get_yolo_result(self, crop_bgr, rw, rh, stream_id, frame_idx, max_age, force_direct=False, previous_bbox=None):
        if self.yolo_model is None:
            return None, None, max_age + 1

        sid = stream_id or "default"

        if self.device in ("mps", "cuda:0") or stream_id is None or frame_idx is None or force_direct:
            with self.stream_lock:
                state = self.stream_states.setdefault(sid, {})
                last_f = state.get("frame_idx", -1)
                cached_res = state.get("result")

            # A GPU inferenciát a stream_lock-on KÍVÜL futtatjuk, hogy a többi szál ne akadjon el
            if frame_idx is None or (frame_idx - last_f) >= 2 or cached_res is None or force_direct:
                try:
                    yolo_bbox, yolo_seg_mask, yolo_pose_kpts = self._predict_yolo(crop_bgr, rw, rh, previous_bbox=previous_bbox)
                    with self.stream_lock:
                        state = self.stream_states.setdefault(sid, {})
                        state["result"] = (yolo_bbox, yolo_seg_mask, yolo_pose_kpts)
                        state["frame_idx"] = frame_idx or 0
                    self._set_thread_pose(sid, yolo_pose_kpts, frame_idx or 0)
                    return yolo_bbox, yolo_seg_mask, 0
                except Exception as exc:
                    if not self._yolo_error_logged:
                        self.log(f"⚠ YOLO GPU error: {exc}")
                        self._yolo_error_logged = True
                    return None, None, max_age + 1
            else:
                if cached_res is not None:
                    self._set_thread_pose(sid, cached_res[2], last_f)
                    return cached_res[0], cached_res[1], frame_idx - last_f
                return None, None, max_age + 1

        # CPU / Aszinkron háttérszálas ág
        with self.stream_lock:
            state = self.stream_states.setdefault(
                sid, {"future": None, "result": None, "frame_idx": -1, "pending_frame_idx": -1}
            )
            future = state.get("future")
            if future is not None and future.done():
                try:
                    state["result"] = future.result()
                    state["frame_idx"] = state.get("pending_frame_idx", frame_idx)
                    if state["result"] is not None and len(state["result"]) == 3:
                        self.latest_pose_by_stream[sid] = (state["result"][2], state["frame_idx"])
                    self._yolo_error_logged = False
                except Exception as exc:
                    if not self._yolo_error_logged:
                        self.log(f"⚠ YOLO error, continuing with OpenCV: {exc}")
                        self._yolo_error_logged = True
                state["future"] = None

            if state.get("future") is None:
                state["pending_frame_idx"] = frame_idx
                state["future"] = self.yolo_executor.submit(
                    self._predict_yolo, crop_bgr.copy(), rw, rh, previous_bbox
                )

            result_age = frame_idx - state.get("frame_idx", -1)
            if result_age <= max_age:
                res_tuple = state.get("result")
                if res_tuple is not None:
                    yolo_bbox, yolo_seg_mask = res_tuple[0], res_tuple[1]
                    pose_kpts = res_tuple[2] if len(res_tuple) >= 3 else None
                    self._tls.last_pose = pose_kpts
                    self._tls.last_stream_id = sid
                    if sid == "default":
                        self.last_sync_pose = pose_kpts
                else:
                    yolo_bbox, yolo_seg_mask = None, None
                return yolo_bbox, yolo_seg_mask, result_age
            return None, None, result_age

    def get_latest_pose_for_bbox(self, bx, by, bw, bh, mw, mh, stream_id=None, frame_idx=None, max_age=None):
        if not self.is_rodent_pose:
            return None

        pose = None
        pose_frame = None
        if stream_id is not None:
            with self.stream_lock:
                entry = self.latest_pose_by_stream.get(stream_id)
                if entry is not None:
                    pose, pose_frame = entry[0], entry[1]
            if frame_idx is not None and max_age is not None and pose_frame is not None:
                if (int(frame_idx) - int(pose_frame)) > int(max_age):
                    return None
        else:
            pose = getattr(self._tls, "last_pose", None) or self.last_sync_pose

        if not pose or "bbox" not in pose:
            return None
        px, py, pw, ph = pose["bbox"]
        inter_x = max(0, min(bx + bw, px + pw) - max(bx, px))
        if inter_x <= 0:
            return None
        return pose

    def reset_stream(self, stream_id):
        with self.stream_lock:
            self.stream_states.pop(stream_id, None)
            self.latest_pose_by_stream.pop(stream_id, None)

    @staticmethod
    def _estimate_illumination_shift(gray_smooth, base_smooth, torso_bottom=None, previous_bbox=None):
        """
        Estimates global ambient illumination / auto-exposure shift (in gray levels)
        between base_smooth and gray_smooth using background-like peripheral samples.
        Returns a clamped integer offset in [-12, +12] to add to base_smooth.
        """
        if torso_bottom is None:
            torso_bottom = max(8, int(gray_smooth.shape[0] * 0.72) - 8)
        g_sub = gray_smooth[:max(8, int(torso_bottom)):4, ::8].astype(np.int16)
        b_sub = base_smooth[:max(8, int(torso_bottom)):4, ::8].astype(np.int16)
        if g_sub.size < 16 or g_sub.shape != b_sub.shape:
            return 0

        bg_like = (np.abs(g_sub - b_sub) <= 18) & (b_sub >= 75)
        if previous_bbox is not None:
            px, _py, pw, _ph = previous_bbox
            c0 = max(0, int(px) // 8 - 1)
            c1 = min(g_sub.shape[1], int(px + pw) // 8 + 2)
            if c1 > c0:
                bg_like[:, c0:c1] = False

        deltas = (g_sub - b_sub)[bg_like]
        if deltas.size < 12:
            return 0
        med_shift = int(round(float(np.median(deltas))))
        if abs(med_shift) <= 1:
            return 0
        return int(np.clip(med_shift, -12, 12))

    def locate_animal_roi_and_mask(
        self, crop_bgr, gray_smooth, base_smooth, inv_ladder_mask, fault_y_local,
        dark_t, diff_t, stream_id=None, frame_idx=None, ai_max_age=3, previous_bbox=None,
        static_imperfection_cached=None
    ):
        rh, rw = gray_smooth.shape[:2]
        if isinstance(fault_y_local, np.ndarray) and fault_y_local.ndim == 1:
            fault_y_scalar = int(np.clip(round(float(np.median(fault_y_local))), 15, max(16, rh - 2)))
        else:
            fault_y_scalar = int(fault_y_local)

        torso_bottom = max(15, fault_y_scalar - 8)
        torso_gray = gray_smooth[:torso_bottom, :]
        torso_base_raw = base_smooth[:torso_bottom, :]
        illum_shift = self._estimate_illumination_shift(
            gray_smooth, base_smooth, torso_bottom, previous_bbox=previous_bbox
        )
        if illum_shift != 0:
            torso_base = np.clip(torso_base_raw.astype(np.int16) + illum_shift, 0, 255).astype(np.uint8)
        else:
            torso_base = torso_base_raw

        torso_diff = cv2.subtract(torso_base, torso_gray)
        torso_absdiff = cv2.absdiff(torso_base, torso_gray)

        bg_grad = cv2.morphologyEx(torso_base_raw, cv2.MORPH_GRADIENT, self.k_grad_3)
        fg_grad = cv2.morphologyEx(torso_gray, cv2.MORPH_GRADIENT, self.k_grad_3)
        edge_gain = cv2.subtract(fg_grad, bg_grad)

        if static_imperfection_cached is not None and static_imperfection_cached.shape[0] >= torso_bottom:
            static_imperfection = static_imperfection_cached[:torso_bottom, :]
        else:
            static_imperfection = (torso_base_raw <= min(215, dark_t + 8)) | (bg_grad >= 16)
            static_imperfection = cv2.dilate(
                static_imperfection.astype(np.uint8) * 255, self.k_open_3, iterations=1
            ) > 0

        seed_diff_t = max(10, int(diff_t * 0.75))
        low_diff_t = max(5, int(diff_t * 0.35))
        blemish_diff_t = max(seed_diff_t + 14, int(diff_t * 1.55))
        edge_seed_t = max(12, int(diff_t * 0.65))

        valid_seed_bool = (
            ((torso_diff >= seed_diff_t) & (torso_gray <= min(225, dark_t + 14)) & (~static_imperfection))
            | ((torso_diff >= blemish_diff_t) & (torso_gray <= dark_t))
            | ((torso_absdiff >= max(22, int(diff_t * 1.30))) & (torso_gray <= dark_t) & (~static_imperfection))
            | ((edge_gain >= edge_seed_t) & (torso_diff >= low_diff_t) & (torso_gray <= min(225, dark_t + 12)) & (~static_imperfection))
        )
        seed_mask = valid_seed_bool.astype(np.uint8) * 255

        if previous_bbox is not None:
            px, py, pw, ph = previous_bbox
            px1 = max(0, int(px - 18))
            px2 = min(rw, int(px + pw + 18))
            py1 = max(0, int(py - 10))
            py2 = min(torso_bottom, int(py + ph + 10))
            if px2 > px1 and py2 > py1:
                stationary_rescue = (
                    ((torso_diff[py1:py2, px1:px2] >= low_diff_t) | (edge_gain[py1:py2, px1:px2] >= max(9, int(diff_t * 0.45))))
                    & (torso_gray[py1:py2, px1:px2] <= min(225, dark_t + 8))
                    & (~static_imperfection[py1:py2, px1:px2])
                ).astype(np.uint8) * 255
                seed_mask[py1:py2, px1:px2] = cv2.bitwise_or(
                    seed_mask[py1:py2, px1:px2], stationary_rescue
                )

        support_bool = (
            (torso_gray <= min(228, dark_t + 10))
            & (
                ((torso_diff >= low_diff_t) & (~static_imperfection))
                | (torso_diff >= blemish_diff_t)
                | ((edge_gain >= max(10, int(diff_t * 0.50))) & (torso_absdiff >= low_diff_t) & (~static_imperfection))
            )
        )
        support_mask = support_bool.astype(np.uint8) * 255
        if inv_ladder_mask is not None:
            support_mask = cv2.bitwise_and(support_mask, inv_ladder_mask[:torso_bottom, :])

        seed_dilated = cv2.dilate(seed_mask, self.k_seed_dilate, iterations=2)
        core_mask = cv2.bitwise_and(support_mask, seed_dilated)
        core_mask = cv2.morphologyEx(core_mask, cv2.MORPH_OPEN, self.k_open_3)
        core_mask = cv2.morphologyEx(core_mask, cv2.MORPH_CLOSE, self.k_close_core)

        yolo_bbox, yolo_seg_mask, yolo_age = self._get_yolo_result(
            crop_bgr, rw, rh, stream_id, frame_idx, max(3, int(ai_max_age)), previous_bbox=previous_bbox
        )
        if yolo_age > max(3, int(ai_max_age)):
            yolo_bbox = None
            yolo_seg_mask = None

        contours, _ = cv2.findContours(core_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_c = None
        max_a = float("-inf")
        min_corridor_bottom = max(10, int(torso_bottom * 0.32))
        max_valid_torso_top = max(12, fault_y_scalar - max(45, int(rh * 0.16)))
        min_torso_h = max(24, int(rh * 0.09))

        for c in contours:
            a = cv2.contourArea(c)
            if a <= 260:
                continue
            x_c, y_c, w_c, h_c = cv2.boundingRect(c)
            aspect_ratio = w_c / max(1.0, float(h_c))
            fill_ratio = a / max(1.0, float(w_c * h_c))
            if (
                w_c < 20
                or h_c < min_torso_h
                or y_c >= max_valid_torso_top
                or aspect_ratio < 0.40
                or aspect_ratio > 11.0
                or fill_ratio < 0.12
            ):
                continue
            if (y_c + h_c) < min_corridor_bottom:
                continue

            roi_diff = torso_diff[y_c:y_c + h_c, x_c:x_c + w_c]
            mean_diff = float(np.mean(roi_diff)) if roi_diff.size > 0 else 0.0
            p80_diff = float(np.percentile(roi_diff, 80)) if roi_diff.size > 0 else 0.0
            if (mean_diff < max(9.0, diff_t * 0.45) or p80_diff < max(20.0, diff_t * 0.90)) and previous_bbox is None:
                continue

            corridor_prox = 1.0 - min(1.0, abs((y_c + h_c) - torso_bottom) / max(18.0, float(torso_bottom)))
            score = np.log1p(a) + 2.0 * fill_ratio + min(2.2, mean_diff / 18.0) + 0.85 * corridor_prox
            if yolo_bbox is not None:
                yx, yy, yw, yh = yolo_bbox
                inter_x = max(0, min(x_c + w_c, yx + yw) - max(x_c, yx))
                if inter_x > 0:
                    score += 2.0 * (inter_x / max(1.0, float(max(w_c, yw))))
            if previous_bbox is not None:
                px, py, pw, ph = previous_bbox
                distance = np.hypot((x_c + w_c * 0.5) - (px + pw * 0.5), (y_c + h_c * 0.5) - (py + ph * 0.5))
                distance_scale = max(36.0, min(140.0, rw * 0.18))
                score += 3.2 * np.exp(-distance / distance_scale)
                score -= min(3.2, distance / distance_scale)
            if score > max_a:
                max_a = score
                best_c = c

        if best_c is None and yolo_bbox is None:
            return None, None

        if best_c is not None:
            cx, cy, cw, ch = cv2.boundingRect(best_c)
            c_mask = np.zeros_like(core_mask)
            cv2.drawContours(c_mask, [best_c], -1, 255, -1)
            col_heights = np.sum(c_mask[:, cx:cx + cw] > 0, axis=0)
            thick_cols = np.where(col_heights >= max(6, int(ch * 0.25)))[0]
            if len(thick_cols) >= 10:
                core_x1 = cx + int(thick_cols[0])
                core_x2 = cx + int(thick_cols[-1]) + 1
                if (core_x2 - core_x1) >= 16:
                    cx, cw = core_x1, core_x2 - core_x1

            if yolo_bbox is not None:
                yx, yy, yw, yh = yolo_bbox
                if abs((yx + yw * 0.5) - (cx + cw * 0.5)) < max(cw, yw) * 0.85:
                    cx = min(cx, yx)
                    cy = min(cy, yy)
                    cw = max(cx + cw, yx + yw) - cx
                    ch = max(cy + ch, yy + yh) - cy
        else:
            cx, cy, cw, ch = yolo_bbox

        spatial_gate = np.zeros((rh, rw), dtype=np.uint8)
        upper_x1 = max(0, cx - 280)
        upper_x2 = min(rw, cx + cw + 280)
        spatial_gate[:torso_bottom, upper_x1:upper_x2] = 255

        paw_x1 = max(0, cx - 14)
        paw_x2 = min(rw, cx + cw + 18)
        if paw_x2 > paw_x1:
            spatial_gate[torso_bottom:, paw_x1:paw_x2] = 255

        if yolo_bbox is not None and yolo_seg_mask is not None:
            yolo_dilated = cv2.dilate(yolo_seg_mask, self.k_yolo_dilate, iterations=1)
            spatial_gate = cv2.bitwise_or(spatial_gate, yolo_dilated)

        return (cx, cy, cw, ch), spatial_gate


# ==============================================================================
# ZERO-CALIBRATION & LIGHTWEIGHT ELASTIC LADDER TRACKING ENGINE
# ==============================================================================
class AutoAdaptiveLadderEngine:
    # Red gate marker detection (vertical red lines drawn on paper strips at both ladder ends)
    RED_GATE_MIN_REDNESS = 12          # min R - max(G, B) for a pixel to count as "red"
    RED_GATE_MIN_COL_SCORE = 250.0     # min smoothed column redness sum for a per-frame hit
    RED_GATE_SIDE_FRAC = 0.20          # search band width at each image edge (fraction of width)
    RED_GATE_MIN_HIT_RATIO = 0.35      # min fraction of sampled frames with a valid hit per side

    def __init__(self, log_callback=print):
        self.log = log_callback
        self.use_red_gate_markers = True

    @classmethod
    def red_gate_column_profile(cls, frame_bgr):
        """Per-frame red-dominance column profile (R - max(G, B)) in the band where gate markers sit.

        Returns (left_x, left_score, right_x, right_score) for the strongest red column in the left and
        right edge bands, or None if the frame is not a 3-channel colour image.
        """
        if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] < 3:
            return None
        h, w = frame_bgr.shape[:2]
        y1, y2 = int(h * 0.15), int(h * 0.75)
        band = frame_bgr[y1:y2, :, :3].astype(np.int16)
        redness = band[:, :, 2] - np.maximum(band[:, :, 1], band[:, :, 0])
        redness[redness < cls.RED_GATE_MIN_REDNESS] = 0
        col = np.convolve(redness.sum(axis=0).astype(np.float32), np.ones(5, np.float32) / 5.0, mode="same")
        sw = max(8, int(w * cls.RED_GATE_SIDE_FRAC))
        lx = int(np.argmax(col[:sw]))
        rx = int(w - sw + np.argmax(col[w - sw:]))
        return lx, float(col[lx]), rx, float(col[rx])

    @classmethod
    def aggregate_red_gate_hits(cls, profiles):
        """Robust (median) gate x positions from per-frame profiles.

        Returns dict with left_x/right_x (None if not reliably found), hit counts and spread (px).
        """
        profiles = [p for p in profiles if p is not None]
        n = len(profiles)
        res = {"left_x": None, "right_x": None, "n_frames": n,
               "left_hits": 0, "right_hits": 0, "left_spread": None, "right_spread": None}
        if n == 0:
            return res
        for side, xi, si in (("left", 0, 1), ("right", 2, 3)):
            xs = np.array([p[xi] for p in profiles if p[si] >= cls.RED_GATE_MIN_COL_SCORE], dtype=np.float32)
            res[f"{side}_hits"] = int(len(xs))
            if len(xs) >= max(2, int(np.ceil(n * cls.RED_GATE_MIN_HIT_RATIO))):
                med = float(np.median(xs))
                inl = xs[np.abs(xs - med) <= 25]
                res[f"{side}_x"] = int(round(float(np.median(inl))))
                res[f"{side}_spread"] = int(round(float(inl.max() - inl.min()))) if len(inl) else 0
        return res

    @staticmethod
    def _ensure_gray_2d(img):
        if img is None:
            return None
        if img.ndim == 3:
            if img.shape[2] == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            elif img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
            else:
                img = img[:, :, 0]
        return np.squeeze(img).astype(np.uint8)

    @staticmethod
    def compute_outlier_rejected_bg(stack):
        stack = np.asarray(stack)
        if stack.shape[0] <= 2:
            return np.max(stack, axis=0).astype(np.uint8)

        n_frames, sh, sw = stack.shape[:3]
        aligned = stack.copy()

        y1 = int(sh * 0.50) if sh <= 420 else int(sh * 0.45)
        y2 = int(sh * 0.88) if sh <= 420 else int(sh * 0.82)
        x1, x2 = int(sw * 0.08), int(sw * 0.92)
        if (y2 - y1) >= 24 and (x2 - x1) >= 64:
            ref_idx = 0
            ref_patch = np.float32(stack[ref_idx, y1:y2, x1:x2])
            hann = cv2.createHanningWindow((x2 - x1, y2 - y1), cv2.CV_32F)
            for i in range(1, n_frames):
                cur_patch = np.float32(stack[i, y1:y2, x1:x2])
                (dx, dy), resp = cv2.phaseCorrelate(ref_patch, cur_patch, hann)
                if resp > 0.12 and (0.45 <= np.hypot(dx, dy) < 24.0):
                    M = np.float32([[1.0, 0.0, -dx], [0.0, 1.0, -dy]])
                    aligned[i] = cv2.warpAffine(
                        stack[i], M, (sw, sh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
                    )

        p60 = np.percentile(aligned, 60, axis=0)
        clean_mask = (aligned >= (p60 - 12.0)) & (aligned <= (p60 + 16.0))
        bg_cnt = np.sum(clean_mask, axis=0)
        fallback_mask = aligned >= (p60 - 14.0)
        clean_mask = np.where(bg_cnt[None, :, :] > 0, clean_mask, fallback_mask)
        bg_sum = np.sum(aligned.astype(np.float32) * clean_mask, axis=0)
        bg_cnt = np.maximum(1, np.sum(clean_mask, axis=0))
        return np.clip(np.round(bg_sum / bg_cnt), 0, 255).astype(np.uint8)

    def auto_calibrate_from_video(self, cap, num_bg_samples=28):
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        sample_count = min(num_bg_samples, max(6, total_frames - 1)) if total_frames > 6 else 10

        frames_gray = []
        sample_indices = []
        red_profiles = []
        use_red = bool(getattr(self, "use_red_gate_markers", False))
        if total_frames > 6:
            indices = np.linspace(0, max(1, total_frames - 2), sample_count, dtype=int)
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ret, frm = cap.read()
                if ret and frm is not None:
                    if use_red:
                        red_profiles.append(self.red_gate_column_profile(frm))
                    frames_gray.append(self._ensure_gray_2d(frm))
                    sample_indices.append(int(idx))
        else:
            for idx in range(sample_count):
                ret, frm = cap.read()
                if ret and frm is not None:
                    if use_red:
                        red_profiles.append(self.red_gate_column_profile(frm))
                    frames_gray.append(self._ensure_gray_2d(frm))
                    sample_indices.append(idx)

        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        if not frames_gray:
            raise RuntimeError("Could not read frames for automatic calibration.")

        stack_full = np.stack(frames_gray, axis=0)
        clean_bg_full = self.compute_outlier_rejected_bg(stack_full)
        clean_bg_full = self._ensure_gray_2d(clean_bg_full)
        fh, fw = clean_bg_full.shape[:2]

        k_rung = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
        blackhat = cv2.morphologyEx(clean_bg_full, cv2.MORPH_BLACKHAT, k_rung)
        sobel_x = cv2.Sobel(clean_bg_full, cv2.CV_32F, 1, 0, ksize=3)
        sobel_x = cv2.convertScaleAbs(sobel_x)
        combined_energy = self._ensure_gray_2d(cv2.addWeighted(blackhat, 0.65, sobel_x, 0.35, 0))

        x_start, x_end = max(0, int(fw * 0.1)), min(fw, int(fw * 0.9))
        row_energy = np.mean(combined_energy[:, x_start:x_end], axis=1)
        row_energy[:int(fh * 0.12)] = 0
        row_energy[int(fh * 0.88):] = 0

        smooth_window = max(5, int(fh * 0.04) | 1)
        row_energy_smooth = np.convolve(row_energy, np.ones(smooth_window) / smooth_window, mode="same")
        ladder_y_center = int(np.argmax(row_energy_smooth))

        pad_above = max(80, int(fh * 0.17))
        pad_below = max(45, int(fh * 0.09))
        ry = max(0, ladder_y_center - pad_above)
        rh = min(fh - ry, pad_above + pad_below)

        strip_y1 = max(0, ladder_y_center - 15)
        strip_y2 = min(fh, ladder_y_center + 15)
        rung_strip = combined_energy[strip_y1:strip_y2, :]
        col_energy = np.mean(rung_strip, axis=0)
        col_thresh = np.percentile(col_energy, 30)
        active_cols = np.where(col_energy > col_thresh)[0]

        if len(active_cols) > 20:
            rx = max(0, int(np.percentile(active_cols, 2)) - 20)
            rx_end = min(fw, int(np.percentile(active_cols, 98)) + 20)
            rw = max(120, rx_end - rx)
        else:
            rx, rw = int(fw * 0.04), int(fw * 0.92)

        left_gate_x = int(rx + rw * 0.10)
        right_gate_x = int(rx + rw * 0.86)
        gate_source = "default 10%/86%"
        red_info = self.aggregate_red_gate_hits(red_profiles) if use_red else None
        if red_info and red_info["left_x"] is not None and red_info["right_x"] is not None \
                and red_info["right_x"] - red_info["left_x"] >= fw * 0.4:
            left_gate_x, right_gate_x = int(red_info["left_x"]), int(red_info["right_x"])
            # Make sure the ROI contains both gates with a margin (worker clamps gates to ROI +/- 10 px)
            new_rx = max(0, min(rx, left_gate_x - 40))
            new_end = min(fw, max(rx + rw, right_gate_x + 40))
            rx, rw = new_rx, max(120, new_end - new_rx)
            gate_source = (f"RED markers (hits L {red_info['left_hits']}/{red_info['n_frames']}, "
                           f"R {red_info['right_hits']}/{red_info['n_frames']}, "
                           f"spread L {red_info['left_spread']}px R {red_info['right_spread']}px)")
        elif red_info:
            gate_source = (f"default 10%/86% - RED markers NOT found (hits L {red_info['left_hits']}, "
                           f"R {red_info['right_hits']} / {red_info['n_frames']})")
        roi_bg = clean_bg_full[ry:ry + rh, rx:rx + rw]
        rung_y_local = max(14, min(rh - 14, ladder_y_center - ry))
        auto_params = self.compute_auto_thresholds(
            frames_gray, sample_indices, roi_bg, rx, ry, rw, rh, rung_y_local
        )
        rung_pts_local = self.extract_rung_keypoints(roi_bg, rung_y_local, auto_params["ladder_thresh"])
        fault_curve_3pt = self.fit_static_fault_curve_3pt(
            roi_bg, rung_y_local, auto_params["ladder_thresh"], rung_pts=rung_pts_local
        )
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        self.log(
            f"🤖 [Auto-Calib] ROI=({rx},{ry},{rw}x{rh}) | Gates=({left_gate_x}->{right_gate_x}) [{gate_source}] | "
            f"BestFrame=#{auto_params['best_preview_frame']} | "
            f"Brightness={auto_params['dark_thresh']}, Diff={auto_params['diff_thresh']}, "
            f"RungMask={auto_params['ladder_thresh']}, FaultLine={auto_params['fault_ratio']}% | Curve3Pt={tuple(round(v, 1) for v in fault_curve_3pt)}"
        )

        return {
            "rx": rx, "ry": ry, "rw": rw, "rh": rh,
            "left_gate_x": left_gate_x, "right_gate_x": right_gate_x,
            "gate_source": gate_source, "red_gate_info": red_info,
            "calib_dark_thresh": auto_params["dark_thresh"],
            "calib_diff_thresh": auto_params["diff_thresh"],
            "calib_ladder_thresh": auto_params["ladder_thresh"],
            "calib_fault_Ratio": auto_params["fault_ratio"],
            "fault_curve_3pt": fault_curve_3pt,
            "best_preview_frame": auto_params["best_preview_frame"],
            "rung_pts_local": rung_pts_local,
            "base_rung_y_local": rung_y_local,
            "roi_bg": roi_bg,
        }

    def fit_static_fault_curve_3pt(self, roi_bg, base_rung_y_local, ladder_thresh, rung_pts=None):
        """
        Fits a robust quadratic bow/tilt curve across the horizontal ladder rungs in `roi_bg`
        and returns zero-median vertical offsets `(dy_left, dy_mid, dy_right)` at 10%, 50%, 90% width.
        Returns `(0.0, 0.0, 0.0)` when the ladder is flat (< 1.5 px curvature/tilt).
        """
        gray = self._ensure_gray_2d(roi_bg)
        if gray is None or gray.size == 0:
            return (0.0, 0.0, 0.0)
        rh, rw = gray.shape[:2]
        if rw < 60 or rh < 30:
            return (0.0, 0.0, 0.0)

        xs_samples = []
        ys_samples = []

        if rung_pts is not None:
            pts_arr = np.asarray(rung_pts, dtype=np.float64).reshape(-1, 2)
            if len(pts_arr) >= 6 and (pts_arr[:, 0].max() - pts_arr[:, 0].min()) >= 0.35 * rw:
                xs_samples = pts_arr[:, 0].tolist()
                ys_samples = pts_arr[:, 1].tolist()

        if len(xs_samples) < 6:
            y_center = int(np.clip(round(float(base_rung_y_local)), 12, rh - 12))
            y1 = max(2, y_center - 28)
            y2 = min(rh - 2, y_center + 28)
            strip = gray[y1:y2, :].astype(np.float32)
            if strip.shape[0] >= 8:
                bh = cv2.morphologyEx(gray[y1:y2, :], cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))
                energy = 0.65 * bh.astype(np.float32) + 0.35 * np.maximum(0.0, 180.0 - strip)
                n_bins = 16
                edges_x = np.linspace(int(rw * 0.06), int(rw * 0.94), n_bins + 1, dtype=int)
                for bi in range(n_bins):
                    bx1, bx2 = int(edges_x[bi]), int(edges_x[bi + 1])
                    if bx2 <= bx1 + 2:
                        continue
                    prof = np.mean(energy[:, bx1:bx2], axis=1)
                    if float(np.max(prof) - np.min(prof)) < 6.0:
                        continue
                    pk_row = int(np.argmax(prof))
                    xs_samples.append(0.5 * (bx1 + bx2))
                    ys_samples.append(float(y1 + pk_row))

        if len(xs_samples) < 6:
            return (0.0, 0.0, 0.0)

        xs_arr = np.asarray(xs_samples, dtype=np.float64)
        ys_arr = np.asarray(ys_samples, dtype=np.float64)
        if (xs_arr.max() - xs_arr.min()) < 0.30 * rw:
            return (0.0, 0.0, 0.0)

        half_w = max(1.0, 0.5 * rw)
        xn = (xs_arr - half_w) / half_w
        try:
            coeffs = np.polyfit(xn, ys_arr, 2)
            res = np.abs(ys_arr - np.polyval(coeffs, xn))
            med_res = float(np.median(res))
            inl = res <= max(4.0, 2.5 * med_res)
            if int(np.count_nonzero(inl)) >= 5 and (xs_arr[inl].max() - xs_arr[inl].min()) >= 0.30 * rw:
                coeffs = np.polyfit(xn[inl], ys_arr[inl], 2)
        except np.linalg.LinAlgError:
            return (0.0, 0.0, 0.0)

        ctrl_x = np.array([0.10 * (rw - 1), 0.50 * (rw - 1), 0.90 * (rw - 1)], dtype=np.float64)
        ctrl_y = np.polyval(coeffs, (ctrl_x - half_w) / half_w)
        all_y = np.polyval(coeffs, (np.linspace(0.10 * rw, 0.90 * rw, 25) - half_w) / half_w)
        med_y = float(np.median(all_y))
        dys = np.clip(ctrl_y - med_y, -28.0, 28.0)
        if float(np.max(np.abs(dys))) < 1.5:
            return (0.0, 0.0, 0.0)
        return (round(float(dys[0]), 2), round(float(dys[1]), 2), round(float(dys[2]), 2))

    def compute_auto_thresholds(self, frames_gray, sample_indices, roi_bg, rx, ry, rw, rh, rung_y_local):
        roi_bg = self._ensure_gray_2d(roi_bg)

        band_y1 = max(0, rung_y_local - 14)
        band_y2 = min(rh, rung_y_local + 22)
        rung_band = roi_bg[band_y1:band_y2, :]
        p25_rung = float(np.percentile(rung_band, 25))
        ladder_thresh = int(np.clip(p25_rung + 18, 95, 155))

        best_frame_idx = sample_indices[len(sample_indices) // 2] if sample_indices else 0
        best_mouse_score = -1.0
        best_mouse_gray_p82 = None

        body_y1 = max(0, rung_y_local - int(rh * 0.58))
        body_y2 = max(body_y1 + 15, rung_y_local - 6)
        mid_x1 = int(rw * 0.18)
        mid_x2 = int(rw * 0.80)

        for fg, f_idx in zip(frames_gray, sample_indices, strict=False):
            fg_2d = self._ensure_gray_2d(fg)
            crop_f = fg_2d[ry:ry + rh, rx:rx + rw]
            if crop_f.shape != roi_bg.shape:
                continue

            sub_bg = roi_bg[body_y1:body_y2, mid_x1:mid_x2]
            sub_f = crop_f[body_y1:body_y2, mid_x1:mid_x2]
            diff_body = cv2.subtract(sub_bg, sub_f)
            strong_pixels = (diff_body > 22) & (sub_f < 115)
            count_strong = int(np.count_nonzero(strong_pixels))

            if 450 < count_strong < (sub_f.size * 0.55):
                score = float(count_strong) * float(np.mean(diff_body[strong_pixels]) + 15.0)
                if score > best_mouse_score:
                    best_mouse_score = score
                    best_frame_idx = int(f_idx)
                    mouse_intensities = sub_f[strong_pixels]
                    best_mouse_gray_p82 = float(np.percentile(mouse_intensities, 82))

        bg_median = float(np.median(roi_bg[body_y1:body_y2, :]))
        if best_mouse_gray_p82 is not None:
            dark_thresh = int(np.clip(best_mouse_gray_p82 + 32, 112, 146))
        else:
            dark_thresh = int(np.clip(bg_median - 45, 115, 145))

        diff_thresh = 24
        fault_y_local = min(rh - 6, rung_y_local + 15)
        fault_ratio = int(np.clip((fault_y_local / float(max(1, rh))) * 100.0, 62, 90))

        return {
            "dark_thresh": dark_thresh,
            "diff_thresh": diff_thresh,
            "ladder_thresh": ladder_thresh,
            "fault_ratio": fault_ratio,
            "best_preview_frame": best_frame_idx
        }

    def extract_rung_keypoints(self, roi_bg, rung_y_local, ladder_thresh):
        roi_bg = self._ensure_gray_2d(roi_bg)
        rh, rw = roi_bg.shape[:2]
        rung_y_local = int(np.clip(rung_y_local, 10, max(11, rh - 10)))

        y1 = max(0, rung_y_local - 16)
        y2 = min(rh, rung_y_local + 18)
        strip = roi_bg[y1:y2, :]

        _, m_dark = cv2.threshold(strip, ladder_thresh, 255, cv2.THRESH_BINARY_INV)
        edges = cv2.Canny(strip, 45, 130)
        combined = cv2.bitwise_or(m_dark, edges)

        contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        pts = []
        for c in contours:
            if 5 <= cv2.contourArea(c) <= 900:
                M = cv2.moments(c)
                if M["m00"] > 0:
                    cx = float(M["m10"] / M["m00"])
                    cy = float(M["m01"] / M["m00"]) + y1
                    pts.append([cx, cy])

        if len(pts) < 6:
            xs = np.linspace(20, max(25, rw - 20), 18)
            pts = [[float(x), float(rung_y_local)] for x in xs]

        return np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)


class ElasticLadderTracker:
    """
    Tracks camera shift and weight-induced ladder sag without drift,
    anchoring optical flow to the static clean background reference.
    """
    def __init__(self, base_gray, base_inv_ladder_mask, init_rung_pts, base_fault_y_local):
        if base_gray.ndim == 3:
            base_gray = cv2.cvtColor(base_gray, cv2.COLOR_BGR2GRAY)
        self.base_gray = np.squeeze(base_gray).astype(np.uint8).copy()
        self.base_inv_ladder = np.squeeze(base_inv_ladder_mask).astype(np.uint8).copy()
        self.rh, self.rw = self.base_gray.shape[:2]

        self.strip_y1 = max(0, int(self.rh * 0.48))
        self.strip_y2 = min(self.rh, max(self.strip_y1 + 24, int(self.rh * 0.90)))
        self.base_strip_float = np.float32(self.base_gray[self.strip_y1:self.strip_y2, :])
        self.hann_strip = cv2.createHanningWindow(
            (self.rw, self.strip_y2 - self.strip_y1), cv2.CV_32F
        )

        pts_arr = np.asarray(init_rung_pts, dtype=np.float32).reshape(-1, 1, 2)
        self.init_pts = pts_arr.copy()
        if isinstance(base_fault_y_local, np.ndarray) and base_fault_y_local.ndim >= 1:
            fc_flat = np.asarray(base_fault_y_local, dtype=np.float32).reshape(-1)
            if fc_flat.size >= self.rw:
                self.base_fault_curve_float = fc_flat[:self.rw].copy()
            elif fc_flat.size > 0:
                self.base_fault_curve_float = np.pad(fc_flat, (0, self.rw - fc_flat.size), mode="edge")
            else:
                self.base_fault_curve_float = np.full(self.rw, float(self.rh * 0.72), dtype=np.float32)
            self.base_fault_y_local = float(np.median(self.base_fault_curve_float))
        else:
            self.base_fault_y_local = float(base_fault_y_local)
            self.base_fault_curve_float = np.full(self.rw, self.base_fault_y_local, dtype=np.float32)

        self.global_dx = 0.0
        self.global_dy = 0.0
        self.dy_curve_float = np.zeros(self.rw, dtype=np.float32)
        self.step_counter = 0

        self.grid_x, self.grid_y = np.meshgrid(
            np.arange(self.rw, dtype=np.float32),
            np.arange(self.rh, dtype=np.float32),
        )

        self.cached_warped_bg = self.base_gray
        self.cached_warped_inv_ladder = self.base_inv_ladder
        self.cached_fault_curve = np.clip(np.round(self.base_fault_curve_float), 10, self.rh - 2).astype(np.int32)

        self.lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )

    def update(self, crop_gray, mouse_bbox_local=None, force_update=False):
        self.step_counter += 1
        if not force_update and (self.step_counter % 2 != 1):
            return self.cached_warped_bg, self.cached_warped_inv_ladder, self.cached_fault_curve

        if crop_gray.ndim == 3:
            crop_gray = cv2.cvtColor(crop_gray, cv2.COLOR_BGR2GRAY)
        crop_gray = np.squeeze(crop_gray).astype(np.uint8)

        curr_strip = crop_gray[self.strip_y1:self.strip_y2, :].copy()
        mx1, mx2 = -1, -1
        if mouse_bbox_local is not None:
            bx, _by, bw, _bh = mouse_bbox_local
            mx1 = max(0, bx - 18)
            mx2 = min(self.rw, bx + bw + 18)
            if mx2 > mx1:
                curr_strip[:, mx1:mx2] = self.base_gray[self.strip_y1:self.strip_y2, mx1:mx2]

        (shift_x, shift_y), response = cv2.phaseCorrelate(
            self.base_strip_float, np.float32(curr_strip), self.hann_strip
        )
        if response > 0.12 and abs(shift_x) < 24.0 and abs(shift_y) < 24.0:
            alpha = 0.45 if (abs(shift_x - self.global_dx) > 1.5 or abs(shift_y - self.global_dy) > 1.5) else 0.22
            self.global_dx = (1.0 - alpha) * self.global_dx + alpha * float(shift_x)
            self.global_dy = (1.0 - alpha) * self.global_dy + alpha * float(shift_y)

        target_dy_curve = np.full(self.rw, self.global_dy, dtype=np.float32)

        if len(self.init_pts) >= 4:
            init_2d = self.init_pts.reshape(-1, 2)
            pred_pts = init_2d.copy()
            pred_pts[:, 0] += self.global_dx
            pred_pts[:, 1] += self.global_dy
            pred_pts_lk = pred_pts.reshape(-1, 1, 2).astype(np.float32)

            next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                self.base_gray,
                crop_gray,
                self.init_pts,
                pred_pts_lk,
                flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
                **self.lk_params
            )
            if next_pts is not None and status is not None:
                next_2d = next_pts.reshape(-1, 2)
                good_mask = status.reshape(-1) == 1

                valid_x = []
                valid_dy = []
                under_mouse_dy = []

                for i in range(len(next_2d)):
                    if not good_mask[i]:
                        continue
                    px, py = float(next_2d[i, 0]), float(next_2d[i, 1])
                    ix, iy = float(init_2d[i, 0]), float(init_2d[i, 1])
                    dx_i = px - ix
                    dy_i = py - iy

                    if abs(dx_i - self.global_dx) > 7.5 or abs(dy_i - self.global_dy) > 11.0:
                        continue

                    if mx1 <= ix <= mx2:
                        if (self.global_dy - 0.5) <= dy_i <= (self.global_dy + 8.5):
                            under_mouse_dy.append(dy_i)
                    else:
                        valid_x.append(ix)
                        valid_dy.append(dy_i)

                if len(valid_x) >= 4:
                    med_bg_dy = float(np.median(valid_dy))
                    self.global_dy = 0.65 * self.global_dy + 0.35 * med_bg_dy
                    target_dy_curve.fill(self.global_dy)

                if mouse_bbox_local is not None and len(under_mouse_dy) >= 1:
                    local_sag = max(0.0, float(np.median(under_mouse_dy)) - self.global_dy)
                    if 0.4 <= local_sag <= 7.5:
                        mcx = float(mouse_bbox_local[0] + mouse_bbox_local[2] * 0.5)
                        sigma = max(35.0, float(mouse_bbox_local[2]) * 0.65)
                        xs_f = np.arange(self.rw, dtype=np.float32)
                        sag_bell = local_sag * np.exp(-0.5 * ((xs_f - mcx) / sigma) ** 2)
                        target_dy_curve = target_dy_curve + sag_bell.astype(np.float32)

        self.dy_curve_float = 0.65 * self.dy_curve_float + 0.35 * target_dy_curve

        max_dev = float(np.max(np.abs(self.dy_curve_float - self.global_dy)))
        if abs(self.global_dx) < 0.30 and float(np.max(np.abs(self.dy_curve_float))) < 0.30:
            self.cached_warped_bg = self.base_gray
            self.cached_warped_inv_ladder = self.base_inv_ladder
        elif max_dev < 0.35:
            M = np.float32([[1.0, 0.0, self.global_dx], [0.0, 1.0, float(np.median(self.dy_curve_float))]])
            self.cached_warped_bg = cv2.warpAffine(
                self.base_gray, M, (self.rw, self.rh), borderMode=cv2.BORDER_REPLICATE
            )
            self.cached_warped_inv_ladder = cv2.warpAffine(
                self.base_inv_ladder, M, (self.rw, self.rh), borderMode=cv2.BORDER_CONSTANT, borderValue=255
            )
        else:
            map_x = (self.grid_x - np.float32(self.global_dx)).astype(np.float32)
            map_y = (self.grid_y - self.dy_curve_float[None, :]).astype(np.float32)
            self.cached_warped_bg = cv2.remap(
                self.base_gray, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
            self.cached_warped_inv_ladder = cv2.remap(
                self.base_inv_ladder, map_x, map_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=255
            )

        self.cached_fault_curve = np.clip(
            np.round(self.base_fault_curve_float + self.dy_curve_float), 10, self.rh - 2
        ).astype(np.int32)

        return self.cached_warped_bg, self.cached_warped_inv_ladder, self.cached_fault_curve


# ==============================================================================
# DEEPLABCUT / YOLO / BIOMECHANICAL POSE CLASSIFIER
# ==============================================================================
# Depth thresholds are physical (mm), not pixels: a dip counts as a deep fall from 20 mm, etc. The older pixel values
# were tuned at about 10 px/cm (1 px per mm), so on a video with that scale nothing changes; on any other scale the
# depth in pixels is first converted with the video's own px/cm.
def dip_depth_mm(depth_px, px_per_cm):
    try:
        return float(depth_px) * 10.0 / max(0.01, float(px_per_cm))
    except (TypeError, ValueError):
        return float(depth_px)


class DLCAddonManager:
    def __init__(self, log_callback):
        self.log = log_callback
        self.dlc_available = False
        self.yolo_available = False
        self._check_ai_environment()

    def _check_ai_environment(self):
        try:
            self.dlc_available = importlib.util.find_spec("deeplabcut") is not None
        except Exception:
            self.dlc_available = False
        try:
            self.yolo_available = importlib.util.find_spec("ultralytics") is not None
        except Exception:
            self.yolo_available = False

    def export_training_dataset(self, pending_results, base_folder=None):
        if base_folder is None:
            base_folder = os.path.join(SAFE_BASE_DIR, "DLC_Tanitokepek_Export")
        os.makedirs(base_folder, exist_ok=True)
        crops_dir = os.path.join(base_folder, "1_Dinamikus_Eger_Kivagasok_Crop")
        full_dir = os.path.join(base_folder, "2_Teljes_Kamera_Kepkockak")
        os.makedirs(crops_dir, exist_ok=True)
        os.makedirs(full_dir, exist_ok=True)

        exported_count = 0
        manifest = []

        for res in pending_results:
            raw_id = str(res.get("safe_id") or res.get("animal_id") or "1")
            animal_id = "".join(c for c in raw_id if c.isalnum() or c in ("-", "_")) or "1"
            raw_vname = os.path.splitext(os.path.basename(str(res.get("video_name", "video"))))[0]
            video_name = "".join(c for c in raw_vname if c.isalnum() or c in ("-", "_")) or "video"

            for r in res["runs"]:
                run_num = int(r["run_num"])
                for d_idx, d in enumerate(r["dips"], start=1):
                    if not d.get("valid", True):
                        continue
                    frame = decode_frame_compressed(d["frame_buf"])
                    if frame is None:
                        continue
                    fh, fw = frame.shape[:2]
                    dx, dy = int(d["x"]), int(d["y"])

                    cx1, cy1 = max(0, dx - 180), max(0, dy - 160)
                    cx2, cy2 = min(fw, dx + 180), min(fh, dy + 100)
                    crop_img = frame[cy1:cy2, cx1:cx2]

                    base_fname = os.path.basename(f"egyed_{animal_id}_{video_name}_run{run_num}_dip{d_idx}_{d['sec']:.2f}s.jpg")
                    save_image_unicode(os.path.join(crops_dir, base_fname), crop_img)
                    save_image_unicode(os.path.join(full_dir, base_fname), frame)

                    manifest.append({
                        "file": base_fname,
                        "animal_id": animal_id,
                        "run": run_num,
                        "sec": round(d["sec"], 3),
                        "global_dip_xy": [dx, dy],
                        "crop_bbox_xyxy": [cx1, cy1, cx2, cy2],
                        "dlc_part": d.get("dlc_part", "UNCLASSIFIED"),
                        "dlc_code": d.get("dlc_code", "UNKNOWN")
                    })
                    exported_count += 1

        manifest_path = os.path.join(base_folder, "dlc_training_metadata.json")
        try:
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=4, ensure_ascii=False)
        except Exception as e:
            logger.debug("Failed writing dlc_training_metadata.json: %s", e)

        self.log(f"[Active Learning] {exported_count} training crops exported to: {os.path.abspath(base_folder)}")
        return exported_count

    def _parse_superanimal_keypoints_if_any(self, temp_dir, crop_records, tw, th):
        try:
            import glob
            import pandas as pd
            h5_files = glob.glob(os.path.join(temp_dir, "*.h5"))
            if not h5_files:
                return False

            df = pd.read_hdf(h5_files[0])
            scorer = df.columns.get_level_values(0)[0]
            bodyparts = df[scorer].columns.get_level_values(0).unique()

            for idx, (d, c_img, cx1, cy1) in enumerate(crop_records):
                if idx >= len(df):
                    break
                orig_h, orig_w = c_img.shape[:2]
                scale_x = orig_w / float(tw)
                scale_y = orig_h / float(th)

                local_dip_x = d["x"] - cx1
                local_dip_y = d["y"] - cy1

                best_part = None
                best_dist = 999999.0

                for bp in bodyparts:
                    try:
                        bx = float(df[scorer][bp]["x"].iloc[idx]) * scale_x
                        by = float(df[scorer][bp]["y"].iloc[idx]) * scale_y
                        prob = float(df[scorer][bp].get("likelihood", pd.Series([1.0] * len(df))).iloc[idx])
                        if prob < 0.25 or np.isnan(bx) or np.isnan(by):
                            continue
                        dist = float(np.hypot(bx - local_dip_x, by - local_dip_y))
                        if dist < best_dist:
                            best_dist = dist
                            best_part = bp.lower()
                    except Exception:
                        continue

                if best_part:
                    d["dlc_classified_by_nn"] = True
                    if any(k in best_part for k in ("nose", "snout", "head", "chin", "ear", "eye")):
                        d["dlc_part"] = f"ORR / FEJ ({best_part})"
                        d["dlc_code"] = "NOSE"
                        d["dlc_subcode"] = "NOSE"
                    elif any(k in best_part for k in ("paw", "knee", "ankle", "wrist", "elbow", "foot", "limb")):
                        d["dlc_part"] = f"MANCS / LÁB ({best_part})"
                        d["dlc_code"] = "PAW"
                        d["dlc_subcode"] = "HINDPAW" if any(k in best_part for k in ("hind", "back", "rear", "ankle", "knee")) else "FOREPAW"
                    elif any(k in best_part for k in ("tail", "hip", "back", "pelvis")):
                        d["dlc_part"] = f"FAROK ({best_part})"
                        d["dlc_code"] = "HIND_TAIL"
                        d["dlc_subcode"] = "HIND_TAIL"
                    else:
                        d["dlc_part"] = f"LÁB ({best_part})"
                        d["dlc_code"] = "PAW"
                        d["dlc_subcode"] = "FOREPAW"
            return True
        except Exception:
            return False

    def classify_dips_with_superanimal(self, pending_results):
        self.log("🧠 [Anatomical Classifier] Classifying dip events (Forelimb/Hindlimb vs. Snout vs. Tail)...")
        parsed_from_dlc = False

        if self.dlc_available:
            temp_dir = tempfile.mkdtemp(prefix="dlc_superanimal_crops_")
            try:
                import deeplabcut
                crop_records = []
                for res in pending_results:
                    for r in res["runs"]:
                        for d in r["dips"]:
                            frame = decode_frame_compressed(d["frame_buf"])
                            if frame is None:
                                continue
                            fh, fw = frame.shape[:2]
                            dx, dy = int(d["x"]), int(d["y"])
                            cx1, cy1 = max(0, dx - 180), max(0, dy - 160)
                            cx2, cy2 = min(fw, dx + 180), min(fh, dy + 100)
                            crop_records.append((d, frame[cy1:cy2, cx1:cx2], cx1, cy1))

                if crop_records:
                    temp_video = os.path.join(temp_dir, "dips_batch.mp4")
                    th, tw = 260, 360
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(temp_video, fourcc, 10.0, (tw, th))
                    for _, c_img, _, _ in crop_records:
                        writer.write(cv2.resize(c_img, (tw, th)))
                    writer.release()

                    deeplabcut.video_inference_superanimal(
                        [temp_video],
                        superanimal_name="superanimal_quadruped",
                        videotype=".mp4",
                        scale_list=[200, 300]
                    )
                    parsed_from_dlc = self._parse_superanimal_keypoints_if_any(temp_dir, crop_records, tw, th)
            except Exception as e:
                logger.debug("SuperAnimal inference exception: %s", e)
            finally:
                shutil.rmtree(temp_dir, ignore_errors=True)

        for res in pending_results:
            for r in res["runs"]:
                traj = r["trajectory"]
                for d in r["dips"]:
                    if parsed_from_dlc and d.get("dlc_classified_by_nn"):
                        continue

                    dx, dy, d_sec = d["x"], d["y"], d["sec"]
                    move_dir = float(d.get("move_dir", 1.0))
                    if "move_dir" not in d and len(traj) >= 2:
                        near_pts = [pt for pt in traj if abs(pt[2] - d_sec) <= 0.60]
                        if len(near_pts) >= 2 and abs(near_pts[-1][0] - near_pts[0][0]) > 35:
                            move_dir = 1.0 if (near_pts[-1][0] - near_pts[0][0]) > 0 else -1.0
                        else:
                            move_dir = 1.0 if (traj[-1][0] - traj[0][0]) >= 0 else -1.0

                    if "torso_left_x" in d and "torso_width" in d:
                        b_left = float(d["torso_left_x"])
                        b_w = max(24.0, float(d["torso_width"]))
                        if move_dir >= 0:
                            rel_pos_norm = (dx - b_left) / b_w
                        else:
                            rel_pos_norm = ((b_left + b_w) - dx) / b_w
                    elif "body_left_x" in d and "body_width" in d:
                        b_left = float(d["body_left_x"])
                        b_w = max(28.0, float(d["body_width"]))
                        if move_dir >= 0:
                            rel_pos_norm = (dx - b_left) / b_w
                        else:
                            rel_pos_norm = ((b_left + b_w) - dx) / b_w
                    else:
                        closest_pt = min(traj, key=lambda pt: abs(pt[2] - d_sec)) if traj else (dx, dy, d_sec)
                        cx_body = closest_pt[0]
                        rel_pos_norm = 0.5 + (move_dir * (dx - cx_body) / 90.0)

                    aspect_ratio = float(d.get("dip_aspect", 1.0))
                    dip_depth = float(d.get("dip_depth", 10.0))
                    skin_score = float(d.get("paw_skin_score", 0.0))
                    head_pitch_down = bool(d.get("head_pitch_down", False))

                    anat_obj = d.get("anatomy")
                    ox, oy = d.get("roi_offset", (0, 0))
                    part_label, part_code = self.classify_dip_with_anatomy(
                        dx - ox, dy - oy, anat_obj, rel_pos_norm, aspect_ratio, dip_depth, skin_score, head_pitch_down, move_dir,
                        px_per_cm=float(d.get("px_per_cm", 10.0))
                    )
                    d["dlc_part"] = part_label
                    d["dlc_code"] = part_code
                    d["dlc_subcode"] = self.resolve_limb_subtype(part_code, part_label)

    @staticmethod
    def resolve_limb_subtype(dlc_code, dlc_part=None, dlc_subcode=None):
        """
        Returns a language-independent canonical limb/bodypart subtype:
        'FOREPAW', 'HINDPAW', 'NOSE', or 'HIND_TAIL'.
        """
        if dlc_subcode in ("FOREPAW", "HINDPAW", "NOSE", "HIND_TAIL"):
            return dlc_subcode
        code_up = str(dlc_code or "").upper()
        if code_up == "NOSE":
            return "NOSE"
        if code_up == "HIND_TAIL":
            return "HIND_TAIL"
        part_up = str(dlc_part or "").upper()
        if any(tok in part_up for tok in ("HÁTSÓ", "HATSO", "HIND")):
            return "HINDPAW"
        if any(tok in part_up for tok in ("MELLSŐ", "MELLSO", "FORE")):
            return "FOREPAW"
        if any(tok in part_up for tok in ("ORR", "NOSE", "SNOUT")):
            return "NOSE"
        if any(tok in part_up for tok in ("FAROK", "TAIL")):
            return "HIND_TAIL"
        return "FOREPAW" if code_up == "PAW" else "UNKNOWN"

    @staticmethod
    def classify_dip_with_anatomy(
        dip_x, dip_y, anatomy, rel_pos_norm, aspect_ratio, dip_depth, skin_score=0.0, head_pitch_down=False, move_dir=1.0,
        px_per_cm=10.0
    ):
        """
        High-precision anatomical dip classifier using 2D Euclidean proximity to actual keypoints.
        Combines deep keypoint locations (nose_pt, fore_paw_pt, hind_paw_pt, tail_base)
        with head tilt and pink paw skin chromaticity to prevent bodypart misclassification.
        """
        dip_depth = dip_depth_mm(dip_depth, px_per_cm)  # thresholds below are in mm
        if anatomy is not None:
            nose_pt = anatomy.get("nose_pt")
            fore_paw_pt = anatomy.get("fore_paw_pt")
            hind_paw_pt = anatomy.get("hind_paw_pt")
            shoulder_pt = anatomy.get("shoulder_pt")
            hip_pt = anatomy.get("hip_pt")
            tail_base = anatomy.get("tail_base")

            # 1. Proximity to Nose / Snout
            if nose_pt is not None:
                dx_nose = abs(dip_x - nose_pt[0])
                dy_nose = abs(dip_y - nose_pt[1])
                # Direct proximity to snout or pitched-down anterior exploration
                if (dx_nose <= 22 and dy_nose <= 35) or (dx_nose <= 32 and (head_pitch_down or rel_pos_norm >= 0.78)):
                    return "ORR (Exploráció)", "NOSE"

            # 2. Tail check (posterior to tail base)
            is_deep_pink_hindlimb = (
                dip_depth >= 18.0 and (skin_score >= 10.5 or aspect_ratio <= 0.85)
            )
            if tail_base is not None and not is_deep_pink_hindlimb:
                is_behind_tail = (tail_base[0] - dip_x) * move_dir >= -6
                if is_behind_tail and abs(dip_x - tail_base[0]) <= 28 and rel_pos_norm <= 0.22:
                    return "FAROK (Billenés)", "HIND_TAIL"

            # 3. Forelimb Proximity
            d_fore = 9999.0
            if fore_paw_pt is not None:
                dx_fp = abs(dip_x - fore_paw_pt[0])
                dy_fp = abs(dip_y - fore_paw_pt[1])
                d_fore = dx_fp + 0.4 * dy_fp
            elif shoulder_pt is not None:
                d_fore = abs(dip_x - shoulder_pt[0]) + 10.0

            # 4. Hindlimb Proximity
            d_hind = 9999.0
            if hind_paw_pt is not None:
                dx_hp = abs(dip_x - hind_paw_pt[0])
                dy_hp = abs(dip_y - hind_paw_pt[1])
                d_hind = dx_hp + 0.4 * dy_hp
            elif hip_pt is not None:
                d_hind = abs(dip_x - hip_pt[0]) + 10.0

            # Disambiguate Forelimb vs Hindlimb based on true anatomical proximity
            if d_fore < d_hind and d_fore <= 48:
                if rel_pos_norm >= 0.38:
                    return "MELLSŐ LÁB (Lábhiba)", "PAW"
            elif d_hind < d_fore and d_hind <= 48:
                if rel_pos_norm <= 0.65:
                    return "HÁTSÓ LÁB (Lábhiba)", "PAW"

        # Fallback to feature-based classifier
        return DLCAddonManager.classify_dip_features(
            rel_pos_norm, aspect_ratio, dip_depth, skin_score, head_pitch_down, px_per_cm=10.0  # dip_depth is mm already
        )

    @staticmethod
    def classify_dip_features(rel_pos_norm, aspect_ratio, dip_depth, skin_score=0.0, head_pitch_down=False, px_per_cm=10.0):
        """
        Robust anatomical classification:
        - 0.00 .. 0.15: Tail / Rump (FAROK)
        - 0.15 .. 0.50: Hindlimb Foot Fault (HÁTSÓ LÁB)
        - 0.50 .. 0.85: Forelimb Foot Fault (MELLSŐ LÁB)
        - 0.85 .. 1.00: Snout / Nose Exploration (ORR)
        """
        dip_depth = dip_depth_mm(dip_depth, px_per_cm)  # thresholds below are in mm
        # 1. Extreme anterior: Snout / Nose Exploration
        if rel_pos_norm >= 0.85:
            return "ORR (Exploráció)", "NOSE"

        # Transition zone: 0.80 - 0.85 (Forepaw vs. Snout)
        if rel_pos_norm >= 0.80:
            if head_pitch_down and dip_depth < 16.0 and skin_score < 10.0:
                return "ORR (Exploráció)", "NOSE"
            return "MELLSŐ LÁB (Lábhiba)", "PAW"

        # 2. Posterior Tail / Rump Zone
        is_deep_pink_hindlimb = (
            dip_depth >= 18.0 and (skin_score >= 10.5 or aspect_ratio <= 0.85)
        )
        if not is_deep_pink_hindlimb and (
            rel_pos_norm < 0.18 or (rel_pos_norm < 0.24 and aspect_ratio > 1.6 and dip_depth < 14.0)
        ):
            return "FAROK (Billenés)", "HIND_TAIL"

        # 3. Hindlimb vs. Forelimb Foot-Fault Zone
        if rel_pos_norm < 0.50:
            return "HÁTSÓ LÁB (Lábhiba)", "PAW"
        return "MELLSŐ LÁB (Lábhiba)", "PAW"

    def harvest_training_samples(self, app_ref, video_paths=None, max_samples_per_video=45, progress_cb=None, stop_event=None):
        """
        Extracted high-confidence rodent candidate frames with anatomy and bounding boxes from videos.
        Uses fast cap.grab() frame stepping for sub-second scanning speed.
        """
        if video_paths is None:
            video_paths = [v["path"] for v in getattr(app_ref, "video_data", []) if os.path.exists(v.get("path", ""))]
        if not video_paths:
            self.log("⚠ [Rodent AI Trainer] No loaded videos.")
            return []

        harvested = []
        sample_count = 0

        for v_idx, v_path in enumerate(video_paths):
            if stop_event and stop_event.is_set():
                break
            
            cap = open_video_accelerated(v_path, use_hw=False, log_cb=self.log)
            if not cap or not cap.isOpened():
                continue

            auto_res = app_ref.auto_engine.auto_calibrate_from_video(cap, num_bg_samples=24)
            rx, ry, rw, rh = auto_res["rx"], auto_res["ry"], auto_res["rw"], auto_res["rh"]
            lg_x, rg_x = auto_res.get("left_gate_x", 120), auto_res.get("right_gate_x", rw - 120)
            dark_t = auto_res["calib_dark_thresh"]
            diff_t = auto_res["calib_diff_thresh"]
            ladder_t = auto_res["calib_ladder_thresh"]
            fault_y_local = int(rh * (auto_res["calib_fault_Ratio"] / 100.0))

            base_gray = auto_res.get("roi_bg")
            if base_gray is None:
                base_gray = app_ref._compute_clean_background(cap, rx, ry, rw, rh, num_samples=24)
            if base_gray is None:
                cap.release()
                continue
            inv_ladder = cv2.bitwise_not(app_ref._create_ladder_mask(base_gray, ladder_t, fault_y_local=fault_y_local))
            
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 300
            fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
            step = max(3, total_f // max(30, max_samples_per_video * 2))
            f_idx = 0
            collected = 0
            fc = np.full(rw, fault_y_local, dtype=np.int32)

            while cap.isOpened() and collected < max_samples_per_video:
                if stop_event and stop_event.is_set():
                    break
                if f_idx % step == 0:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    crop = frame[ry:ry + rh, rx:rx + rw]
                    det, mask, bbox, _ = app_ref._detect_mouse_on_crop(
                        crop, base_gray, inv_ladder, rw, rh, dark_t, diff_t,
                        fault_y_local=fault_y_local, return_skin=True, use_yolo=False
                    )
                    if det and bbox is not None and mask is not None:
                        bx, by, bw, bh = bbox
                        area = int(cv2.countNonZero(mask))
                        aspect = bw / float(max(1, bh))
                        cx = bx + bw * 0.5

                        # --- SMART RODENT SANITY FILTERS ---
                        # 1. Strictly exclude start & goal box wall touches
                        if bx < 35 or (bx + bw) > (rw - 35) or cx < (lg_x + 10) or cx > (rg_x - 10):
                            f_idx += 1
                            continue

                        # 2. Reject human hands & arms reaching from ceiling (top of frame)
                        if by <= 12 and bh > 140:
                            f_idx += 1
                            continue
                        if bh > 165 or by + bh >= rh - 2:
                            f_idx += 1
                            continue

                        # 3. Horizontal rodent elongation check
                        if aspect < 1.15 or aspect > 6.2:
                            f_idx += 1
                            continue

                        # 4. Realistic rodent dimensions & mass
                        if bw < 45 or bw > 750 or bh < 22 or area < 2800 or area > 42000:
                            f_idx += 1
                            continue

                        # Sharpness & Quality Check (Laplacian variance on rodent ROI)
                        gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                        mouse_roi = gray_crop[by:by + bh, bx:bx + bw]
                        lap_var = float(cv2.Laplacian(mouse_roi, cv2.CV_64F).var()) if mouse_roi.size > 0 else 0.0

                        # Pre-exclude marginal or blurred frames by default
                        is_marginal = (lap_var < 16.0) or (aspect < 1.35) or (area < 4500)
                        quality_score = int(np.clip(35.0 + lap_var * 0.4 + (aspect / 4.0) * 30.0, 10, 99))

                        anatomy = app_ref._extract_rodent_anatomy(mask, fc, bbox, move_dir=1.0, crop=crop)
                        sample = {
                            "uid": f"sample_{sample_count}",
                            "crop_buf": encode_frame_compressed(crop, quality=95),  # <-- Tömörített JPEG RAM-puffer!
                            "mask_buf": encode_mask_compressed(mask),               # <-- Tömörített PNG maszk!
                            "bbox": bbox,
                            "area": area,
                            "fault_y_local": fault_y_local,
                            "anatomy": anatomy,
                            "v_idx": v_idx,
                            "v_path": v_path,
                            "video_name": os.path.basename(v_path),
                            "f_idx": f_idx,
                            "sec": float(f_idx / fps),
                            "aspect": aspect,
                            "quality": quality_score,
                            "excluded": bool(is_marginal),
                            "ai_pred_bbox": None,
                        }
                        harvested.append(sample)
                        sample_count += 1
                        collected += 1
                        if progress_cb:
                            progress_cb(sample, sample_count)
                else:
                    if not cap.grab():
                        break
                f_idx += 1
            cap.release()

        return harvested

    def _run_yolo_training_pipeline(
        self,
        app_ref,
        samples,
        *,
        trainer_tag,
        dataset_prefix,
        yaml_filename,
        yaml_extra_lines,
        base_weight_candidates,
        missing_weights_msg,
        run_name,
        target_weight_name,
        success_status_msg,
        sample_writer_fn,
        epoch_status_fn,
        pre_train_hook=None,
        epochs=10,
        imgsz=256,
        progress_cb=None,
        stop_event=None,
    ):
        """
        Shared PyInstaller-safe & Unicode-safe in-process Ultralytics YOLO training pipeline.
        Consolidates dataset directory management, offline configuration, callbacks, weight
        persistence, and memory cleanup for both object detection and 9-keypoint pose trainers.
        """
        active = [s for s in samples if not s.get("excluded", False)]
        omitted_count = len(samples) - len(active)
        self.log(
            f"🧠 [{trainer_tag}] Dataset summary: {len(active)} active rodent samples. "
            f"{omitted_count} excluded samples completely omitted from training."
        )
        if pre_train_hook is not None:
            pre_train_hook(active)

        if len(active) < 6:
            self.log(f"⚠ [{trainer_tag}] Need at least 6 active samples (have {len(active)} active, {omitted_count} excluded).")
            if progress_cb:
                progress_cb(0.0, f"Hiba: Legalább 6 aktív minta szükséges a betanításhoz! (Jelenleg {len(active)} aktív, {omitted_count} kizárva)")
            return None

        _get_torch()
        _allowlist_ultralytics_torch_globals()
        ensure_safe_torchvision_nms()
        ensure_ultralytics_font()
        try:
            from ultralytics import settings
            settings.update({"sync": False, "offline": True})
        except Exception as e:
            logger.debug("Ultralytics settings update exception: %s", e)
        from ultralytics import YOLO

        train_device = get_optimal_compute_device()["device"]

        dataset_dir = tempfile.mkdtemp(prefix=dataset_prefix)
        model = None
        training_succeeded = False
        try:
            img_tr = os.path.join(dataset_dir, "images", "train")
            img_va = os.path.join(dataset_dir, "images", "val")
            lbl_tr = os.path.join(dataset_dir, "labels", "train")
            lbl_va = os.path.join(dataset_dir, "labels", "val")
            for d_p in (img_tr, img_va, lbl_tr, lbl_va):
                os.makedirs(d_p, exist_ok=True)

            for idx, s in enumerate(active):
                if stop_event and stop_event.is_set():
                    return None
                crop, _ = unpack_sample_images(s)
                if crop is None or crop.ndim < 2:
                    continue
                bx, by, bw, bh = s["bbox"]
                rh, rw = crop.shape[:2]
                if rw <= 0 or rh <= 0:
                    continue

                is_val = (idx % 5 == 0) or (idx == len(active) - 1 and idx < 5)
                tgt_img = img_va if is_val else img_tr
                tgt_lbl = lbl_va if is_val else lbl_tr
                sample_writer_fn(idx, s, crop, (bx, by, bw, bh), (rw, rh), tgt_img, tgt_lbl)

            safe_ds_path = Path(dataset_dir).resolve().as_posix()
            yaml_path = os.path.join(dataset_dir, yaml_filename)
            yaml_lines = [
                f"path: '{safe_ds_path}'",
                "train: images/train",
                "val: images/val",
                *yaml_extra_lines,
                "names:",
                "  0: rodent",
            ]
            with open(yaml_path, "w", encoding="utf-8") as yf:
                yf.write("\n".join(yaml_lines) + "\n")

            base_pt = None
            for cand_name in base_weight_candidates:
                safe_cand = os.path.join(SAFE_BASE_DIR, cand_name)
                res_cand = get_resource_path(cand_name)
                ordered_cands = (safe_cand, res_cand)
                if os.path.exists(safe_cand) and os.path.exists(res_cand):
                    try:
                        if os.path.getmtime(res_cand) > os.path.getmtime(safe_cand):
                            ordered_cands = (res_cand, safe_cand)
                    except OSError:
                        pass
                for cand_path in ordered_cands:
                    if os.path.exists(cand_path):
                        base_pt = cand_path
                        break
                if base_pt:
                    break

            if not base_pt:
                self.log(f"❌ [{trainer_tag}] {missing_weights_msg}")
                if progress_cb:
                    progress_cb(0.0, missing_weights_msg)
                return None

            runs_dir = os.path.join(dataset_dir, "runs")
            tot_ep = max(1, int(epochs))

            if progress_cb:
                progress_cb(5.0, f"Tréning indítása: {len(active)} aktív minta, {tot_ep} korszak ({train_device.upper()})...")

            def _on_train_batch_end(trainer):
                if stop_event and stop_event.is_set():
                    trainer.stop = True

            def _on_train_epoch_end(trainer):
                if stop_event and stop_event.is_set():
                    trainer.stop = True
                    return
                curr_ep = int(getattr(trainer, "epoch", 0)) + 1
                pct = min(95.0, 5.0 + 90.0 * (curr_ep / float(tot_ep)))
                if progress_cb:
                    progress_cb(pct, epoch_status_fn(trainer, curr_ep, tot_ep, train_device))

            model = YOLO(base_pt)
            model.add_callback("on_train_batch_end", _on_train_batch_end)
            model.add_callback("on_train_epoch_end", _on_train_epoch_end)
            model.train(
                data=yaml_path,
                epochs=tot_ep,
                imgsz=int(imgsz),
                batch=min(16, max(2, len(active))),
                device=train_device,
                project=runs_dir,
                name=run_name,
                exist_ok=True,
                fliplr=0.0,
                amp=False,
                verbose=False,
                plots=False,
                workers=0,
            )

            if stop_event and stop_event.is_set():
                return None

            best_pt = os.path.join(runs_dir, run_name, "weights", "best.pt")
            if not os.path.exists(best_pt):
                best_pt = os.path.join(runs_dir, run_name, "weights", "last.pt")

            if os.path.exists(best_pt):
                target_pt = os.path.join(SAFE_BASE_DIR, target_weight_name)
                shutil.copy2(best_pt, target_pt)
                training_succeeded = True
                try:
                    local_pt = get_resource_path(target_weight_name)
                    if os.path.abspath(local_pt) != os.path.abspath(target_pt) and os.access(os.path.dirname(local_pt), os.W_OK):
                        shutil.copy2(best_pt, local_pt)
                except Exception as e:
                    logger.debug("Local %s copy error: %s", target_weight_name, e)

                self.log(f"✅ [{trainer_tag}] Custom model saved: {target_pt}")
                if hasattr(app_ref, "hybrid_locator"):
                    with app_ref.hybrid_locator.yolo_lock:
                        app_ref.hybrid_locator._init_yolo()
                    if hasattr(app_ref, "_refresh_kpi_summary"):
                        app_ref.root.after(0, app_ref._refresh_kpi_summary)
                if progress_cb:
                    progress_cb(100.0, success_status_msg)
                return target_pt
            else:
                if progress_cb:
                    progress_cb(0.0, "❌ Hiba: A betanított súlyfájl nem jött létre.")
                return None
        except Exception as exc:
            self.log(f"❌ [{trainer_tag}] Training error: {exc}")
            if progress_cb:
                progress_cb(0.0, f"Hiba a tréning során: {exc}")
            return None
        finally:
            model = None
            gc.collect()
            if training_succeeded:
                shutil.rmtree(dataset_dir, ignore_errors=True)
            else:
                logger.debug("Preserving dataset_dir for diagnostics: %s", dataset_dir)

    def train_rodent_detector_from_samples(self, app_ref, samples, epochs=10, imgsz=256, progress_cb=None, stop_event=None):
        """
        Fine-tunes YOLOv8n detector strictly from active, validated rodent samples.
        Any sample with s['excluded'] == True is completely omitted from the training set.
        Generates both wide-context ladder images and high-resolution rodent-centered crops.
        """
        def _write_detector_sample(idx, _s, crop, bbox_tuple, dims_tuple, tgt_img, tgt_lbl):
            bx, by, bw, bh = bbox_tuple
            rw, rh = dims_tuple
            # 1. Full Ladder Crop (wide spatial context)
            cx_n = np.clip((bx + bw * 0.5) / float(rw), 0.01, 0.99)
            cy_n = np.clip((by + bh * 0.5) / float(rh), 0.01, 0.99)
            bw_n = np.clip(bw / float(rw), 0.02, 0.98)
            bh_n = np.clip(bh / float(rh), 0.02, 0.98)

            stem_full = f"rodent_f_{idx:04d}"
            save_image_unicode(os.path.join(tgt_img, f"{stem_full}.jpg"), crop)
            with open(os.path.join(tgt_lbl, f"{stem_full}.txt"), "w", encoding="utf-8") as lf:
                lf.write(f"0 {cx_n:.6f} {cy_n:.6f} {bw_n:.6f} {bh_n:.6f}\n")

            # 2. Rodent-Centric Context Crop (high-resolution fur, paws, snout features)
            pad_w = int(max(60, bw * 0.40))
            pad_h = int(max(30, bh * 0.40))
            c_x1 = max(0, bx - pad_w)
            c_y1 = max(0, by - pad_h)
            c_x2 = min(rw, bx + bw + pad_w)
            c_y2 = min(rh, by + bh + pad_h)

            ctx_crop = crop[c_y1:c_y2, c_x1:c_x2]
            ch, cw = ctx_crop.shape[:2]
            if ch >= 20 and cw >= 30:
                rel_bx = bx - c_x1
                rel_by = by - c_y1
                rel_cx_n = np.clip((rel_bx + bw * 0.5) / float(cw), 0.01, 0.99)
                rel_cy_n = np.clip((rel_by + bh * 0.5) / float(ch), 0.01, 0.99)
                rel_bw_n = np.clip(bw / float(cw), 0.02, 0.98)
                rel_bh_n = np.clip(bh / float(ch), 0.02, 0.98)

                stem_ctx = f"rodent_c_{idx:04d}"
                save_image_unicode(os.path.join(tgt_img, f"{stem_ctx}.jpg"), ctx_crop)
                with open(os.path.join(tgt_lbl, f"{stem_ctx}.txt"), "w", encoding="utf-8") as lf:
                    lf.write(f"0 {rel_cx_n:.6f} {rel_cy_n:.6f} {rel_bw_n:.6f} {rel_bh_n:.6f}\n")

        return self._run_yolo_training_pipeline(
            app_ref,
            samples,
            trainer_tag="Rodent AI Trainer",
            dataset_prefix="rodent_yolo_ds_",
            yaml_filename="rodent.yaml",
            yaml_extra_lines=[],
            base_weight_candidates=("yolov8n.pt", "rodent_detector.pt"),
            missing_weights_msg="❌ Hiba: Az alapmodell súlyfájl (yolov8n.pt / rodent_detector.pt) nem található helyileg!",
            run_name="rodent_run",
            target_weight_name="rodent_detector.pt",
            success_status_msg="✅ Betanítás sikeres! Modell mentve: rodent_detector.pt",
            sample_writer_fn=_write_detector_sample,
            epoch_status_fn=lambda _tr, curr_ep, tot_ep, dev: f"Korszak {curr_ep}/{tot_ep}: Betanítás folyamatban ({dev.upper()})...",
            epochs=epochs,
            imgsz=imgsz,
            progress_cb=progress_cb,
            stop_event=stop_event,
        )

    def train_rodent_pose_from_samples(self, app_ref, samples, epochs=12, imgsz=256, progress_cb=None, stop_event=None):
        """
        PyInstaller-safe & Unicode-safe 9-keypoint Rodent Pose AI trainer (mouse_pose_ai.pt).
        Runs in-process on the background worker thread using Ultralytics callbacks
        (eliminates sys.executable fork-bombs in frozen .exe / .app builds).
        """
        kpt_order = [
            "nose_pt", "head_pt", "shoulder_pt", "fore_paw_pt",
            "spine_mid", "hip_pt", "hind_paw_pt", "tail_base", "tail_tip"
        ]

        def _log_manual_points(active_samples):
            manual_pts_count = sum(
                sum(1 for k in ["fore_paw_pt", "hind_paw_pt", "nose_pt", "tail_base"] if (s.get("anatomy") or {}).get(f"{k}_manual"))
                for s in active_samples
            )
            if manual_pts_count > 0:
                self.log(f"🎯 [Paw AI Trainer] {manual_pts_count} db kézzel bejelölt mancs/testrész kulcspont szerepel a tanítóhalmazban!")

        def _write_pose_sample(idx, s, crop, bbox_tuple, dims_tuple, tgt_img, tgt_lbl):
            bx, by, bw, bh = bbox_tuple
            rw, rh = dims_tuple
            anat = s.get("anatomy") or {}

            kpts_coords = {}
            for k_name in kpt_order:
                pt = anat.get(k_name)
                if pt is not None:
                    kpts_coords[k_name] = (float(pt[0]), float(pt[1]))
                elif k_name == "nose_pt":
                    kpts_coords[k_name] = (float(bx + bw), float(by + bh * 0.6))
                elif k_name == "head_pt":
                    kpts_coords[k_name] = (float(bx + bw * 0.85), float(by + bh * 0.5))
                elif k_name == "shoulder_pt":
                    kpts_coords[k_name] = (float(bx + bw * 0.65), float(by + bh * 0.5))
                elif k_name == "fore_paw_pt":
                    kpts_coords[k_name] = (float(bx + bw * 0.60), float(by + bh * 0.9))
                elif k_name == "spine_mid":
                    kpts_coords[k_name] = (float(bx + bw * 0.48), float(by + bh * 0.45))
                elif k_name == "hip_pt":
                    kpts_coords[k_name] = (float(bx + bw * 0.25), float(by + bh * 0.5))
                elif k_name == "hind_paw_pt":
                    kpts_coords[k_name] = (float(bx + bw * 0.22), float(by + bh * 0.9))
                elif k_name == "tail_base":
                    kpts_coords[k_name] = (float(bx + bw * 0.05), float(by + bh * 0.5))
                else:
                    kpts_coords[k_name] = (float(max(0, bx - 15)), float(by + bh * 0.5))

            # 1. Teljes létra-kivágás (tág térbeli kontextus)
            cx_n = np.clip((bx + bw * 0.5) / float(rw), 0.01, 0.99)
            cy_n = np.clip((by + bh * 0.5) / float(rh), 0.01, 0.99)
            bw_n = np.clip(bw / float(rw), 0.02, 0.98)
            bh_n = np.clip(bh / float(rh), 0.02, 0.98)

            lbl_parts_full = [f"0 {cx_n:.6f} {cy_n:.6f} {bw_n:.6f} {bh_n:.6f}"]
            for k_name in kpt_order:
                kx, ky = kpts_coords[k_name]
                kx_n = np.clip(kx / float(rw), 0.001, 0.999)
                ky_n = np.clip(ky / float(rh), 0.001, 0.999)
                v_flag = 2 if (anat.get(k_name) is not None) else 0
                lbl_parts_full.append(f"{kx_n:.6f} {ky_n:.6f} {v_flag}")
            lbl_line_full = " ".join(lbl_parts_full) + "\n"

            stem_full = f"pose_f_{idx:04d}"
            save_image_unicode(os.path.join(tgt_img, f"{stem_full}.jpg"), crop)
            with open(os.path.join(tgt_lbl, f"{stem_full}.txt"), "w", encoding="utf-8") as lf:
                lf.write(lbl_line_full)

            # 2. Egérre és mancsokra fókuszált nagyfelbontású kivágás
            pad_w = int(max(40, bw * 0.35))
            pad_h_top = int(max(20, bh * 0.25))
            pad_h_bot = int(max(30, bh * 0.45))
            c_x1 = max(0, bx - pad_w)
            c_y1 = max(0, by - pad_h_top)
            c_x2 = min(rw, bx + bw + pad_w)
            c_y2 = min(rh, by + bh + pad_h_bot)

            ctx_crop = crop[c_y1:c_y2, c_x1:c_x2]
            ch, cw = ctx_crop.shape[:2]
            if ch >= 30 and cw >= 40:
                rel_bx = bx - c_x1
                rel_by = by - c_y1
                rel_cx_n = np.clip((rel_bx + bw * 0.5) / float(cw), 0.01, 0.99)
                rel_cy_n = np.clip((rel_by + bh * 0.5) / float(ch), 0.01, 0.99)
                rel_bw_n = np.clip(bw / float(cw), 0.02, 0.98)
                rel_bh_n = np.clip(bh / float(ch), 0.02, 0.98)

                lbl_parts_ctx = [f"0 {rel_cx_n:.6f} {rel_cy_n:.6f} {rel_bw_n:.6f} {rel_bh_n:.6f}"]
                for k_name in kpt_order:
                    kx, ky = kpts_coords[k_name]
                    rel_kx = np.clip((kx - c_x1) / float(cw), 0.001, 0.999)
                    rel_ky = np.clip((ky - c_y1) / float(ch), 0.001, 0.999)
                    v_flag = 2 if (anat.get(k_name) is not None) else 0
                    lbl_parts_ctx.append(f"{rel_kx:.6f} {rel_ky:.6f} {v_flag}")
                lbl_line_ctx = " ".join(lbl_parts_ctx) + "\n"

                stem_ctx = f"pose_c_{idx:04d}"
                save_image_unicode(os.path.join(tgt_img, f"{stem_ctx}.jpg"), ctx_crop)
                with open(os.path.join(tgt_lbl, f"{stem_ctx}.txt"), "w", encoding="utf-8") as lf:
                    lf.write(lbl_line_ctx)

        def _pose_epoch_status(trainer, curr_ep, tot_ep, train_device):
            loss_str = ""
            try:
                tloss = getattr(trainer, "tloss", None)
                if tloss is not None:
                    vals = tloss.detach().cpu().numpy().flatten()
                    if len(vals) >= 2:
                        loss_str = f" | BoxLoss: {vals[0]:.3f}, PoseLoss: {vals[1]:.3f}"
            except Exception as e:
                logger.debug("tloss parse error: %s", e)
            return f"Korszak {curr_ep}/{tot_ep}: 9-pontos Paw Pose tréning ({train_device.upper()}){loss_str}"

        return self._run_yolo_training_pipeline(
            app_ref,
            samples,
            trainer_tag="Paw AI Trainer",
            dataset_prefix="mouse_pose_ds_",
            yaml_filename="mouse_pose.yaml",
            yaml_extra_lines=["kpt_shape: [9, 3]", "flip_idx: [0, 1, 2, 3, 4, 5, 6, 7, 8]"],
            base_weight_candidates=("mouse_pose_ai.pt", "yolov8n-pose.pt"),
            missing_weights_msg="❌ Hiba: Az alapmodell súlyfájl (mouse_pose_ai.pt / yolov8n-pose.pt) nem található helyileg!",
            run_name="mouse_pose_run",
            target_weight_name="mouse_pose_ai.pt",
            success_status_msg="✅ Betanítás sikeres! Modell mentve: mouse_pose_ai.pt (Mancs & Tartás specializáció)",
            sample_writer_fn=_write_pose_sample,
            epoch_status_fn=_pose_epoch_status,
            pre_train_hook=_log_manual_points,
            epochs=epochs,
            imgsz=imgsz,
            progress_cb=progress_cb,
            stop_event=stop_event,
        )

    def test_model_on_samples(self, model_path, samples):
        """
        Runs post-training verification strictly on active (non-excluded) preview samples.
        Any sample marked as excluded is explicitly skipped and has its ai_pred_bbox & ai_pred_pose wiped.
        Extracts both bounding boxes and 9 anatomical keypoints (Forepaw and Hindpaw).
        """
        for s in samples:
            if s.get("excluded", False):
                s["ai_pred_bbox"] = None
                s["ai_pred_pose"] = None

        if not os.path.exists(model_path):
            return 0, 0
        try:
            _get_torch()
            _allowlist_ultralytics_torch_globals()
            ensure_ultralytics_font()
            from ultralytics import YOLO
            model = YOLO(model_path)
            is_pose = ("pose" in model_path.lower()) or getattr(model, "task", "") == "pose"
            kpt_order = [
                "nose_pt", "head_pt", "shoulder_pt", "fore_paw_pt",
                "spine_mid", "hip_pt", "hind_paw_pt", "tail_base", "tail_tip"
            ]
            detected_count = 0
            active_count = 0
            for s in samples:
                # STRICT EXCLUSION ENFORCEMENT:
                if s.get("excluded", False):
                    s["ai_pred_bbox"] = None
                    s["ai_pred_pose"] = None
                    continue

                active_count += 1
                crop, _ = unpack_sample_images(s)
                if crop is None:
                    s["ai_pred_bbox"] = None
                    s["ai_pred_pose"] = None
                    continue

                res = model.predict(crop, imgsz=256, conf=0.18, verbose=False)
                if res and len(res) > 0 and len(res[0].boxes) > 0:
                    box = res[0].boxes[0]
                    xyxy = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0].cpu().numpy())
                    x1, y1, x2, y2 = int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])
                    s["ai_pred_bbox"] = (x1, y1, max(1, x2 - x1), max(1, y2 - y1), conf)
                    detected_count += 1

                    # Extract Keypoints for Pose Model:
                    if is_pose and getattr(res[0], "keypoints", None) is not None and res[0].keypoints.xy is not None and len(res[0].keypoints.xy) > 0:
                        kpts_xy = res[0].keypoints.xy[0].cpu().numpy()
                        kpts_conf = (
                            res[0].keypoints.conf[0].cpu().numpy()
                            if getattr(res[0].keypoints, "conf", None) is not None
                            else np.ones(len(kpts_xy), dtype=np.float32)
                        )
                        parsed_pose = {}
                        for k_idx, k_name in enumerate(kpt_order):
                            if k_idx < len(kpts_xy):
                                kx, ky = float(kpts_xy[k_idx][0]), float(kpts_xy[k_idx][1])
                                kc = float(kpts_conf[k_idx]) if k_idx < len(kpts_conf) else 1.0
                                if kx > 1.0 and ky > 1.0:
                                    parsed_pose[k_name] = (int(round(kx)), int(round(ky)))
                                    parsed_pose[k_name + "_conf"] = kc
                        s["ai_pred_pose"] = parsed_pose
                    else:
                        s["ai_pred_pose"] = None
                else:
                    s["ai_pred_bbox"] = None
                    s["ai_pred_pose"] = None
            return detected_count, active_count
        except Exception as exc:
            self.log(f"⚠ [Rodent AI] Prediction error: {exc}")
            return 0, 0



# ==============================================================================
# ANALYSIS SESSION (HEADLESS) — the GUI lives in MouseTrackerGUI.py
# ==============================================================================
class PerVideoIDTrackerApp:
    """The analysis session: video queue, run settings, parallel processing and export.

    It needs no display and no tkinter. The settings are plain ``var_*`` objects with ``get`` / ``set``
    (``HeadlessVar``) and everything shown to a person goes through the UI hooks below, so the batch scripts
    and the MouseKinetics Studio backend use this class directly. ``MouseTrackerGUI.PerVideoIDTrackerGUI``
    subclasses it and adds the Tk window.
    """

    # Display label -> hotpad_engine latency mode ("removal" | "reaction")
    _HOTPAD_LATENCY_LABELS = ("Első nociceptív reakció", "Kivétel (asszisztens)", "Kivétel előtti reakció")
    _HOTPAD_LATENCY_MODES = ("first_nociceptive", "removal", "reaction")
    def __init__(self, root=None):
        self.root = root
        self.lang = "hu"
        self._init_window()

        self.output_base_dir = SAFE_BASE_DIR
        self.video_data = []
        self._progress_lock = threading.Lock()
        self.is_running = False
        self.completed_videos = 0
        self.pending_results = []
        self._pending_overhead_results = []
        self._uid_counter = 0
        self._inline_id_entry = None
        self._inline_id_uid = None

        self.calib_dark_thresh = 135
        self.calib_diff_thresh = 24
        self.calib_ladder_thresh = 132
        self.calib_fault_Ratio = 72
        self.saved_geometry = None

        self.var_auto_calib = self._bool_var(True)
        self.var_per_video_calib = self._bool_var(False)
        self.var_moving_camera = self._bool_var(False)
        self.var_ladder_model_path = self._str_var("")
        self.var_hotpad_mode = self._bool_var(False)
        self.var_hotpad_cutoff = self._str_var("30.0")
        self.var_hotpad_latency_mode = self._str_var(self._HOTPAD_LATENCY_LABELS[0])
        self.var_hotpad_use_dlc = self._bool_var(True)
        self.var_hotpad_audit_video = self._bool_var(True)
        self.var_yolo_fusion = self._bool_var(True)

        def _on_moving_cam_trace(*_args):
            if self.var_moving_camera.get() and self.var_hotpad_mode.get():
                self.var_hotpad_mode.set(False)
            self._sync_mode_buttons()
            if hasattr(self, "kpi_vars"):
                self._refresh_kpi_cards()

        def _on_hotpad_mode_trace(*_args):
            if self.var_hotpad_mode.get() and self.var_moving_camera.get():
                self.var_moving_camera.set(False)
            self._sync_mode_buttons()
            if hasattr(self, "kpi_vars"):
                self._refresh_kpi_cards()

        self.var_moving_camera.trace_add("write", _on_moving_cam_trace)
        self.var_hotpad_mode.trace_add("write", _on_hotpad_mode_trace)
        self.var_bidirectional = self._bool_var(False)
        self.var_lock_lr_direction = self._bool_var(True)
        self.var_protocol_runs = self._str_var("3")
        self.var_enable_review = self._bool_var(True)
        self.var_enable_zones = self._bool_var(True)
        self.var_enable_kinematics = self._bool_var(True)

        # Multi-tiered hardware acceleration detection (Apple Silicon Metal / NVIDIA CUDA / OpenCL)
        hw = get_optimal_compute_device()
        self.gpu_device_name = hw["name"]
        self.gpu_available = hw["has_gpu"]

        self.var_use_gpu = self._bool_var(self.gpu_available)
        self.var_use_kalman = self._bool_var(True)
        self.var_dlc_superanimal = self._bool_var(True)
        self.var_dlc_export_train = self._bool_var(False)

        self.var_threads = self._str_var("4")
        self.var_stride = self._str_var("1")
        self.var_cooldown = self._str_var("0.50")
        self.var_min_dist = self._str_var("30")
        self.var_gate_cm = self._str_var("60.0")
        self.var_decimal = self._str_var(". (OriginPro)")

        self.kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.kernel_horiz = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 3))
        self.kernel_upper_bridge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 7))
        self.kernel_fill = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self.kernel_rung_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self.kernel_sag_guard = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 13))
        self.kernel_blackhat_13 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
        self.kernel_torso_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 7))
        self.kernel_grad_3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

        self.dlc_addon = DLCAddonManager(self.log)
        self.auto_engine = AutoAdaptiveLadderEngine(self.log)
        self.hybrid_locator = ParallelYoloOpenCVEngine(self.log)

        self._init_ui()
        self._try_autoload_last_profile()
        self._refresh_kpi_cards()

    # ------------------------------------------------------------------------------------------------
    # UI hooks. The analysis engine never touches a widget: everything it wants to show goes through
    # these methods. They are harmless no-ops here; MouseTrackerGUI.PerVideoIDTrackerGUI overrides them.
    # ------------------------------------------------------------------------------------------------
    def _bool_var(self, value):
        return HeadlessBoolVar(value)

    def _str_var(self, value):
        return HeadlessStringVar(value)

    def _init_window(self):
        """GUI hook: window title, size, icon (runs first in ``__init__``)."""

    def _init_ui(self):
        """GUI hook: build the widgets (runs after the engines exist)."""

    def _post_ui(self, callback):
        """Run ``callback`` on the GUI thread. Headless there is no GUI thread, so it is dropped (callers
        that need the follow-up step, e.g. the export, call it themselves)."""

    def log(self, message):
        logger.info("%s", message)

    def update_row_status(self, uid, status_text):
        for item in self.video_data:
            if item.get("uid") == uid:
                item["status"] = status_text
                break

    def increment_progress(self, total):
        with self._progress_lock:
            self.completed_videos += 1

    def reset_ui(self):
        self.is_running = False

    def _set_queue_controls_state(self, state):
        """GUI hook: enable/disable the queue buttons."""

    def _refresh_kpi_cards(self):
        """GUI hook: refresh the summary cards."""

    def _sync_mode_buttons(self):
        """GUI hook: highlight the active analysis mode."""

    def toggle_language(self):
        self.lang = "en" if self.lang == "hu" else "hu"

    def open_review_window(self):
        """GUI hook: manual review of the detected faults. Headless there is no review, export directly."""
        self.finalize_and_export_all()

    def open_hotpad_review_window(self):
        """GUI hook: manual review of the hot-plate events. Headless there is no review, export directly."""
        self.finalize_and_export_all()

    def _ui_add_video_row(self, uid, fname, video_id, fpath):
        """GUI hook: show a newly queued video in the list."""


    def tr(self, key, **kwargs):
        text = TRANSLATIONS.get(self.lang, TRANSLATIONS["hu"]).get(key, key)
        return text.format(**kwargs) if kwargs else text


    def set_analysis_mode(self, mode_key):
        """Selects one of the three clinical analysis paradigms: 'fixed', 'moving', or 'hotpad'."""
        if self.is_running:
            return
        if mode_key == "moving":
            self.var_hotpad_mode.set(False)
            self.var_moving_camera.set(True)
        elif mode_key == "hotpad":
            self.var_moving_camera.set(False)
            self.var_hotpad_mode.set(True)
        else:
            self.var_moving_camera.set(False)
            self.var_hotpad_mode.set(False)
        self._sync_mode_buttons()
        if hasattr(self, "kpi_vars"):
            self._refresh_kpi_cards()


    def _active_mode_key(self):
        if bool(self.var_hotpad_mode.get()):
            return "hotpad"
        if bool(self.var_moving_camera.get()):
            return "moving"
        return "fixed"


    def _hotpad_latency_mode(self):
        try:
            lbl = str(self.var_hotpad_latency_mode.get())
        except (AttributeError, TclError):
            return "first_nociceptive"
        try:
            return self._HOTPAD_LATENCY_MODES[self._HOTPAD_LATENCY_LABELS.index(lbl)]
        except ValueError:
            return "first_nociceptive"


    def _safe_hotpad_cutoff(self):
        try:
            return max(5.0, float(self.var_hotpad_cutoff.get()))
        except (ValueError, AttributeError, TclError):
            return 30.0


    def _build_profile_dict(self):
        try:
            cooldown_val = float(self.var_cooldown.get())
        except ValueError:
            cooldown_val = 0.50
        try:
            min_dist_val = int(self.var_min_dist.get())
        except ValueError:
            min_dist_val = 30
        try:
            gate_cm_val = float(self.var_gate_cm.get())
        except ValueError:
            gate_cm_val = 60.0
        try:
            stride_val = max(0, int(self.var_stride.get()))  # 0 = from the frame rate
        except ValueError:
            stride_val = 1

        return {
            "profile_version": "3.6",
            "language": self.lang,
            "calib_dark_thresh": self.calib_dark_thresh,
            "calib_diff_thresh": self.calib_diff_thresh,
            "calib_ladder_thresh": self.calib_ladder_thresh,
            "calib_fault_Ratio": self.calib_fault_Ratio,
            "dip_cooldown_sec": cooldown_val,
            "dip_min_dist_px": min_dist_val,
            "gate_dist_cm": gate_cm_val,
            "frame_stride": stride_val,
            "auto_calib": self.var_auto_calib.get(),
            "per_video_calib": self.var_per_video_calib.get(),
            "moving_camera": self.var_moving_camera.get(),
            "hotpad_mode": self.var_hotpad_mode.get(),
            "hotpad_cutoff_sec": self._safe_hotpad_cutoff(),
            "hotpad_latency_mode": self._hotpad_latency_mode(),
            "hotpad_use_dlc": self.var_hotpad_use_dlc.get(),
            "hotpad_audit_video": self.var_hotpad_audit_video.get(),
            "yolo_fusion": self.var_yolo_fusion.get(),
            "bidirectional": self.var_bidirectional.get(),
            "enable_zones": self.var_enable_zones.get(),
            "enable_kinematics": self.var_enable_kinematics.get(),
            "enable_review": self.var_enable_review.get(),
            "use_gpu": self.var_use_gpu.get(),
            "use_kalman": self.var_use_kalman.get(),
            "dlc_superanimal": self.var_dlc_superanimal.get(),
            "dlc_export_train": self.var_dlc_export_train.get(),
            "lock_lr_direction": self.var_lock_lr_direction.get(),
            "protocol_runs": self.var_protocol_runs.get(),
            "ladder_model_path": self.var_ladder_model_path.get().strip(),
            "geometry": self.saved_geometry
        }


    def _apply_profile_dict(self, data):
        if "language" in data and data["language"] in ("hu", "en") and data["language"] != self.lang:
            self.toggle_language()

        if "calib_dark_thresh" in data:
            self.calib_dark_thresh = int(np.clip(data["calib_dark_thresh"], 50, 210))
        if "calib_diff_thresh" in data:
            self.calib_diff_thresh = int(np.clip(data["calib_diff_thresh"], 8, 95))
        if "calib_ladder_thresh" in data:
            self.calib_ladder_thresh = int(np.clip(data["calib_ladder_thresh"], 40, 195))
        if "calib_fault_Ratio" in data:
            self.calib_fault_Ratio = int(np.clip(data["calib_fault_Ratio"], 35, 95))

        if "dip_cooldown_sec" in data:
            self.var_cooldown.set(f"{float(data['dip_cooldown_sec']):.2f}")
        if "dip_min_dist_px" in data:
            self.var_min_dist.set(str(int(data["dip_min_dist_px"])))
        if "gate_dist_cm" in data:
            self.var_gate_cm.set(f"{float(data['gate_dist_cm']):.1f}")
        if "frame_stride" in data:
            self.var_stride.set(str(max(0, int(data["frame_stride"]))))
        if "hotpad_cutoff_sec" in data:
            self.var_hotpad_cutoff.set(f"{max(5.0, float(data['hotpad_cutoff_sec'])):.1f}")
        if "hotpad_latency_mode" in data:
            self.var_hotpad_latency_mode.set(
                self._HOTPAD_LATENCY_LABELS[
                    self._HOTPAD_LATENCY_MODES.index(data["hotpad_latency_mode"])
                    if data["hotpad_latency_mode"] in self._HOTPAD_LATENCY_MODES else 0
                ]
            )

        for key, var in [
            ("auto_calib", self.var_auto_calib),
            ("per_video_calib", self.var_per_video_calib),
            ("moving_camera", self.var_moving_camera),
            ("hotpad_mode", self.var_hotpad_mode),
            ("hotpad_use_dlc", self.var_hotpad_use_dlc),
            ("hotpad_audit_video", self.var_hotpad_audit_video),
            ("yolo_fusion", self.var_yolo_fusion),
            ("bidirectional", self.var_bidirectional),
            ("enable_zones", self.var_enable_zones),
            ("enable_kinematics", self.var_enable_kinematics),
            ("enable_review", self.var_enable_review),
            ("use_gpu", self.var_use_gpu),
            ("use_kalman", self.var_use_kalman),
            ("dlc_superanimal", self.var_dlc_superanimal),
            ("dlc_export_train", self.var_dlc_export_train),
            ("lock_lr_direction", self.var_lock_lr_direction),
        ]:
            if key in data:
                var.set(bool(data[key]))

        if "protocol_runs" in data and str(data["protocol_runs"]).strip():
            self.var_protocol_runs.set(str(data["protocol_runs"]))
        if "ladder_model_path" in data:
            self.var_ladder_model_path.set(str(data["ladder_model_path"] or "").strip())

        geom = data.get("geometry")
        if isinstance(geom, dict) and all(k in geom for k in ("rx", "ry", "rw", "rh", "left_gate_x", "right_gate_x")):
            self.saved_geometry = geom
        self._refresh_kpi_cards()


    def _try_autoload_last_profile(self):
        default_path = os.path.join(self.output_base_dir, "utolso_kalibracio.json")
        if os.path.exists(default_path):
            try:
                with open(default_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self._apply_profile_dict(data)
            except Exception as e:
                logger.debug("Failed autoloading last profile: %s", e)


    def clear_ladder_model_json(self):
        if self.is_running:
            return
        self.var_ladder_model_path.set("")
        self._refresh_kpi_cards()
        self.log("📏 Ladder model reset to auto-detect / bundled default.")


    def _next_uid(self):
        self._uid_counter += 1
        return f"vid_{self._uid_counter}"


    def _append_video_list(self, files, root_dir=None):
        existing_paths = {os.path.normpath(item["path"]) for item in self.video_data}
        existing_ids = {item["id"] for item in self.video_data}
        cam_prefixes = ("IMG", "MVI", "DSC", "VID", "MOV", "VIDEO", "CLIP", "PXL", "GOPR", "DJI")
        norm_root = os.path.abspath(root_dir) if root_dir else None

        # Detect base-stem collisions across subfolders when loading recursively
        stem_counts = {}
        for fpath in files:
            raw_stem = os.path.splitext(os.path.basename(fpath))[0].strip().lower()
            stem_counts[raw_stem] = stem_counts.get(raw_stem, 0) + 1

        added = 0
        for fpath in files:
            norm_path = os.path.normpath(fpath)
            if norm_path in existing_paths:
                continue
            existing_paths.add(norm_path)
            fname = os.path.basename(fpath)
            stem = unicodedata.normalize("NFC", os.path.splitext(fname)[0]).strip()
            clean_stem = "".join(c if (c.isalnum() or c in ("-", "_")) else "_" for c in stem).strip("_")
            upper_stem = clean_stem.upper()
            is_generic_cam = any(
                upper_stem.startswith(p + "_") or upper_stem.startswith(p + "-") or (upper_stem.startswith(p) and upper_stem[len(p):].isdigit())
                for p in cam_prefixes
            )
            digits = "".join(filter(str.isdigit, stem))
            if clean_stem and not is_generic_cam and len(clean_stem) <= 24:
                base_id = clean_stem
            else:
                base_id = digits[-3:] if digits else (clean_stem or str(len(self.video_data) + 1))

            suggested_id = base_id
            raw_low = stem.lower()
            need_sub_prefix = (stem_counts.get(raw_low, 0) > 1 or suggested_id in existing_ids)
            if norm_root and need_sub_prefix:
                rel_dir = os.path.relpath(os.path.dirname(os.path.abspath(fpath)), norm_root)
                if rel_dir and rel_dir != ".":
                    rel_ascii = unicodedata.normalize("NFKD", rel_dir).encode("ascii", "ignore").decode("ascii")
                    sub_prefix = re.sub(r"[^A-Za-z0-9]+", "_", rel_ascii).strip("_")
                    if sub_prefix:
                        suggested_id = f"{sub_prefix}__{base_id}"

            if suggested_id in existing_ids and clean_stem and clean_stem not in existing_ids:
                suggested_id = clean_stem
            if suggested_id in existing_ids:
                base_uniq = suggested_id
                k_u = 2
                while f"{base_uniq}_{k_u}" in existing_ids:
                    k_u += 1
                suggested_id = f"{base_uniq}_{k_u}"

            existing_ids.add(suggested_id)
            uid = self._next_uid()
            self.video_data.append({"uid": uid, "path": fpath, "name": fname, "id": suggested_id})
            self._ui_add_video_row(uid, fname, suggested_id, fpath)
            added += 1
        self._refresh_kpi_cards()
        return added


    def _compute_clean_background(self, cap, rx, ry, rw, rh, num_samples=28):
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        bg_frames = []

        if total_frames > num_samples:
            indices = np.linspace(0, total_frames - 2, num_samples, dtype=int)
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                r, f = cap.read()
                if r and f is not None:
                    crop = f[ry:ry + rh, rx:rx + rw]
                    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
                    bg_frames.append(np.squeeze(gray))
        else:
            for _ in range(14):
                r, f = cap.read()
                if r and f is not None:
                    crop = f[ry:ry + rh, rx:rx + rw]
                    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
                    bg_frames.append(np.squeeze(gray))

        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        if not bg_frames:
            return None
        stack = np.stack(bg_frames, axis=0)
        return AutoAdaptiveLadderEngine.compute_outlier_rejected_bg(stack)


    def _create_ladder_mask(self, base_gray, ladder_thresh, fault_y_local=None):
        if base_gray.ndim == 3:
            base_gray = cv2.cvtColor(base_gray, cv2.COLOR_BGR2GRAY)
        base_gray = np.squeeze(base_gray).astype(np.uint8)
        rh, rw = base_gray.shape[:2]

        fc_col = None
        if fault_y_local is None:
            fault_y_scalar = int(rh * 0.72)
        elif isinstance(fault_y_local, np.ndarray):
            fc_flat = np.asarray(fault_y_local, dtype=np.float32).reshape(-1)
            fault_y_scalar = int(np.median(fc_flat)) if fc_flat.size > 0 else int(rh * 0.72)
            if fc_flat.size >= rw:
                fc_col = np.clip(np.round(fc_flat[:rw]), 5, rh - 1).astype(np.int32)
            elif fc_flat.size > 0:
                fc_col = np.clip(np.round(np.pad(fc_flat, (0, rw - fc_flat.size), mode="edge")), 5, rh - 1).astype(np.int32)
        else:
            fault_y_scalar = int(fault_y_local)

        if fc_col is not None:
            rows_2d = np.arange(rh, dtype=np.int32)[:, None]
            out_band = (rows_2d < np.maximum(5, fc_col[None, :] - 20)) | (rows_2d >= np.minimum(rh, fc_col[None, :] + 18))
        else:
            out_band = None
            top_clear_y = max(5, fault_y_scalar - 20)
            bottom_cutoff = min(rh, fault_y_scalar + 18)

        _, dark_rungs = cv2.threshold(base_gray, ladder_thresh, 255, cv2.THRESH_BINARY_INV)
        blackhat = cv2.morphologyEx(base_gray, cv2.MORPH_BLACKHAT, self.kernel_blackhat_13)
        _, bh_mask = cv2.threshold(blackhat, max(14, int((205 - ladder_thresh) * 0.26)), 255, cv2.THRESH_BINARY)

        raw_rungs = cv2.bitwise_or(dark_rungs, bh_mask)
        if out_band is not None:
            raw_rungs[out_band] = 0
        else:
            raw_rungs[:top_clear_y, :] = 0
            raw_rungs[bottom_cutoff:, :] = 0

        closed_rungs = cv2.morphologyEx(raw_rungs, cv2.MORPH_CLOSE, self.kernel_small)
        contours, _ = cv2.findContours(closed_rungs, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        clean_ladder = np.zeros_like(base_gray)

        for c in contours:
            area = cv2.contourArea(c)
            if area < 10:
                continue
            x_c, y_c, w_c, h_c = cv2.boundingRect(c)
            if w_c <= 42 and h_c <= 34 and area <= 850:
                cv2.drawContours(clean_ladder, [c], -1, 255, -1)
            else:
                clean_ladder[y_c:y_c + h_c, x_c:x_c + w_c] = cv2.bitwise_or(
                    clean_ladder[y_c:y_c + h_c, x_c:x_c + w_c],
                    bh_mask[y_c:y_c + h_c, x_c:x_c + w_c]
                )

        ladder_mask = cv2.dilate(clean_ladder, self.kernel_small, iterations=2)
        if out_band is not None:
            ladder_mask[out_band] = 0
        else:
            ladder_mask[:top_clear_y, :] = 0
            ladder_mask[bottom_cutoff:, :] = 0
        return ladder_mask


    @staticmethod
    def _bbox_iou(first, second):
        if first is None or second is None:
            return 0.0
        ax, ay, aw, ah = first
        bx, by, bw, bh = second
        left, top = max(ax, bx), max(ay, by)
        right, bottom = min(ax + aw, bx + bw), min(ay + ah, by + bh)
        intersection = max(0, right - left) * max(0, bottom - top)
        union = aw * ah + bw * bh - intersection
        return intersection / max(1.0, float(union))


    def _select_mouse_contour(self, candidate_masks, gray, base_gray, previous_bbox, anchor_bbox, fault_y_local=None):
        rh, rw = gray.shape[:2]
        fault_curve_1d = None
        if fault_y_local is None:
            fault_y_scalar = int(rh * 0.72)
        elif isinstance(fault_y_local, np.ndarray):
            fault_curve_1d = np.asarray(fault_y_local, dtype=np.float32).reshape(-1)
            fault_y_scalar = int(np.median(fault_curve_1d)) if fault_curve_1d.size > 0 else int(rh * 0.72)
        else:
            fault_y_scalar = int(fault_y_local)
        torso_corridor_y = max(14, fault_y_scalar - 8)
        min_corridor_bottom = max(10, int(torso_corridor_y * 0.32))
        max_valid_torso_top = max(12, fault_y_scalar - max(45, int(rh * 0.16)))
        min_torso_h = max(24, int(rh * 0.09))

        best_contour = None
        best_mask = None
        best_score = float("-inf")
        for candidate_mask, gate_bonus in candidate_masks:
            contours, _ = cv2.findContours(
                candidate_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < 1200 or area > rw * rh * 0.70:
                    continue
                x, y, width, height = cv2.boundingRect(contour)
                if fault_curve_1d is not None and fault_curve_1d.size >= rw:
                    local_fault_y = float(np.median(fault_curve_1d[max(0, x):min(rw, x + width)]))
                else:
                    local_fault_y = float(fault_y_scalar)
                local_corridor_y = max(14, int(round(local_fault_y)) - 8)
                upper_h = min(y + height, local_corridor_y) - y
                aspect_ratio = width / max(1.0, float(height))
                if (
                    width < 35
                    or height < min_torso_h
                    or upper_h < min_torso_h
                    or upper_h < height * 0.40
                    or y >= max_valid_torso_top
                    or (y + height) < min_corridor_bottom
                    or aspect_ratio < 0.38
                    or aspect_ratio > 11.5
                ):
                    continue
                if (y + height * 0.45) >= local_fault_y:
                    continue
                fill_ratio = area / max(1.0, float(width * height))
                if fill_ratio < 0.10:
                    continue

                roi_gray = gray[y:y + height, x:x + width]
                roi_base = base_gray[y:y + height, x:x + width]
                foreground = candidate_mask[y:y + height, x:x + width] > 0
                if np.any(foreground):
                    fg_diff = (
                        roi_base[foreground].astype(np.int16) - roi_gray[foreground].astype(np.int16)
                    )
                    contrast = float(np.percentile(np.abs(fg_diff), 65))
                    darkening = float(np.mean(np.maximum(0, fg_diff)))
                    p85_darkening = float(np.percentile(np.maximum(0, fg_diff), 85))
                else:
                    contrast = 0.0
                    darkening = 0.0
                    p85_darkening = 0.0
                if p85_darkening < 24.0 and previous_bbox is None and anchor_bbox is None:
                    continue
                if (contrast < 10.0 or darkening < 7.0) and anchor_bbox is None and previous_bbox is None:
                    continue

                corridor_align = 1.0 - min(1.0, abs(min(y + height, local_corridor_y) - local_corridor_y) / max(18.0, float(local_corridor_y)))

                score = np.log1p(area) + 2.2 * fill_ratio + 0.8 * corridor_align
                score += float(np.clip(contrast / 26.0, -1.0, 2.5)) + gate_bonus
                candidate_bbox = (x, y, width, height)
                score += 2.2 * self._bbox_iou(candidate_bbox, anchor_bbox)

                if previous_bbox is not None:
                    previous_cx = previous_bbox[0] + previous_bbox[2] / 2.0
                    previous_cy = previous_bbox[1] + previous_bbox[3] / 2.0
                    candidate_cx = x + width / 2.0
                    candidate_cy = y + height / 2.0
                    distance = np.hypot(candidate_cx - previous_cx, candidate_cy - previous_cy)
                    distance_scale = max(36.0, min(140.0, rw * 0.18))
                    score += 3.2 * np.exp(-distance / distance_scale)
                    score -= min(3.2, distance / distance_scale)
                    score += 1.2 * self._bbox_iou(candidate_bbox, previous_bbox)

                if score > best_score:
                    best_score = score
                    best_contour = contour
                    best_mask = candidate_mask
        return best_contour, best_mask


    @staticmethod
    def _compute_skin_chromaticity(crop_bgr):
        """
        Fast biological skin chromaticity index (Numba-compiled machine code core).
        Preserves exact chrominance of pink paws, digits, and snout tip without heap churn.
        """
        if crop_bgr is None or crop_bgr.ndim != 3 or crop_bgr.shape[2] < 3:
            return None

        lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB)
        # Subsampled ambient baseline computation using strided views (no heap churn)
        sub_bgr = crop_bgr[::8, ::8].astype(np.float32)
        raw_rg_sub = sub_bgr[:, :, 2] - sub_bgr[:, :, 1]
        raw_rb_sub = sub_bgr[:, :, 2] - sub_bgr[:, :, 0]
        amb_rg = max(0.0, float(np.median(raw_rg_sub)) * 0.70)
        amb_rb = max(0.0, float(np.median(raw_rb_sub)) * 0.70)

        a_star_sub = lab[::8, ::8, 1].astype(np.float32) - 128.0
        amb_a = max(0.0, float(np.median(a_star_sub)) * 0.75)

        h, w = crop_bgr.shape[:2]
        out = np.empty((h, w), dtype=np.float32)
        _skin_chromaticity_numba_core(crop_bgr, lab, amb_rg, amb_rb, amb_a, out)
        return cv2.GaussianBlur(out, (3, 3), 0)


    @staticmethod
    def _compute_spectral_rung_suppression_mask(crop_bgr, gray_raw, fault_y_local, skin_index=None):
        rh, rw = gray_raw.shape[:2]
        keep_mask = np.full((rh, rw), 255, dtype=np.uint8)
        fc_col = None
        if isinstance(fault_y_local, np.ndarray):
            fc_flat = np.asarray(fault_y_local, dtype=np.float32).reshape(-1)
            fault_y_scalar = int(np.median(fc_flat)) if fc_flat.size > 0 else int(rh * 0.72)
            if fc_flat.size >= rw:
                fc_col = np.clip(np.round(fc_flat[:rw]), 9, rh - 9).astype(np.int32)
        else:
            fault_y_scalar = int(fault_y_local)

        if fc_col is not None:
            y1 = max(9, int(np.min(fc_col)) - 20)
            y2 = min(rh - 9, int(np.max(fc_col)) + 18)
        else:
            y1 = max(9, fault_y_scalar - 20)
            y2 = min(rh - 9, fault_y_scalar + 18)
        if y2 <= y1:
            return keep_mask

        in_band = None
        if fc_col is not None:
            band_rows = np.arange(y1, y2, dtype=np.int32)[:, None]
            in_band = (band_rows >= (fc_col[None, :] - 20)) & (band_rows < (fc_col[None, :] + 18))

        if crop_bgr is not None and crop_bgr.ndim == 3 and crop_bgr.shape[2] >= 3:
            band_bgr = crop_bgr[y1:y2, :].astype(np.float32)
            b_c, g_c, r_c = band_bgr[:, :, 0], band_bgr[:, :, 1], band_bgr[:, :, 2]
            chroma_rung = (
                ((b_c - np.maximum(r_c, g_c)) > 22.0)
                | ((g_c - np.maximum(r_c, b_c)) > 22.0)
            )
            if in_band is not None:
                chroma_rung = chroma_rung & in_band
            if np.any(chroma_rung):
                keep_mask[y1:y2, :][chroma_rung] = 0

        g_f = gray_raw.astype(np.float32)
        band_g = g_f[y1:y2, :]
        above_g = np.maximum(g_f[y1 - 7:y2 - 7, :], g_f[y1 - 9:y2 - 9, :])
        below_g = np.maximum(g_f[y1 + 7:y2 + 7, :], g_f[y1 + 9:y2 + 9, :])

        sandwiched_rung = (
            (above_g > 148.0)
            & (below_g > 148.0)
            & (((0.5 * (above_g + below_g)) - band_g) > 28.0)
            & (band_g > 48.0)
        )
        if in_band is not None:
            sandwiched_rung = sandwiched_rung & in_band
        if skin_index is not None:
            sandwiched_rung = sandwiched_rung & (skin_index[y1:y2, :] < 9.5)

        if np.any(sandwiched_rung):
            keep_mask[y1:y2, :][sandwiched_rung] = 0

        return keep_mask


    def _detect_mouse_on_crop(
        self, crop, base_gray, inv_ladder_mask, rw, rh, dark_t, diff_t,
        fault_y_local=None, stream_id=None, frame_idx=None, ai_max_age=3,
        previous_bbox=None, base_smooth_cached=None, return_skin=False, use_yolo=None,
        gray_raw_cached=None, static_blemish_cached=None
    ):
        fault_curve_1d = None
        if fault_y_local is None:
            fault_y_scalar = int(rh * 0.72)
        elif isinstance(fault_y_local, np.ndarray):
            fault_curve_1d = np.asarray(fault_y_local, dtype=np.float32).reshape(-1)
            fault_y_scalar = int(np.median(fault_curve_1d)) if fault_curve_1d.size > 0 else int(rh * 0.72)
        else:
            fault_y_scalar = int(fault_y_local)

        if gray_raw_cached is not None:
            gray_raw = gray_raw_cached
        else:
            gray_raw = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
            gray_raw = np.squeeze(gray_raw).astype(np.uint8)
        skin_index = self._compute_skin_chromaticity(crop)

        if skin_index is not None:
            gray_eff = np.clip(gray_raw.astype(np.float32) - 1.8 * skin_index, 0, 255).astype(np.uint8)
        else:
            gray_eff = gray_raw

        gray_raw_smooth = cv2.GaussianBlur(gray_raw, (3, 3), 0)
        gray_eff_smooth = cv2.GaussianBlur(gray_eff, (3, 3), 0)
        base_smooth_raw = base_smooth_cached if base_smooth_cached is not None else cv2.GaussianBlur(base_gray, (3, 3), 0)

        illum_shift = ParallelYoloOpenCVEngine._estimate_illumination_shift(
            gray_raw_smooth, base_smooth_raw, max(15, fault_y_scalar - 8), previous_bbox=previous_bbox
        )
        if abs(illum_shift) >= 1:
            base_smooth = np.clip(base_smooth_raw.astype(np.int16) + illum_shift, 0, 255).astype(np.uint8)
        else:
            base_smooth = base_smooth_raw

        bg_grad = cv2.morphologyEx(base_smooth_raw, cv2.MORPH_GRADIENT, self.kernel_grad_3)
        fg_grad = cv2.morphologyEx(gray_raw_smooth, cv2.MORPH_GRADIENT, self.kernel_grad_3)
        edge_gain = cv2.subtract(fg_grad, bg_grad)

        if static_blemish_cached is not None and static_blemish_cached.shape == base_smooth_raw.shape:
            static_blemish = static_blemish_cached
        else:
            static_blemish = (base_smooth_raw <= min(215, dark_t + 8)) | (bg_grad >= 16)
            static_blemish = cv2.dilate(
                static_blemish.astype(np.uint8) * 255, self.kernel_small, iterations=1
            ) > 0

        core_bbox, spatial_gate = None, None
        if use_yolo is None:
            run_flags = getattr(self, "_run_flags", None)
            if isinstance(run_flags, dict) and "use_yolo_fusion" in run_flags:
                use_yolo = bool(run_flags["use_yolo_fusion"])
            elif threading.current_thread() is threading.main_thread():
                try:
                    use_yolo = bool(self.var_yolo_fusion.get())
                except (RuntimeError, TclError):
                    use_yolo = True
            else:
                use_yolo = True
        if use_yolo:
            core_bbox, spatial_gate = self.hybrid_locator.locate_animal_roi_and_mask(
                crop, gray_raw_smooth, base_smooth, inv_ladder_mask, fault_y_local, dark_t,
                diff_t, stream_id=stream_id, frame_idx=frame_idx, ai_max_age=ai_max_age,
                previous_bbox=previous_bbox, static_imperfection_cached=static_blemish
            )

        diff_dark = cv2.subtract(base_smooth, gray_raw_smooth)
        diff_abs = cv2.absdiff(base_smooth, gray_raw_smooth)
        if skin_index is not None:
            diff_eff = np.clip(diff_dark.astype(np.float32) + 0.85 * skin_index + 0.35 * edge_gain.astype(np.float32), 0, 255).astype(np.uint8)
        else:
            diff_eff = np.clip(diff_dark.astype(np.float32) + 0.35 * edge_gain.astype(np.float32), 0, 255).astype(np.uint8)

        strict_diff_t = max(10, int(diff_t * 0.74))
        low_diff_t = max(5, int(diff_t * 0.35))
        blemish_diff_t = max(strict_diff_t + 14, int(diff_t * 1.55))

        _, diff_mask = cv2.threshold(diff_eff, strict_diff_t, 255, cv2.THRESH_BINARY)
        _, blemish_pass = cv2.threshold(diff_dark, blemish_diff_t, 255, cv2.THRESH_BINARY)
        diff_mask[static_blemish] = blemish_pass[static_blemish]

        _, dark_mask = cv2.threshold(gray_eff_smooth, min(230, dark_t + 8), 255, cv2.THRESH_BINARY_INV)
        raw_mask = cv2.bitwise_and(diff_mask, dark_mask)

        _, strong_abs_mask = cv2.threshold(diff_abs, max(22, int(diff_t * 1.25)), 255, cv2.THRESH_BINARY)
        strong_abs_mask[static_blemish] = blemish_pass[static_blemish]
        _, body_dark_mask = cv2.threshold(gray_raw_smooth, min(220, dark_t + 12), 255, cv2.THRESH_BINARY_INV)
        raw_mask = cv2.bitwise_or(raw_mask, cv2.bitwise_and(strong_abs_mask, body_dark_mask))

        # Rescue pink paws / snout tips with high biological skin chromaticity (rejecting warm bright background walls)
        if skin_index is not None:
            pink_gray_cap = min(190, dark_t + 68)
            pink_extremity_mask = (
                (skin_index >= 11.0)
                & ((gray_raw_smooth <= pink_gray_cap) | (skin_index >= 26.0))
                & (diff_eff >= max(6, int(diff_t * 0.42)))
                & ((diff_dark >= max(6, int(diff_t * 0.35))) | (edge_gain >= 10) | (skin_index >= 26.0))
                & ((~static_blemish) | (skin_index >= 14.5))
            ).astype(np.uint8) * 255
            raw_mask = cv2.bitwise_or(raw_mask, pink_extremity_mask)

        if fault_curve_1d is not None and fault_curve_1d.size >= rw:
            fc_col_f = np.clip(fault_curve_1d[:rw], 10.0, float(rh - 2))
            torso_top_zone = max(10, min(rh, int(np.max(fc_col_f)) - 16))
            rows_u = np.arange(torso_top_zone, dtype=np.float32)[:, None]
            upper_curve_mask = rows_u <= (fc_col_f[None, :] - 16.0)
        else:
            fc_col_f = None
            upper_curve_mask = None
            torso_top_zone = max(10, fault_y_scalar - 16)
        seed_upper = raw_mask[:torso_top_zone, :].copy()
        if previous_bbox is not None:
            px, py, pw, ph = previous_bbox
            px1, px2 = max(0, int(px - 14)), min(rw, int(px + pw + 14))
            py1, py2 = max(0, int(py - 8)), min(torso_top_zone, int(py + ph + 8))
            if px2 > px1 and py2 > py1:
                stat_seed = (
                    ((diff_dark[py1:py2, px1:px2] >= low_diff_t) | (edge_gain[py1:py2, px1:px2] >= 12))
                    & (gray_eff_smooth[py1:py2, px1:px2] <= min(225, dark_t + 6))
                    & (~static_blemish[py1:py2, px1:px2])
                ).astype(np.uint8) * 255
                seed_upper[py1:py2, px1:px2] = cv2.bitwise_or(seed_upper[py1:py2, px1:px2], stat_seed)

        support_upper = (
            (gray_eff_smooth[:torso_top_zone, :] <= min(225, dark_t + 4))
            & (
                (
                    ((diff_dark[:torso_top_zone, :] >= low_diff_t) | (edge_gain[:torso_top_zone, :] >= 14))
                    & (~static_blemish[:torso_top_zone, :])
                )
                | (diff_dark[:torso_top_zone, :] >= blemish_diff_t)
            )
        ).astype(np.uint8) * 255
        support_upper = cv2.bitwise_and(support_upper, inv_ladder_mask[:torso_top_zone, :])
        if upper_curve_mask is not None:
            support_upper[~upper_curve_mask] = 0

        seed_upper_dilated = cv2.dilate(seed_upper, self.kernel_upper_bridge, iterations=3)
        reconstructed_torso = cv2.bitwise_and(support_upper, seed_upper_dilated)
        raw_mask[:torso_top_zone, :] = cv2.bitwise_or(raw_mask[:torso_top_zone, :], reconstructed_torso)

        if fc_col_f is not None:
            reach_pad = float(max(38, int(rh * 0.24)))
            reach_col = np.minimum(float(rh), fc_col_f + reach_pad)
            rows_all = np.arange(rh, dtype=np.float32)[:, None]
            raw_mask[rows_all >= reach_col[None, :]] = 0
            max_reach_y = min(rh, int(np.max(reach_col)))
        else:
            max_reach_y = min(rh, fault_y_scalar + max(38, int(rh * 0.24)))
            if max_reach_y < rh:
                raw_mask[max_reach_y:, :] = 0

        spectral_rung_keep = self._compute_spectral_rung_suppression_mask(
            crop, gray_raw_smooth, fault_y_local if fc_col_f is not None else fault_y_scalar, skin_index=skin_index
        )
        effective_inv_ladder = cv2.bitwise_and(inv_ladder_mask, spectral_rung_keep)
        fg_occludes_rung = (diff_dark >= max(26, int(diff_t * 1.15))) & (gray_raw_smooth <= min(78, dark_t - 28))
        if skin_index is not None:
            fg_occludes_rung = fg_occludes_rung | (skin_index >= 10.5)
        dynamic_inv_ladder = cv2.bitwise_or(effective_inv_ladder, fg_occludes_rung.astype(np.uint8) * 255)

        raw_mask = cv2.bitwise_and(raw_mask, dynamic_inv_ladder)

        clean_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, self.kernel_small)
        clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, self.kernel_horiz)
        clean_mask = cv2.bitwise_and(clean_mask, dynamic_inv_ladder)

        candidate_masks = []
        if spatial_gate is not None:
            gated_clean = cv2.bitwise_and(clean_mask, spatial_gate)
            candidate_masks.append((gated_clean, 1.25))
        candidate_masks.append((clean_mask, 0.0))

        best_contour, selected_mask = self._select_mouse_contour(
            candidate_masks, gray_raw_smooth, base_smooth, previous_bbox, core_bbox,
            fault_y_local=fault_y_local
        )

        if best_contour is None:
            ai_pose = None
            if stream_id is not None:
                ai_pose = self.hybrid_locator.get_latest_pose_for_bbox(
                    0, 0, rw, rh, rw, rh, stream_id=stream_id, frame_idx=frame_idx, max_age=ai_max_age
                )
            else:
                ai_pose = getattr(self.hybrid_locator._tls, "last_pose", None) or getattr(self.hybrid_locator, "last_sync_pose", None)
                if ai_pose is not None and frame_idx is not None and ai_max_age is not None:
                    pose_fidx = ai_pose.get("frame_idx")
                    if pose_fidx is not None and abs(int(frame_idx) - int(pose_fidx)) > int(ai_max_age):
                        ai_pose = None
            if use_yolo and getattr(self.hybrid_locator, "is_rodent_pose", False) and ai_pose and "bbox" in ai_pose:
                ai_mask = self.hybrid_locator._build_capsule_mask_from_pose(ai_pose, ai_pose["bbox"], rw, rh)
                ai_cnts, _ = cv2.findContours(ai_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if ai_cnts:
                    best_contour = max(ai_cnts, key=cv2.contourArea)
                    clean_mask = cv2.bitwise_or(clean_mask, ai_mask)
            if best_contour is None:
                if return_skin:
                    return False, None, None, skin_index
                return False, None, None

        attachment_source = cv2.bitwise_and(clean_mask, spatial_gate) if spatial_gate is not None else clean_mask
        contours, _ = cv2.findContours(
            attachment_source, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        final_mouse_mask = np.zeros_like(clean_mask)
        x_c, y_c, w_c, h_c = cv2.boundingRect(best_contour)
        cv2.drawContours(final_mouse_mask, [best_contour], -1, 255, -1)

        col_heights = np.sum(final_mouse_mask[:max(12, fault_y_scalar - 6), x_c:x_c + w_c] > 0, axis=0)
        thick_cols = np.where(col_heights >= max(6, int(h_c * 0.25)))[0]
        if len(thick_cols) >= 10:
            torso_x1 = x_c + int(thick_cols[0])
            torso_x2 = x_c + int(thick_cols[-1]) + 1
        else:
            torso_x1, torso_x2 = x_c, x_c + w_c
        torso_w = max(16, torso_x2 - torso_x1)

        min_x, min_y = x_c, y_c
        max_x, max_y = x_c + w_c, y_c + h_c

        for c in contours:
            if cv2.boundingRect(c) != (x_c, y_c, w_c, h_c):
                c_area = cv2.contourArea(c)
                if 6 <= c_area < 2200:
                    cx, cy, cw, ch = cv2.boundingRect(c)
                    center_x = cx + cw / 2.0
                    body_x_min = torso_x1 - max(6, int(torso_w * 0.05))
                    body_x_max = torso_x2 + max(8, int(torso_w * 0.08))
                    if fault_curve_1d is not None and fault_curve_1d.size >= rw:
                        local_fault_c = int(round(float(np.median(fault_curve_1d[max(0, cx):min(rw, cx + cw)]))))
                    else:
                        local_fault_c = fault_y_scalar
                    max_paw_y = min(max_reach_y, max(y_c + h_c + 34, local_fault_c + int(rh * 0.26)))

                    if (
                        (cy + ch) <= torso_top_zone
                        and cy >= y_c
                        and ch <= max(28, int(h_c * 0.45))
                        and (abs(cx + cw - min_x) <= 28 or abs(cx - max_x) <= 28)
                    ):
                        cv2.drawContours(final_mouse_mask, [c], -1, 255, -1)
                        min_x, min_y = min(min_x, cx), min(min_y, cy)
                        max_x, max_y = max(max_x, cx + cw), max(max_y, cy + ch)
                        continue

                    has_pink_paw = False
                    if skin_index is not None:
                        sub_skin = skin_index[cy:cy + ch, cx:cx + cw]
                        if sub_skin.size > 0 and float(np.percentile(sub_skin, 85)) >= 9.0:
                            has_pink_paw = True
                    if c_area < 10 and not has_pink_paw:
                        continue
                    if cw > ch * (2.2 if has_pink_paw else 1.9) or ch < (3 if has_pink_paw else 4):
                        continue
                    if body_x_min <= center_x <= body_x_max and y_c <= cy <= max_paw_y:
                        cv2.drawContours(final_mouse_mask, [c], -1, 255, -1)
                        # Bridge narrow vertical rung gaps (<= 14 px) between the torso above and a paw below a rung
                        bx0 = max(0, cx)
                        bx1 = min(rw, cx + cw)
                        if bx1 > bx0 and cy > y_c:
                            torso_slice = final_mouse_mask[:cy, bx0:bx1]
                            ty_s, _ = np.where(torso_slice > 0)
                            if len(ty_s) > 0:
                                torso_bottom_y = int(np.max(ty_s))
                                gap_h = cy - torso_bottom_y
                                if 1 <= gap_h <= 14:
                                    bridge_x0 = max(bx0, int(round(center_x)) - max(1, cw // 3))
                                    bridge_x1 = min(bx1, int(round(center_x)) + max(2, cw // 3 + 1))
                                    final_mouse_mask[torso_bottom_y:cy + 1, bridge_x0:bridge_x1] = 255
                        min_x = min(min_x, cx)
                        min_y = min(min_y, cy)
                        max_x = max(max_x, cx + cw)
                        max_y = max(max_y, cy + ch)

        upper_cut = max(10, fault_y_scalar - 16)
        final_mouse_mask[:upper_cut, :] = cv2.morphologyEx(
            final_mouse_mask[:upper_cut, :], cv2.MORPH_CLOSE, self.kernel_upper_bridge
        )
        # Fill internal hollow cavities inside the upper torso silhouette (e.g. from specular fur highlights)
        upper_cnts, _ = cv2.findContours(
            final_mouse_mask[:upper_cut, :], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for u_c in upper_cnts:
            if cv2.contourArea(u_c) >= 180:
                cv2.drawContours(final_mouse_mask[:upper_cut, :], [u_c], -1, 255, -1)
        final_mouse_mask[:upper_cut, :] = cv2.bitwise_and(
            final_mouse_mask[:upper_cut, :], dynamic_inv_ladder[:upper_cut, :]
        )
        final_mouse_mask[upper_cut:, :] = cv2.bitwise_and(
            final_mouse_mask[upper_cut:, :], dynamic_inv_ladder[upper_cut:, :]
        )

        ys, xs = np.where(final_mouse_mask > 0)
        if len(xs) == 0:
            if return_skin:
                return False, None, None, skin_index
            return False, None, None
        min_x, max_x = int(np.min(xs)), int(np.max(xs))
        min_y, max_y = int(np.min(ys)), int(np.max(ys))

        merged_bbox = (min_x, min_y, max_x - min_x + 1, max_y - min_y + 1)
        if return_skin:
            return True, final_mouse_mask, merged_bbox, skin_index
        return True, final_mouse_mask, merged_bbox


    def _quick_check_start_gate(self, crop, base_gray, inv_ladder_mask, x1_loc, x2_loc, dark_t, diff_t):
        sub_crop = crop[:, x1_loc:x2_loc]
        sub_base = base_gray[:, x1_loc:x2_loc]
        sub_inv_lad = inv_ladder_mask[:, x1_loc:x2_loc]

        gray = cv2.cvtColor(sub_crop, cv2.COLOR_BGR2GRAY) if sub_crop.ndim == 3 else sub_crop
        illum_shift = ParallelYoloOpenCVEngine._estimate_illumination_shift(gray, sub_base)
        if abs(illum_shift) >= 1:
            sub_base_adj = np.clip(sub_base.astype(np.int16) + illum_shift, 0, 255).astype(np.uint8)
        else:
            sub_base_adj = sub_base
        diff = cv2.subtract(sub_base_adj, gray)
        _, diff_mask = cv2.threshold(diff, max(10, int(diff_t * 0.68)), 255, cv2.THRESH_BINARY)
        _, dark_mask = cv2.threshold(gray, min(220, dark_t + 12), 255, cv2.THRESH_BINARY_INV)
        diff_mask = cv2.bitwise_and(diff_mask, dark_mask)
        diff_mask = cv2.bitwise_and(diff_mask, sub_inv_lad)
        return cv2.countNonZero(diff_mask) > 850



    def _extract_rodent_anatomy(
        self, mouse_mask, fault_curve, bbox, previous_bbox=None, move_dir=1.0, crop=None,
        skin_map=None, stream_id=None, frame_idx=None, ai_max_age=None
    ):
        mh, mw = mouse_mask.shape[:2]
        if bbox is None:
            ys, xs = np.where(mouse_mask > 0)
            if len(xs) == 0:
                return None
            bx, by = int(np.min(xs)), int(np.min(ys))
            bw, bh = int(np.max(xs) - bx + 1), int(np.max(ys) - by + 1)
        else:
            bx, by, bw, bh = bbox

        torso_limit = max(12, min(mh, int(np.min(fault_curve)) - 2))
        bx_end = min(mw, bx + bw)
        upper_mask = mouse_mask[:torso_limit, bx:bx_end].copy()
        if upper_mask.size == 0:
            return None

        if bx <= 3 and upper_mask.shape[1] > 24:
            for c_i in range(min(12, upper_mask.shape[1])):
                ys_c = np.where(upper_mask[:, c_i] > 0)[0]
                if len(ys_c) > 0 and int(np.min(ys_c)) <= 12:
                    upper_mask[:, c_i] = 0
                else:
                    break

        torso_open = cv2.morphologyEx(upper_mask, cv2.MORPH_OPEN, self.kernel_torso_open)
        col_thickness = np.sum(torso_open > 0, axis=0).astype(np.float32)
        if col_thickness.size == 0 or np.max(col_thickness) < 6:
            col_thickness = np.sum(upper_mask > 0, axis=0).astype(np.float32)

        if col_thickness.size >= 5:
            col_smooth = np.convolve(np.pad(col_thickness, (2, 2), mode="edge"), np.ones(5) / 5.0, mode="valid")
        else:
            col_smooth = col_thickness

        max_thick = float(np.max(col_smooth)) if col_smooth.size > 0 else 0.0
        min_torso_thick = max(8.0, max_thick * 0.32)
        peak_col = int(np.argmax(col_smooth)) if col_smooth.size > 0 else 0

        l_idx = peak_col
        gap_cnt = 0
        while l_idx > 0:
            if col_smooth[l_idx - 1] >= min_torso_thick:
                l_idx -= 1
                gap_cnt = 0
            elif gap_cnt < 5 and l_idx - 2 >= 0 and col_smooth[l_idx - 2] >= min_torso_thick:
                l_idx -= 1
                gap_cnt += 1
            else:
                break

        r_idx = peak_col
        gap_cnt = 0
        n_cols = len(col_smooth)
        while r_idx < n_cols - 1:
            if col_smooth[r_idx + 1] >= min_torso_thick:
                r_idx += 1
                gap_cnt = 0
            elif gap_cnt < 5 and r_idx + 2 < n_cols and col_smooth[r_idx + 2] >= min_torso_thick:
                r_idx += 1
                gap_cnt += 1
            else:
                break

        if (r_idx - l_idx + 1) >= 14:
            torso_left_x = bx + int(l_idx)
            torso_right_x = bx + int(r_idx) + 1
        else:
            thick_cols = np.where(col_smooth >= max(6.0, max_thick * 0.25))[0]
            if len(thick_cols) >= 10:
                torso_left_x = bx + int(thick_cols[0])
                torso_right_x = bx + int(thick_cols[-1]) + 1
            else:
                torso_left_x, torso_right_x = bx, bx_end
        torso_width = max(20, torso_right_x - torso_left_x)

        t_x0 = max(0, torso_left_x - bx)
        t_x1 = min(upper_mask.shape[1], torso_right_x - bx)
        left_tail_ext = int(t_x0)
        right_tail_ext = int(upper_mask.shape[1] - t_x1)

        # --- VALÓDI IRÁNYZÁR (chk_lock_lr) ÉS KÉTIRÁNYÚ ORIENTÁCIÓ ---
        try:
            if threading.current_thread() is threading.main_thread():
                lock_lr_active = bool(self.var_lock_lr_direction.get()) and not bool(self.var_bidirectional.get())
            else:
                lock_lr_active = bool((getattr(self, "_run_flags", {}) or {}).get("lock_lr_active", False))
        except (AttributeError, KeyError, TclError, RuntimeError):
            lock_lr_active = False

        if lock_lr_active:
            move_dir = 1.0
        else:
            # Ha nincs rögzítve a Bal->Jobb tengely, és a faroknyúlvány egyértelműen a jobb oldalon van:
            if move_dir == 0.0:
                move_dir = -1.0 if (right_tail_ext > left_tail_ext + 14) else 1.0
            else:
                move_dir = 1.0 if float(move_dir) >= 0.0 else -1.0

        # Ha Bal -> Jobb (+1.0): Faroktő (rump) balra, Orr (snout) jobbra
        # Ha Jobb -> Bal (-1.0): Faroktő (rump) jobbra, Orr (snout) balra
        if move_dir >= 0.0:
            rump_x = float(torso_left_x)
            snout_x = float(torso_right_x - 1)
        else:
            rump_x = float(torso_right_x - 1)
            snout_x = float(torso_left_x)

        span_vector = snout_x - rump_x  # Előjeles vektor a faroktőtől az orrig!
        if abs(span_vector) < 18.0:
            span_vector = 18.0 if move_dir >= 0.0 else -18.0

        torso_crop = upper_mask[:, t_x0:t_x1]
        dist_crop = cv2.distanceTransform((torso_crop > 0).astype(np.uint8), cv2.DIST_L2, 3)

        ty, tx = np.where(torso_crop > 0)
        if len(ty) > 0:
            w_mass = dist_crop[ty, tx] + 0.5
            torso_cx = float(torso_left_x) + float(np.sum(tx * w_mass) / np.sum(w_mass))
            torso_cy = float(np.sum(ty * w_mass) / np.sum(w_mass))
            fallback_y = torso_cy
        else:
            torso_cx = float(torso_left_x + torso_width * 0.5)
            torso_cy = float(by + bh * 0.45)
            fallback_y = torso_cy

        def sample_anatomical_joint(rel_norm, dorsal_bias=0.0, window_frac=0.06):
            # rel_norm = 0.0 (Faroktő) ---> rel_norm = 1.0 (Orrhegy), mindkét irányban helyes!
            gx = int(round(rump_x + rel_norm * span_vector))
            lx = int(np.clip(gx - torso_left_x, 0, max(0, torso_crop.shape[1] - 1)))
            half_w = max(2, int(round(torso_width * window_frac)))
            c0 = max(0, lx - half_w)
            c1 = min(torso_crop.shape[1], lx + half_w + 1)
            sub_m = torso_crop[:, c0:c1]
            sub_d = dist_crop[:, c0:c1]
            ys_s, xs_s = np.where(sub_m > 0)
            if len(ys_s) == 0:
                return (int(np.clip(gx, 0, mw - 1)), int(np.clip(round(fallback_y), 0, mh - 1)))
            weights = sub_d[ys_s, xs_s] + 0.5
            medial_y = float(np.sum(ys_s * weights) / np.sum(weights))
            if dorsal_bias > 0.0:
                dorsal_y = float(np.percentile(ys_s, 18))
                medial_y = (1.0 - dorsal_bias) * medial_y + dorsal_bias * dorsal_y
            elif dorsal_bias < 0.0:
                ventral_y = float(np.percentile(ys_s, 82))
                medial_y = (1.0 + dorsal_bias) * medial_y - dorsal_bias * ventral_y
            return (int(np.clip(gx, 0, mw - 1)), int(np.clip(round(medial_y), 0, mh - 1)))

        tail_base = sample_anatomical_joint(0.03, dorsal_bias=0.0)
        hip_pt = sample_anatomical_joint(0.24, dorsal_bias=0.12)
        spine_mid = sample_anatomical_joint(0.47, dorsal_bias=0.30)
        shoulder_pt = sample_anatomical_joint(0.67, dorsal_bias=0.14)
        head_pt = sample_anatomical_joint(0.85, dorsal_bias=0.16)
        nose_pt = sample_anatomical_joint(0.98, dorsal_bias=-0.22, window_frac=0.035)

        ant_x_a = int(round(rump_x + 0.78 * span_vector))
        ant_x_b = int(round(rump_x + 1.00 * span_vector))
        ax1, ax2 = max(0, min(ant_x_a, ant_x_b)), min(mw, max(ant_x_a, ant_x_b) + 1)
        snout_pitched_down = False
        if ax2 > ax1 and head_pt[1] < mh:
            ant_full = mouse_mask[max(0, head_pt[1]):, ax1:ax2]
            ay_s, ax_s = np.where(ant_full > 0)
            if len(ay_s) >= 8:
                max_ant_y = int(head_pt[1] + np.max(ay_s))
                if max_ant_y >= torso_limit + 4:
                    tip_band = ay_s >= max(0, int(np.percentile(ay_s, 90)) - 2)
                    nose_pt = (
                        int(np.clip(ax1 + round(np.mean(ax_s[tip_band])), 0, mw - 1)),
                        int(np.clip(head_pt[1] + round(np.max(ay_s[tip_band])), 0, mh - 1)),
                    )
                    snout_pitched_down = True
                    crown_pt = sample_anatomical_joint(0.88, dorsal_bias=0.32, window_frac=0.05)
                    if move_dir >= 0:
                        head_pt = (max(crown_pt[0], min(int(snout_x) - 6, nose_pt[0])), crown_pt[1])
                    else:
                        head_pt = (min(crown_pt[0], max(int(snout_x) + 6, nose_pt[0])), crown_pt[1])

        tail_tip = tail_base
        tail_chain = [tail_base]
        if move_dir >= 0 and t_x0 > 8:
            tail_strip = upper_mask[:, :t_x0]
            col_h_tail = np.sum(tail_strip > 0, axis=0)
            t_ys, t_xs = np.where(tail_strip > 0)
            valid_t = (
                (np.abs(t_ys - tail_base[1]) <= 34)
                & (col_h_tail[t_xs] <= max(18, int(max_thick * 0.42)))
                & ((bx + t_xs) >= 4)
            )
            t_ys, t_xs = t_ys[valid_t], t_xs[valid_t]
            if len(t_xs) >= 6:
                min_tx = int(np.min(t_xs))
                if (t_x0 - min_tx) >= 8:
                    pts_t = []
                    for frac in (0.0, 0.35, 0.70):
                        target_x = int(round(min_tx + frac * (t_x0 - min_tx)))
                        band = np.abs(t_xs - target_x) <= 4
                        if np.any(band):
                            pts_t.append((int(bx + target_x), int(round(np.median(t_ys[band])))))
                    if pts_t:
                        tail_tip = pts_t[0]
                        tail_chain = pts_t + [tail_base]
        elif move_dir < 0 and t_x1 < upper_mask.shape[1] - 8:
            tail_strip = upper_mask[:, t_x1:]
            col_h_tail = np.sum(tail_strip > 0, axis=0)
            t_ys, t_xs = np.where(tail_strip > 0)
            valid_t = (
                (np.abs(t_ys - tail_base[1]) <= 34)
                & (col_h_tail[t_xs] <= max(18, int(max_thick * 0.42)))
                & ((bx + t_x1 + t_xs) < mw - 4)
            )
            t_ys, t_xs = t_ys[valid_t], t_xs[valid_t]
            if len(t_xs) >= 6:
                max_tx = int(np.max(t_xs))
                if max_tx >= 8:
                    pts_t = []
                    for frac in (1.0, 0.65, 0.30):
                        target_x = int(round(frac * max_tx))
                        band = np.abs(t_xs - target_x) <= 4
                        if np.any(band):
                            pts_t.append((int(bx + t_x1 + target_x), int(round(np.median(t_ys[band])))))
                    if pts_t:
                        tail_tip = pts_t[0]
                        tail_chain = pts_t + [tail_base]

        def sample_ventral_paw(rel_start, rel_end, parent_joint):
            x_a = int(round(rump_x + rel_start * span_vector))
            x_b = int(round(rump_x + rel_end * span_vector))
            px1 = max(0, min(x_a, x_b))
            px2 = min(mw, max(x_a, x_b) + 1)
            py1 = max(0, parent_joint[1])
            if px2 <= px1 or py1 >= mh:
                return (parent_joint[0], min(mh - 1, parent_joint[1] + 8))
            sub_limb = mouse_mask[py1:, px1:px2]
            ly, lx = np.where(sub_limb > 0)
            if len(ly) < 3:
                return (parent_joint[0], min(mh - 1, parent_joint[1] + 8))
            p92_y = float(np.percentile(ly, 92))
            bottom_band = ly >= max(0, int(p92_y) - 2)
            bx_band = lx[bottom_band]
            by_band = ly[bottom_band]
            if skin_map is not None and skin_map.shape[:2] == (mh, mw):
                skin_weights = np.maximum(0.5, skin_map[py1 + by_band, px1 + bx_band].astype(np.float32))
                paw_x = px1 + int(round(float(np.sum(bx_band * skin_weights) / np.sum(skin_weights))))
            else:
                paw_x = px1 + int(round(np.mean(bx_band)))
            paw_y = py1 + int(round(np.max(by_band)))
            return (int(np.clip(paw_x, 0, mw - 1)), int(np.clip(paw_y, 0, mh - 1)))

        hind_paw_pt = sample_ventral_paw(0.08, 0.44, hip_pt)
        fore_paw_pt = sample_ventral_paw(0.46, 0.74, shoulder_pt)

        if hasattr(self, "hybrid_locator") and getattr(self.hybrid_locator, "is_rodent_pose", False):
            ai_pose = self.hybrid_locator.get_latest_pose_for_bbox(
                bx, by, bw, bh, mw, mh, stream_id=stream_id, frame_idx=frame_idx, max_age=ai_max_age
            )
            if ai_pose is not None:
                ai_nose = ai_pose.get("nose_pt")
                ai_tbase = ai_pose.get("tail_base")
                ai_dir_ok = True
                if ai_nose is not None and ai_tbase is not None:
                    ai_dir = 1.0 if (ai_nose[0] - ai_tbase[0]) >= 0 else -1.0
                    if ai_dir != move_dir:
                        ai_dir_ok = False

                if ai_dir_ok:
                    def _blend_pt(geo_pt, key_name, ai_w=0.35):
                        ap = ai_pose.get(key_name)
                        if ap is None:
                            return geo_pt
                        if abs(ap[0] - geo_pt[0]) > max(35, torso_width * 0.35) or abs(ap[1] - geo_pt[1]) > 32:
                            return geo_pt
                        return (
                            int(np.clip(round((1.0 - ai_w) * geo_pt[0] + ai_w * ap[0]), 0, mw - 1)),
                            int(np.clip(round((1.0 - ai_w) * geo_pt[1] + ai_w * ap[1]), 0, mh - 1)),
                        )

                    tail_base = _blend_pt(tail_base, "tail_base", 0.30)
                    hip_pt = _blend_pt(hip_pt, "hip_pt", 0.35)
                    spine_mid = _blend_pt(spine_mid, "spine_mid", 0.35)
                    shoulder_pt = _blend_pt(shoulder_pt, "shoulder_pt", 0.35)
                    if not snout_pitched_down:
                        head_pt = _blend_pt(head_pt, "head_pt", 0.35)
                        nose_pt = _blend_pt(nose_pt, "nose_pt", 0.35)

                    # Paw-Specialized AI Locking (Forepaw & Hindpaw):
                    # Prioritize deep neural network detections for paws even when dipping below ladder rungs.
                    def _blend_paw(geo_pt, key_name, parent_joint):
                        ap = ai_pose.get(key_name)
                        if ap is None:
                            return geo_pt
                        conf = float(ai_pose.get(key_name + "_conf", 0.5))
                        dx = abs(ap[0] - parent_joint[0])
                        dy = ap[1] - parent_joint[1]
                        # Verify anatomically viable limb reach from parent joint
                        if dx > max(48, torso_width * 0.48) or dy < -10 or dy > 95:
                            return geo_pt
                        # When the trained AI detects a paw slip below the fault line that OpenCV missed,
                        # or when AI confidence is high, trust the trained AI keypoint directly.
                        f_y_at_ap = int(fault_curve[int(np.clip(ap[0], 0, len(fault_curve) - 1))])
                        if ap[1] >= f_y_at_ap + 4 and geo_pt[1] < f_y_at_ap and conf >= 0.35:
                            ai_w = 0.92
                        elif conf >= 0.50:
                            ai_w = 0.85
                        elif conf >= 0.30:
                            ai_w = 0.70
                        else:
                            ai_w = 0.45
                        return (
                            int(np.clip(round((1.0 - ai_w) * geo_pt[0] + ai_w * ap[0]), 0, mw - 1)),
                            int(np.clip(round((1.0 - ai_w) * geo_pt[1] + ai_w * ap[1]), 0, mh - 1)),
                        )

                    hind_paw_pt = _blend_paw(hind_paw_pt, "hind_paw_pt", hip_pt)
                    fore_paw_pt = _blend_paw(fore_paw_pt, "fore_paw_pt", shoulder_pt)
                    if tail_chain:
                        tail_chain[-1] = tail_base

        knee_offset = int(-6 * move_dir)
        elbow_offset = int(-4 * move_dir)
        hind_knee_pt = (
            int(np.clip(round(0.52 * hip_pt[0] + 0.48 * hind_paw_pt[0] + knee_offset), 0, mw - 1)),
            int(np.clip(round(0.45 * hip_pt[1] + 0.55 * hind_paw_pt[1]), 0, mh - 1)),
        )
        fore_elbow_pt = (
            int(np.clip(round(0.52 * shoulder_pt[0] + 0.48 * fore_paw_pt[0] + elbow_offset), 0, mw - 1)),
            int(np.clip(round(0.45 * shoulder_pt[1] + 0.55 * fore_paw_pt[1]), 0, mh - 1)),
        )

        spine_chain = [tail_base, hip_pt, spine_mid, shoulder_pt, head_pt, nose_pt]

        head_pitch_down = bool(snout_pitched_down)
        if nose_pt[1] - shoulder_pt[1] >= 8 and head_pt[1] - spine_mid[1] >= 6:
            head_pitch_down = True

        return {
            "torso_left_x": int(torso_left_x),
            "torso_right_x": int(torso_right_x),
            "torso_width": int(torso_width),
            "torso_cx": float(torso_cx),
            "torso_cy": float(torso_cy),
            "move_dir": float(move_dir),
            "tail_tip": tail_tip,
            "tail_base": tail_base,
            "tail_chain": tail_chain,
            "hip_pt": hip_pt,
            "spine_mid": spine_mid,
            "shoulder_pt": shoulder_pt,
            "head_pt": head_pt,
            "nose_pt": nose_pt,
            "hind_knee_pt": hind_knee_pt,
            "hind_paw_pt": hind_paw_pt,
            "fore_elbow_pt": fore_elbow_pt,
            "estimated_joints": ("hind_knee_pt", "fore_elbow_pt"),  # interpolated between hip/shoulder and paw, not detected
            "fore_paw_pt": fore_paw_pt,
            "spine_chain": spine_chain,
            "head_pitch_down": bool(head_pitch_down),
        }


    @staticmethod
    def _draw_rodent_skeleton(disp, anat, offset_x=0, offset_y=0):
        if anat is None:
            return
        ox, oy = int(offset_x), int(offset_y)

        def sh(pt):
            return (int(pt[0]) + ox, int(pt[1]) + oy)

        t_chain = anat.get("tail_chain")
        if t_chain and len(t_chain) >= 2:
            t_pts = [sh(pt) for pt in t_chain]
            for i_t in range(len(t_pts) - 1):
                if t_pts[i_t] != t_pts[i_t + 1]:
                    cv2.line(disp, t_pts[i_t], t_pts[i_t + 1], (175, 180, 190), 2, cv2.LINE_AA)
            for pt_t in t_pts[:-1]:
                cv2.circle(disp, pt_t, 3, (165, 170, 180), -1, cv2.LINE_AA)

        if "hip_pt" in anat and "hind_paw_pt" in anat:
            p_hip, p_hpaw = sh(anat["hip_pt"]), sh(anat["hind_paw_pt"])
            if "hind_knee_pt" in anat:
                p_hknee = sh(anat["hind_knee_pt"])
                cv2.line(disp, p_hip, p_hknee, (0, 140, 255), 1, cv2.LINE_AA)
                cv2.line(disp, p_hknee, p_hpaw, (0, 140, 255), 1, cv2.LINE_AA)
                cv2.circle(disp, p_hknee, 3, (0, 165, 255), 1, cv2.LINE_AA)  # hollow: estimated, not detected
            else:
                cv2.line(disp, p_hip, p_hpaw, (0, 140, 255), 2, cv2.LINE_AA)
            cv2.circle(disp, p_hpaw, 4, (0, 100, 255), -1, cv2.LINE_AA)
            cv2.circle(disp, p_hpaw, 4, (20, 20, 20), 1, cv2.LINE_AA)

        if "shoulder_pt" in anat and "fore_paw_pt" in anat:
            p_sh, p_fpaw = sh(anat["shoulder_pt"]), sh(anat["fore_paw_pt"])
            if "fore_elbow_pt" in anat:
                p_felb = sh(anat["fore_elbow_pt"])
                cv2.line(disp, p_sh, p_felb, (80, 255, 160), 1, cv2.LINE_AA)
                cv2.line(disp, p_felb, p_fpaw, (80, 255, 160), 1, cv2.LINE_AA)
                cv2.circle(disp, p_felb, 3, (80, 255, 160), 1, cv2.LINE_AA)  # hollow: estimated, not detected
            else:
                cv2.line(disp, p_sh, p_fpaw, (80, 255, 160), 2, cv2.LINE_AA)
            cv2.circle(disp, p_fpaw, 4, (0, 230, 140), -1, cv2.LINE_AA)
            cv2.circle(disp, p_fpaw, 4, (20, 20, 20), 1, cv2.LINE_AA)

        chain = anat.get("spine_chain")
        if not chain:
            chain = [
                anat.get("tail_base", (0, 0)),
                anat.get("hip_pt", (0, 0)),
                anat.get("shoulder_pt", (0, 0)),
                anat.get("nose_pt", (0, 0)),
            ]
        pts_global = [sh(pt) for pt in chain]
        for i_p in range(len(pts_global) - 1):
            if pts_global[i_p] == pts_global[i_p + 1]:
                continue
            cv2.line(disp, pts_global[i_p], pts_global[i_p + 1], (255, 225, 0), 2, cv2.LINE_AA)

        joint_styles = [
            ("tail_base", (200, 200, 200), 4),
            ("hip_pt", (0, 165, 255), 5),
            ("spine_mid", (255, 200, 0), 4),
            ("shoulder_pt", (0, 255, 255), 5),
            ("head_pt", (255, 120, 255), 4),
            ("nose_pt", (255, 0, 255), 5),
        ]
        for j_key, j_col, j_rad in joint_styles:
            if j_key in anat:
                pt_g = sh(anat[j_key])
                cv2.circle(disp, pt_g, j_rad, j_col, -1, cv2.LINE_AA)
                cv2.circle(disp, pt_g, j_rad, (20, 20, 20), 1, cv2.LINE_AA)


    def _anatomical_dip_mask(
        self, mouse_mask, fault_y_or_curve, bbox, previous_bbox, inv_ladder_mask, anatomy=None, below_fault=None
    ):
        mh, mw = mouse_mask.shape[:2]
        if isinstance(fault_y_or_curve, np.ndarray) and fault_y_or_curve.ndim == 1:
            fault_curve = np.clip(fault_y_or_curve[:mw], 0, mh - 1).astype(np.int32)
        else:
            fault_curve = np.full(mw, int(fault_y_or_curve), dtype=np.int32)

        if anatomy is None:
            anatomy = self._extract_rodent_anatomy(mouse_mask, fault_curve, bbox, previous_bbox)
        if anatomy is None:
            return mouse_mask

        t_left = anatomy["torso_left_x"]
        t_right = anatomy["torso_right_x"]
        move_dir = anatomy["move_dir"]

        if move_dir >= 0:
            active_x1 = max(0, t_left - 4)
            active_x2 = min(mw, t_right + 12)
        else:
            active_x1 = max(0, t_left - 12)
            active_x2 = min(mw, t_right + 4)

        spotlight = np.zeros_like(mouse_mask)
        if active_x2 > active_x1:
            spotlight[:, active_x1:active_x2] = 255

        if below_fault is None:
            rows = np.arange(mh, dtype=np.int32)[:, None]
            below_fault = (rows >= fault_curve[None, :]).astype(np.uint8) * 255
        paw_zone = cv2.bitwise_and(mouse_mask, cv2.bitwise_and(spotlight, below_fault))

        # Reinforce paw_zone with trained AI pose keypoints when a paw dips below the fault curve
        if getattr(self, "hybrid_locator", None) is not None and getattr(self.hybrid_locator, "is_rodent_pose", False):
            for p_parent, p_paw in (("shoulder_pt", "fore_paw_pt"), ("hip_pt", "hind_paw_pt")):
                pt_paw = anatomy.get(p_paw)
                pt_par = anatomy.get(p_parent)
                if pt_paw is not None and pt_par is not None:
                    px_k, py_k = int(np.clip(pt_paw[0], 0, mw - 1)), int(np.clip(pt_paw[1], 0, mh - 1))
                    f_y_k = int(fault_curve[px_k])
                    if py_k >= f_y_k + 6 and active_x1 <= px_k <= active_x2:
                        ai_limb = np.zeros_like(mouse_mask)
                        cv2.line(ai_limb, (int(pt_par[0]), int(pt_par[1])), (px_k, py_k), 255, 6, cv2.LINE_AA)
                        cv2.circle(ai_limb, (px_k, py_k), 4, 255, -1)
                        paw_zone = cv2.bitwise_or(paw_zone, cv2.bitwise_and(ai_limb, below_fault))

        gated_mask = cv2.bitwise_and(
            mouse_mask, cv2.bitwise_or(cv2.bitwise_not(below_fault), paw_zone)
        )
        if np.any(paw_zone):
            gated_mask = cv2.bitwise_or(gated_mask, paw_zone)
        return gated_mask


    def _check_real_dip_below_line(
        self, final_mouse_mask, fault_y_or_curve, crop=None, bbox=None,
        previous_bbox=None, inv_ladder_mask=None, move_dir=1.0, return_meta=False,
        skin_map=None, valid_x_bounds=None, base_gray=None,
        gray=None, gray_eff=None, stream_id=None, frame_idx=None, ai_max_age=None
    ):
        mh, mw = final_mouse_mask.shape[:2]
        if isinstance(fault_y_or_curve, np.ndarray) and fault_y_or_curve.ndim == 1:
            fault_curve = np.clip(fault_y_or_curve[:mw], 0, mh - 1).astype(np.int32)
        else:
            fault_curve = np.full(mw, int(fault_y_or_curve), dtype=np.int32)

        if skin_map is None and crop is not None:
            skin_map = self._compute_skin_chromaticity(crop)

        anatomy = self._extract_rodent_anatomy(
            final_mouse_mask, fault_curve, bbox, previous_bbox=previous_bbox,
            move_dir=move_dir, crop=crop, skin_map=skin_map, stream_id=stream_id,
            frame_idx=frame_idx, ai_max_age=ai_max_age
        )
        row_grid = np.arange(mh, dtype=np.int32)[:, None]
        below_fault = (row_grid >= fault_curve[None, :mw]).astype(np.uint8) * 255

        if crop is not None and bbox is not None:
            gated_mouse_mask = self._anatomical_dip_mask(
                final_mouse_mask, fault_curve, bbox, previous_bbox, inv_ladder_mask,
                anatomy=anatomy, below_fault=below_fault
            )
        else:
            gated_mouse_mask = final_mouse_mask

        below_mask = below_fault.copy() if valid_x_bounds is not None else below_fault
        if valid_x_bounds is not None:
            vx1, vx2 = max(0, int(valid_x_bounds[0])), min(mw, int(valid_x_bounds[1]))
            if vx1 > 0:
                below_mask[:, :vx1] = 0
            if vx2 < mw:
                below_mask[:, vx2:] = 0
        below_zone = cv2.bitwise_and(gated_mouse_mask, below_mask)

        empty_meta = {
            "dlc_part": "MELLSŐ LÁB (Lábhiba)",
            "dlc_code": "PAW",
            "dlc_subcode": "FOREPAW",
            "rel_pos_norm": 0.5,
            "paw_skin_score": 0.0,
            "head_pitch_down": False,
            "anatomy": anatomy,
        }
        if cv2.countNonZero(below_zone) < 12:
            if return_meta:
                return False, 0, 0, 1.0, 0.0, empty_meta
            return False, 0, 0, 1.0, 0.0

        crop_g = gray
        if crop_g is None and crop is not None:
            crop_g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop

        if gray_eff is None and crop_g is not None:
            if skin_map is not None:
                gray_eff = np.clip(crop_g.astype(np.float32) - 1.8 * skin_map, 0, 255).astype(np.uint8)
            else:
                gray_eff = crop_g

        sub_contours, _ = cv2.findContours(below_zone, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best_candidate = None
        best_priority_score = float("-inf")

        t_left = anatomy["torso_left_x"] if anatomy else (bbox[0] if bbox else 0)
        t_width = max(22.0, float(anatomy["torso_width"] if anatomy else (bbox[2] if bbox else 60)))
        eff_dir = anatomy["move_dir"] if anatomy else move_dir
        head_pitch = anatomy["head_pitch_down"] if anatomy else False

        for sc in sub_contours:
            c_area = cv2.contourArea(sc)
            if c_area < 14:
                continue
            sx, sy, sw, sh = cv2.boundingRect(sc)
            if sw > sh * 2.2:
                continue

            pts = sc.reshape(-1, 2)
            xs = np.clip(pts[:, 0], 0, mw - 1)
            ys = pts[:, 1]
            depths = ys - fault_curve[xs]
            max_idx = int(np.argmax(depths))
            depth_val = int(depths[max_idx])
            if depth_val < 7:
                continue

            dip_x_local = int(xs[max_idx])
            dip_y_local = int(ys[max_idx])

            skin_score = 0.0
            tip_skin_score = 0.0
            ty1_tip = max(sy, dip_y_local - 5)
            ty2_tip = min(mh, dip_y_local + 3)
            tx1_tip = max(0, dip_x_local - 4)
            tx2_tip = min(mw, dip_x_local + 5)
            if skin_map is not None:
                patch_skin = skin_map[sy:min(mh, sy + sh), sx:min(mw, sx + sw)]
                if patch_skin.size > 0:
                    skin_score = float(np.percentile(patch_skin, 80))
                tip_skin_patch = skin_map[ty1_tip:ty2_tip, tx1_tip:tx2_tip]
                if tip_skin_patch.size > 0:
                    tip_skin_score = float(np.percentile(tip_skin_patch, 80))
                    skin_score = 0.65 * tip_skin_score + 0.35 * skin_score

            if crop_g is not None:
                sub_mask_sc = below_zone[sy:min(mh, sy + sh), sx:min(mw, sx + sw)] > 0
                ref_g_img = gray_eff if gray_eff is not None else crop_g
                patch_g = ref_g_img[sy:min(mh, sy + sh), sx:min(mw, sx + sw)]
                pix_g = patch_g[sub_mask_sc] if np.any(sub_mask_sc) else patch_g.reshape(-1)
                if pix_g.size > 0 and skin_score < 12.0:
                    p10_g = float(np.percentile(pix_g, 10))
                    p50_g = float(np.percentile(pix_g, 50))
                    if depth_val <= 14 and (p10_g > 78.0 or p50_g > 120.0):
                        continue
                    if skin_score < 8.5 and p10_g > 92.0:
                        continue

                # Verify that the actual dip tip is not empty bright background
                tip_g_patch = ref_g_img[ty1_tip:ty2_tip, tx1_tip:tx2_tip]
                if tip_g_patch.size > 0 and tip_skin_score < 11.5:
                    if float(np.percentile(tip_g_patch, 25)) > 142.0:
                        continue

                if base_gray is not None:
                    if depth_val <= 16 and skin_score < 12.5:
                        py1, py2 = max(8, sy - 2), min(mh - 8, sy + sh + 2)
                        px1, px2 = max(0, sx - 3), min(mw, sx + sw + 3)
                        if (py2 - py1) >= 4 and (px2 - px1) >= 4:
                            cur_p = crop_g[py1:py2, px1:px2].astype(np.float32)
                            best_rung_mad = 999.0
                            for dy_test in range(-8, 3):
                                by1, by2 = py1 + dy_test, py2 + dy_test
                                if 0 <= by1 and by2 <= mh:
                                    bg_p = base_gray[by1:by2, px1:px2].astype(np.float32)
                                    mad = float(np.mean(np.abs(cur_p - bg_p)))
                                    if mad < best_rung_mad:
                                        best_rung_mad = mad
                            if best_rung_mad < 20.0:
                                continue

                    # Check the lower tip region specifically so upper body pixels above the rung
                    # or hallucinated AI keypoints in static background cannot mask a static tip
                    tpy1 = max(8, max(sy, dip_y_local - 6))
                    tpy2 = min(mh - 8, dip_y_local + 3)
                    tpx1 = max(0, dip_x_local - 5)
                    tpx2 = min(mw, dip_x_local + 6)
                    if (tpy2 - tpy1) >= 4 and (tpx2 - tpx1) >= 4:
                        cur_tip = crop_g[tpy1:tpy2, tpx1:tpx2].astype(np.float32)
                        best_tip_mad = 999.0
                        for dy_test in range(-14, 5):
                            by1, by2 = tpy1 + dy_test, tpy2 + dy_test
                            if 0 <= by1 and by2 <= mh:
                                for dx_test in (-3, 0, 3):
                                    bx1, bx2 = tpx1 + dx_test, tpx2 + dx_test
                                    if 0 <= bx1 and bx2 <= mw:
                                        bg_tip = base_gray[by1:by2, bx1:bx2].astype(np.float32)
                                        mad_t = float(np.mean(np.abs(cur_tip - bg_tip)))
                                        if mad_t < best_tip_mad:
                                            best_tip_mad = mad_t
                        if best_tip_mad < 18.5 or (best_tip_mad < 24.0 and tip_skin_score < 12.0 and depth_val <= 18):
                            continue

            if gray_eff is not None:
                f_y_at_dip = int(fault_curve[dip_x_local])
                cy1, cy2 = max(0, f_y_at_dip - 10), min(mh, f_y_at_dip + 1)
                cx1, cx2 = max(0, dip_x_local - 5), min(mw, dip_x_local + 6)
                if cy2 > cy1 and cx2 > cx1:
                    cross_band = gray_eff[cy1:cy2, cx1:cx2]
                    row_min_g = np.min(cross_band, axis=1)
                    neck_max_g = int(np.max(row_min_g))
                    if neck_max_g > 175:
                        if skin_score < 14.0 or float(np.percentile(row_min_g, 55)) > 170.0:
                            continue

            top_pts_x = xs[ys <= (np.min(ys) + max(2, int(sh * 0.35)))]
            top_w = float(np.max(top_pts_x) - np.min(top_pts_x) + 1) if len(top_pts_x) > 0 else float(sw)
            aspect = max(float(sw), top_w) / max(1.0, float(sh))

            # In Left-to-Right locomotion, anterior (head/forelimb) is strictly towards right (+X)
            if eff_dir >= 0:
                rel_pos_norm = float(np.clip((dip_x_local - t_left) / max(1.0, float(t_width)), 0.0, 1.0))
            else:
                rel_pos_norm = float(np.clip(((t_left + t_width) - dip_x_local) / max(1.0, float(t_width)), 0.0, 1.0))

            nose_is_dipping_here = False
            if anatomy is not None and "nose_pt" in anatomy:
                nx, ny = anatomy["nose_pt"]
                if abs(nx - dip_x_local) <= 18 and ny >= int(fault_curve[np.clip(nx, 0, mw - 1)]) - 1:
                    nose_is_dipping_here = True

            if nose_is_dipping_here and rel_pos_norm >= 0.80:
                part_label, part_code = "ORR (Exploráció)", "NOSE"
            else:
                part_label, part_code = DLCAddonManager.classify_dip_with_anatomy(
                    dip_x_local, dip_y_local, anatomy, rel_pos_norm, aspect, float(depth_val),
                    skin_score=skin_score, head_pitch_down=head_pitch, move_dir=eff_dir
                )

            type_bonus = (20.0 if depth_val < 14 else 60.0) if part_code == "PAW" else (10.0 if part_code == "NOSE" else 0.0)
            priority_score = type_bonus + float(depth_val) + 0.15 * skin_score

            if priority_score > best_priority_score:
                best_priority_score = priority_score
                part_subcode = DLCAddonManager.resolve_limb_subtype(part_code, part_label)
                cand_anat = None
                if anatomy is not None:
                    cand_anat = dict(anatomy)
                    if "spine_chain" in anatomy and anatomy["spine_chain"]:
                        cand_anat["spine_chain"] = list(anatomy["spine_chain"])
                    dip_pt_local = (int(dip_x_local), int(dip_y_local))
                    if part_subcode == "NOSE":
                        cand_anat["nose_pt"] = dip_pt_local
                        if cand_anat.get("spine_chain"):
                            cand_anat["spine_chain"][-1] = dip_pt_local
                    elif part_subcode == "FOREPAW":
                        cand_anat["fore_paw_pt"] = dip_pt_local
                        sh_pt = cand_anat.get("shoulder_pt", dip_pt_local)
                        cand_anat["fore_elbow_pt"] = (
                            int(round(0.52 * sh_pt[0] + 0.48 * dip_pt_local[0] - 4 * eff_dir)),
                            int(round(0.45 * sh_pt[1] + 0.55 * dip_pt_local[1])),
                        )
                    elif part_subcode == "HINDPAW":
                        cand_anat["hind_paw_pt"] = dip_pt_local
                        hp_pt = cand_anat.get("hip_pt", dip_pt_local)
                        cand_anat["hind_knee_pt"] = (
                            int(round(0.52 * hp_pt[0] + 0.48 * dip_pt_local[0] - 6 * eff_dir)),
                            int(round(0.45 * hp_pt[1] + 0.55 * dip_pt_local[1])),
                        )
                    elif part_subcode == "HIND_TAIL":
                        cand_anat["tail_base"] = dip_pt_local

                meta = {
                    "dlc_part": part_label,
                    "dlc_code": part_code,
                    "dlc_subcode": part_subcode,
                    "rel_pos_norm": float(rel_pos_norm),
                    "paw_skin_score": float(skin_score),
                    "head_pitch_down": bool(head_pitch or nose_is_dipping_here),
                    "torso_left_x": int(t_left),
                    "torso_width": int(t_width),
                    "move_dir": float(eff_dir),
                    "anatomy": cand_anat,
                }
                best_candidate = (True, dip_x_local, dip_y_local, aspect, float(depth_val), meta)

        if best_candidate is None:
            if return_meta:
                return False, 0, 0, 1.0, 0.0, empty_meta
            return False, 0, 0, 1.0, 0.0

        if return_meta:
            return best_candidate
        return best_candidate[:5]


    def _generate_heatmap_image(
        self, base_frame, trajectory_pts, valid_dips, title_text,
        blend_alpha=0.48, draw_dip_circles_red=False
    ):
        h, w = base_frame.shape[:2]
        acc = np.zeros((h, w), dtype=np.float32)

        if (
            trajectory_pts
            and isinstance(trajectory_pts[0], (tuple, list))
            and len(trajectory_pts[0]) >= 3
            and isinstance(trajectory_pts[0][0], (int, float, np.number))
        ):
            runs_trajectories = [trajectory_pts]
        else:
            runs_trajectories = trajectory_pts if trajectory_pts else []

        for traj in runs_trajectories:
            for pt in traj:
                px, py = int(pt[0]), int(pt[1])
                if 0 <= px < w and 0 <= py < h:
                    cv2.circle(acc, (px, py), 18, 1.0, -1)

        for d in valid_dips:
            dx, dy = int(d.get("zone_x", d["x"])), int(d.get("summary_y", d["y"]))
            if 0 <= dx < w and 0 <= dy < h:
                cv2.circle(acc, (dx, dy), 26, 3.5, -1)

        if np.max(acc) > 0:
            # Háttérszálból (export) hívódik: Tk változó helyett a pillanatképet használjuk
            use_gpu_hm = bool((getattr(self, "_run_flags", {}) or {}).get("use_gpu", False))
            if self.gpu_available and use_gpu_hm:
                try:
                    u_acc = cv2.UMat(acc)
                    u_blur = cv2.GaussianBlur(u_acc, (51, 51), 0)
                    acc = u_blur.get()
                except Exception:
                    acc = cv2.GaussianBlur(acc, (51, 51), 0)
            else:
                acc = cv2.GaussianBlur(acc, (51, 51), 0)

            norm = cv2.normalize(acc, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            color_hm = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
            mask = norm > 12
            result = base_frame.copy()
            blended = cv2.addWeighted(base_frame, 1.0 - blend_alpha, color_hm, blend_alpha, 0)
            result[mask] = blended[mask]
        else:
            result = base_frame.copy()

        all_segments = []
        all_positive_speeds = []

        for traj in runs_trajectories:
            if len(traj) < 2:
                continue
            raw_speeds = []
            pts_pairs = []
            for i in range(1, len(traj)):
                x0, y0, t0 = traj[i - 1][:3]
                x1, y1, t1 = traj[i][:3]
                dt = t1 - t0
                dist = float(np.hypot(x1 - x0, y1 - y0))
                spd = dist / dt if dt > 0.0001 else 0.0
                raw_speeds.append(spd)
                pts_pairs.append(((int(x0), int(y0)), (int(x1), int(y1))))

            smoothed = []
            for i in range(len(raw_speeds)):
                w_slice = raw_speeds[max(0, i - 1):min(len(raw_speeds), i + 2)]
                s_val = float(sum(w_slice) / len(w_slice))
                smoothed.append(s_val)
                if s_val > 2.0:
                    all_positive_speeds.append(s_val)

            for pair, s_val in zip(pts_pairs, smoothed, strict=False):
                all_segments.append((pair[0], pair[1], s_val))

        v_ref = max(float(np.percentile(all_positive_speeds, 90)), 15.0) if all_positive_speeds else 100.0

        for p0, p1, _ in all_segments:
            cv2.line(result, p0, p1, (20, 20, 20), 6, cv2.LINE_AA)

        for p0, p1, spd in all_segments:
            ratio = min(1.0, max(0.0, spd / v_ref))
            # Colorblind-safe (deuteranopia/protanopia friendly) progression:
            # Slow (0.0): Deep Magenta/Red (BGR: 90, 30, 235)
            # Mid  (0.5): High-luminance Amber/Yellow (BGR: 0, 215, 255)
            # Fast (1.0): Bright Cyan/Teal (BGR: 255, 235, 30)
            if ratio < 0.5:
                r_norm = ratio * 2.0
                b_c = int(90 * (1.0 - r_norm))
                g_c = int(30 + 185 * r_norm)
                r_c = int(235 + 20 * r_norm)
            else:
                r_norm = (ratio - 0.5) * 2.0
                b_c = int(255 * r_norm)
                g_c = int(215 + 20 * r_norm)
                r_c = int(255 * (1.0 - 0.88 * r_norm))
            cv2.line(result, p0, p1, (b_c, g_c, r_c), 3, cv2.LINE_AA)

        for idx, d in enumerate(valid_dips, start=1):
            dx, dy, d_sec = int(d.get("zone_x", d["x"])), int(d.get("summary_y", d["y"])), d["sec"]
            short_code = d.get("dlc_code", "")
            tag_suffix = f"[{short_code}]" if short_code else ""
            if draw_dip_circles_red:
                cv2.circle(result, (dx, dy), 14, (255, 255, 255), 3)
                cv2.circle(result, (dx, dy), 12, (0, 0, 255), 2)
                cv2.putText(
                    result, f"#{idx}{tag_suffix} ({d_sec:.2f}s)", (dx - 30, dy + 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 220), 2
                )
            else:
                cv2.circle(result, (dx, dy), 12, (20, 20, 20), 3)
                cv2.circle(result, (dx, dy), 10, (255, 255, 255), 2)
                cv2.putText(
                    result, f"#{idx}{tag_suffix}", (dx - 15, dy - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2
                )

        if title_text:
            cv2.putText(
                result, title_text, (25, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.56,
                (20, 20, 220) if draw_dip_circles_red else (255, 255, 255), 2
            )

        leg_x = max(25, w - 330)
        cv2.rectangle(result, (leg_x - 10, 12), (w - 15, 52), (15, 23, 42), -1)
        cv2.putText(result, "Path:", (leg_x, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
        cv2.putText(result, "SLOW (Warm)", (leg_x + 56, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (90, 60, 255), 2)
        cv2.putText(result, "->", (leg_x + 165, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 215, 255), 1)
        cv2.putText(result, "FAST (Cyan)", (leg_x + 195, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 235, 30), 2)

        return result



    def execute_parallel_processing(self, video_data, roi_data, max_workers):
        lock = threading.Lock()
        total_videos = len(video_data)
        if not hasattr(self, "_pending_overhead_results"):
            self._pending_overhead_results = []

        roi_cfg = ROIConfig.from_sequence(roi_data)
        (
            rx, ry, rw, rh, left_gate_x, right_gate_x, dark_t, diff_t,
            ladder_t, fault_pct, z_active, kin_active,
            dip_cooldown_sec, dip_min_dist_px, _gate_dist_cm, px_per_cm,
            frame_stride, use_gpu, use_kalman, bidirectional,
            proto_runs_cfg, lock_lr
        ) = roi_cfg
        target_runs = roi_cfg.target_runs

        gpu_active = bool(use_gpu and self.gpu_available)
        try:
            cv2.ocl.setUseOpenCL(gpu_active)
        except (cv2.error, AttributeError) as e:
            logger.debug("OpenCL configuration skipped: %s", e)

        prev_cv_threads = None
        try:
            prev_cv_threads = cv2.getNumThreads()
            cpu_cores = os.cpu_count() or 4
            cv2.setNumThreads(max(1, cpu_cores // max(1, min(max_workers, total_videos))))
        except (cv2.error, AttributeError) as e:
            logger.debug("OpenCV thread limit configuration skipped: %s", e)

        run_flags_snap = getattr(self, "_run_flags", {}) or {}
        use_yolo_fusion = bool(run_flags_snap.get("use_yolo_fusion", True))
        moving_camera_mode = bool(run_flags_snap.get("moving_camera", False))
        hotpad_mode = bool(run_flags_snap.get("hotpad_mode", False))
        hotpad_cutoff = float(run_flags_snap.get("hotpad_cutoff_sec", 30.0))
        hotpad_use_dlc = bool(run_flags_snap.get("hotpad_use_dlc", True))

        gpu_tag = f"GPU: {self.gpu_device_name} (Active)" if gpu_active else "GPU: Inactive (CPU Mode)"
        eff_workers = min(max_workers, 2) if moving_camera_mode else max_workers
        self.log(
            f"\n[Workstation Engine Started] Videos: {total_videos} | Workers: {eff_workers} | "
            f"Stride: {frame_stride or 'auto'} | Protocol Target: {target_runs} Runs ({'L<->R' if (bidirectional and not lock_lr) else 'L->R'}) | "
            f"Scale: {px_per_cm:.2f} px/cm | {gpu_tag}"
        )

        # Pair queued overhead (*felulrol*) videos with side moving-camera videos in same directory when possible
        side_by_dir = {}
        for it in video_data:
            if not _is_overhead_video_name(it.get("name", "")):
                d_it = os.path.dirname(os.path.abspath(it["path"]))
                side_by_dir.setdefault(d_it, []).append(it)
        ov_pair_id = {}
        if moving_camera_mode:
            for it in video_data:
                if _is_overhead_video_name(it.get("name", "")):
                    d_it = os.path.dirname(os.path.abspath(it["path"]))
                    cands = side_by_dir.get(d_it, [])
                    if len(cands) == 1:
                        ov_pair_id[it["uid"]] = cands[0]["id"]
                    elif cands:
                        stem_ov = os.path.splitext(it.get("name", ""))[0]
                        ov_nums = re.findall(r"\d+", stem_ov)
                        matched = next((c["id"] for c in cands if ov_nums and re.findall(r"\d+", c["name"]) == ov_nums), cands[0]["id"])
                        ov_pair_id[it["uid"]] = matched
                    else:
                        ov_pair_id[it["uid"]] = it["id"]

        def process_single_video(item):
            if not self.is_running:
                return
            try:
                self._process_single_video_impl(
                    item, lock, total_videos, roi_data, roi_cfg, target_runs,
                    rx, ry, rw, rh, left_gate_x, right_gate_x, dark_t, diff_t,
                    ladder_t, fault_pct, z_active, kin_active, dip_cooldown_sec,
                    dip_min_dist_px, _gate_dist_cm, px_per_cm, frame_stride,
                    use_gpu, use_kalman, bidirectional, lock_lr, use_yolo_fusion,
                    moving_camera_mode, hotpad_mode, hotpad_cutoff, hotpad_use_dlc,
                    video_data, ov_pair_id,
                )
            except Exception as exc:
                uid = item.get("uid", "")
                logger.exception("Unhandled error analyzing %s", item.get("name", uid))
                self.log(f"[Error] {item.get('name', uid)}: {exc}")
                if uid:
                    self.update_row_status(uid, "Error")
                self.increment_progress(total_videos)

        try:
            with ThreadPoolExecutor(max_workers=eff_workers) as executor:
                list(executor.map(process_single_video, video_data))
        except Exception as exc:
            logger.exception("Parallel execution failed")
            self.log(f"[Execution Error] {exc}")
        finally:
            if prev_cv_threads is not None:
                try:
                    cv2.setNumThreads(prev_cv_threads)
                except (cv2.error, AttributeError) as e:
                    logger.debug("OpenCV thread count restore skipped: %s", e)

        if not self.is_running:
            self.pending_results.clear()
            self._pending_overhead_results.clear()
            try:
                self._post_ui(self.reset_ui)
            except (RuntimeError, TclError):
                pass
            return

        run_flags = getattr(self, "_run_flags", {}) or {}
        if run_flags.get("hotpad_mode", False):
            try:
                if self.is_running and self.pending_results and run_flags.get("enable_review", True):
                    self._post_ui(self.open_hotpad_review_window)
                elif self.is_running and self.pending_results:
                    self._post_ui(self.finalize_and_export_all)
                else:
                    self._post_ui(self.reset_ui)
            except (RuntimeError, TclError):
                if self.is_running and self.pending_results:
                    self.finalize_and_export_all()
            return

        static_ladder_results = [
            r for r in self.pending_results
            if not r.get("moving_camera") and r.get("mode") != "hotpad"
        ]
        if static_ladder_results:
            if run_flags.get("dlc_superanimal", False):
                self.dlc_addon.classify_dips_with_superanimal(static_ladder_results)
            if run_flags.get("dlc_export_train", False):
                self.dlc_addon.export_training_dataset(
                    static_ladder_results, os.path.join(self.output_base_dir, "DLC_Tanitokepek_Export")
                )

        total_dips_found = sum(len(r["dips"]) for res in self.pending_results for r in res["runs"])
        has_any_export = bool(self.pending_results or self._pending_overhead_results)
        try:
            if self.is_running and run_flags.get("enable_review", True) and total_dips_found > 0:
                self._post_ui(self.open_review_window)
            elif self.is_running and has_any_export:
                self._post_ui(self.finalize_and_export_all)
            else:
                self._post_ui(self.reset_ui)
        except (RuntimeError, TclError):
            if self.is_running and has_any_export:
                self.finalize_and_export_all()


    def _process_single_video_impl(
        self, item, lock, total_videos, roi_data, roi_cfg, target_runs,
        rx, ry, rw, rh, left_gate_x, right_gate_x, dark_t, diff_t,
        ladder_t, fault_pct, z_active, kin_active, dip_cooldown_sec,
        dip_min_dist_px, _gate_dist_cm, px_per_cm, frame_stride,
        use_gpu, use_kalman, bidirectional, lock_lr, use_yolo_fusion,
        moving_camera_mode, hotpad_mode, hotpad_cutoff, hotpad_use_dlc,
        video_data, ov_pair_id,
    ):
            if not self.is_running:
                return

            uid = item["uid"]
            self.hybrid_locator.reset_stream(uid)
            video_path = item["path"]
            video_name = item["name"]
            animal_id = item["id"]

            if hotpad_mode:
                if hpe is None:
                    self.log("[Hotpad Error] hotpad_engine module is missing.")
                    self.update_row_status(uid, "Error (Module)")
                    self.increment_progress(total_videos)
                    return
                res_hp = hpe.analyze_hotpad_video(
                    video_path=video_path,
                    animal_id=animal_id,
                    output_dir=self.output_base_dir,
                    cutoff_sec=hotpad_cutoff,
                    use_dlc=hotpad_use_dlc,
                    stride=frame_stride,
                    latency_mode=str((getattr(self, "_run_flags", {}) or {}).get("hotpad_latency_mode", "first_nociceptive")),
                    uid=uid,
                    log_cb=self.log,
                    status_cb=lambda st, u=uid: self.update_row_status(u, st),
                    stop_check=lambda: not self.is_running,
                )
                if not self.is_running:
                    return
                if res_hp is None:
                    self.update_row_status(uid, "Error (Open)")
                    self.increment_progress(total_videos)
                    return
                with lock:
                    if not self.is_running:
                        return
                    self.pending_results.append(res_hp)
                n_ev = res_hp.get("summary", {}).get("total_events", 0)
                self.update_row_status(uid, f"Done ({n_ev} events)")
                self.increment_progress(total_videos)
                return

            if moving_camera_mode:
                if mce is None:
                    self.log("[Moving Camera Error] moving_camera_engine module is missing.")
                    self.update_row_status(uid, "Error (Module)")
                    self.increment_progress(total_videos)
                    return
                if _is_overhead_video_name(video_name):
                    ov_sid = ov_pair_id.get(uid, animal_id)
                    ov_analyzer = mce.OverheadCorridorAnalyzer(
                        corridor_length_cm=float(_gate_dist_cm), corridor_width_cm=5.0
                    )
                    ov_res = ov_analyzer.analyze_overhead_video(
                        video_path=video_path,
                        subject_id=ov_sid,
                        stride=frame_stride,
                        audit_dir=os.path.join(self.output_base_dir, "_audit"),
                    )
                    if not self.is_running:
                        return
                    with lock:
                        if not self.is_running:
                            return
                        self._pending_overhead_results.append(ov_res)
                    self.log(f"[Overhead] #{ov_sid} ({video_name}): {len(ov_res.get('runs', []))} runs")
                    self.update_row_status(uid, f"Done ({len(ov_res.get('runs', []))} drift runs)")
                    self.increment_progress(total_videos)
                    return

                safe_id = "".join(c for c in animal_id if c.isalnum() or c in ("-", "_")) or "1"
                output_dir = os.path.join(self.output_base_dir, f"Egyed_{safe_id}_eredmenyek")
                res_mc = mce.analyze_moving_camera_video(
                    video_path=video_path,
                    animal_id=animal_id,
                    output_dir=output_dir,
                    roi_cfg=roi_cfg,
                    yolo_engine=self.hybrid_locator,
                    ladder_model_path=self._run_flags.get("ladder_model_path"),
                    uid=uid,
                    log_cb=self.log,
                    status_cb=lambda st, u=uid: self.update_row_status(u, st),
                    stop_check=lambda: not self.is_running,
                    skin_fn=self._compute_skin_chromaticity,
                    classify_fn=DLCAddonManager.classify_dip_with_anatomy,
                    encode_fn=encode_frame_compressed,
                )
                if not self.is_running:
                    return
                if res_mc is None:
                    self.update_row_status(uid, "Error (Open)")
                    self.increment_progress(total_videos)
                    return
                with lock:
                    if not self.is_running:
                        return
                    self.pending_results.append(res_mc)
                self.update_row_status(uid, f"Done ({len(res_mc.get('runs', []))} runs)")
                self.increment_progress(total_videos)
                return

            self.update_row_status(uid, "Init Background...")

            safe_id = "".join(c for c in animal_id if c.isalnum() or c in ("-", "_")) or "1"
            output_dir = os.path.join(self.output_base_dir, f"Egyed_{safe_id}_eredmenyek")

            cap = open_video_accelerated(video_path, use_hw=use_gpu)
            if not cap.isOpened():
                self.update_row_status(uid, "Error (Open)")
                self.increment_progress(total_videos)
                return

            fps = cap.get(cv2.CAP_PROP_FPS)
            fps_source = "container"
            if not fps or fps <= 0:
                fps = 30.0
                fps_source = "default_30"
                logger.warning("%s: the frame rate is unreadable, 30 fps assumed (times and speeds may be off)", video_name)

            if int(frame_stride or 0) <= 0:
                frame_stride = auto_stride(fps)
                logger.info("%s: frame step chosen from the frame rate (%.1f fps -> every %d. frame)", video_name, fps, frame_stride)
            elif fps < 59.0 and frame_stride > 1:
                logger.warning("%s: %.1f fps recording read with a frame step of %d: the time resolution is only %.0f ms", video_name, fps, frame_stride, 1000.0 * frame_stride / fps)

            ret, first_frame = cap.read()
            if not ret or first_frame is None:
                cap.release()
                self.update_row_status(uid, "Error (Empty)")
                self.increment_progress(total_videos)
                return

            fh, fw = first_frame.shape[:2]
            (cur_rx, cur_ry, cur_rw, cur_rh,
             cur_left_gate_x, cur_right_gate_x,
             cur_dark_t, cur_diff_t,
             cur_ladder_t, cur_fault_pct,
             _za, _ka, _cd, _md, _gd, cur_px_per_cm) = roi_data[:16]
            base_gray = None
            cur_curve_3pt = None

            is_first_video = bool(video_data and uid == video_data[0].get("uid"))
            auto_calib_flag = bool((getattr(self, "_run_flags", {}) or {}).get("auto_calib", False))
            custom_cal = item.get("custom_calib")
            # Where this video's ROI / gates come from; a silent switch to the first video's is flagged
            calib_source = "elso_video"

            if isinstance(custom_cal, dict):
                calib_source = "egyedi"
                cur_rx = custom_cal.get("rx", cur_rx)
                cur_ry = custom_cal.get("ry", cur_ry)
                cur_rw = custom_cal.get("rw", cur_rw)
                cur_rh = custom_cal.get("rh", cur_rh)
                cur_left_gate_x = custom_cal.get("left_gate_x", cur_left_gate_x)
                cur_right_gate_x = custom_cal.get("right_gate_x", cur_right_gate_x)
                cur_dark_t = custom_cal.get("dark_t", cur_dark_t)
                cur_diff_t = custom_cal.get("diff_t", cur_diff_t)
                cur_ladder_t = custom_cal.get("ladder_t", cur_ladder_t)
                cur_fault_pct = custom_cal.get("fault_pct", cur_fault_pct)
                cur_curve_3pt = custom_cal.get("fault_curve_3pt")
                cur_px_per_cm = max(1, cur_right_gate_x - cur_left_gate_x) / max(0.1, float(_gate_dist_cm))
                base_gray = custom_cal.get("base_gray")
            elif not is_first_video and auto_calib_flag:
                try:
                    v_cal = self.auto_engine.auto_calibrate_from_video(cap, num_bg_samples=28)
                    cur_rx, cur_ry, cur_rw, cur_rh = v_cal["rx"], v_cal["ry"], v_cal["rw"], v_cal["rh"]
                    cur_left_gate_x, cur_right_gate_x = v_cal["left_gate_x"], v_cal["right_gate_x"]
                    cur_dark_t = v_cal["calib_dark_thresh"]
                    cur_diff_t = v_cal["calib_diff_thresh"]
                    cur_ladder_t = v_cal["calib_ladder_thresh"]
                    cur_fault_pct = v_cal["calib_fault_Ratio"]
                    cur_curve_3pt = v_cal.get("fault_curve_3pt")
                    cur_px_per_cm = max(1, cur_right_gate_x - cur_left_gate_x) / max(0.1, float(_gate_dist_cm))
                    base_gray = v_cal.get("roi_bg")
                    calib_source = "auto"
                except Exception as e:
                    calib_source = "elso_video_fallback"
                    logger.warning("%s: automatic calibration failed (%s), the first video's calibration is used", video_name, e)
            elif is_first_video and isinstance(getattr(self, "saved_geometry", None), dict):
                cur_curve_3pt = self.saved_geometry.get("fault_curve_3pt")

            v_rx = min(max(0, cur_rx), fw - 10)
            v_ry = min(max(0, cur_ry), fh - 10)
            v_rw = min(cur_rw, fw - v_rx)
            v_rh = min(cur_rh, fh - v_ry)
            k_len = px_scale(cur_px_per_cm)  # reference pixels -> this video's pixels (lengths)
            k_area = k_len * k_len  # ... (areas)

            if base_gray is None and is_first_video:
                cached_bg = getattr(self, "_cached_first_video_bg", None)
                if (
                    cached_bg is not None
                    and cached_bg[0] == video_path
                    and cached_bg[1] == (v_rx, v_ry, v_rw, v_rh)
                    and cached_bg[2] is not None
                ):
                    base_gray = cached_bg[2]

            faded_bg_template = cv2.addWeighted(first_frame, 0.22, np.full_like(first_frame, 255), 0.78, 0)
            if base_gray is None or base_gray.shape[:2] != (v_rh, v_rw):
                base_gray = self._compute_clean_background(cap, v_rx, v_ry, v_rw, v_rh, num_samples=28)
            if base_gray is None:
                cap.release()
                self.update_row_status(uid, "Error (BG)")
                self.increment_progress(total_videos)
                return

            gate_min_x = v_rx + 10
            gate_max_x = max(gate_min_x + 41, v_rx + v_rw - 10)
            left_gate_x = min(max(gate_min_x, int(cur_left_gate_x)), gate_max_x - 41)
            right_gate_x = min(max(left_gate_x + 41, int(cur_right_gate_x)), gate_max_x)
            if right_gate_x <= left_gate_x + 40:
                left_gate_x = gate_min_x
                right_gate_x = max(left_gate_x + 41, gate_max_x)
            cur_px_per_cm = max(1, right_gate_x - left_gate_x) / max(0.1, float(_gate_dist_cm))
            dark_t, diff_t = cur_dark_t, cur_diff_t
            ladder_t, fault_pct = cur_ladder_t, cur_fault_pct
            px_per_cm = cur_px_per_cm

            fault_y_local = int(v_rh * (fault_pct / 100.0))
            zone_width = (right_gate_x - left_gate_x) / 3.0
            z1_boundary = left_gate_x + zone_width
            z2_boundary = left_gate_x + 2.0 * zone_width
            v_roi_data = (
                v_rx, v_ry, v_rw, v_rh,
                left_gate_x, right_gate_x,
                dark_t, diff_t,
                ladder_t, fault_pct,
                z_active, kin_active,
                dip_cooldown_sec, dip_min_dist_px,
                _gate_dist_cm, px_per_cm,
                *roi_data[16:],
            )

            rung_pts = self.auto_engine.extract_rung_keypoints(base_gray, max(10, fault_y_local - 12), ladder_t)
            if cur_curve_3pt is None:
                cur_curve_3pt = self.auto_engine.fit_static_fault_curve_3pt(
                    base_gray, max(10, fault_y_local - 15), ladder_t, rung_pts=rung_pts
                )
            base_fault_curve_1d = build_curved_fault_from_3pt(v_rw, v_rh, fault_y_local, cur_curve_3pt)
            ladder_mask = self._create_ladder_mask(base_gray, ladder_t, fault_y_local=base_fault_curve_1d)
            inv_ladder_mask = cv2.bitwise_not(ladder_mask)
            base_smooth_static = cv2.GaussianBlur(base_gray, (3, 3), 0)
            bg_grad_static = cv2.morphologyEx(base_smooth_static, cv2.MORPH_GRADIENT, self.kernel_grad_3)
            static_blemish_base = cv2.dilate(
                (((base_smooth_static <= min(215, dark_t + 8)) | (bg_grad_static >= 16)).astype(np.uint8) * 255),
                self.kernel_small,
                iterations=1,
            ) > 0

            kalman = MouseKalmanTracker() if use_kalman else None
            elastic_tracker = ElasticLadderTracker(base_gray, inv_ladder_mask, rung_pts, base_fault_curve_1d) if use_kalman else None
            last_bbox_local = None
            bbox_miss_count = 0

            stride_pad = 35 * (frame_stride - 1)
            left_gate_min_loc = max(0, (left_gate_x - 60) - v_rx)
            left_gate_max_loc = min(v_rw, (left_gate_x + 220 + stride_pad) - v_rx)
            right_gate_min_loc = max(0, (right_gate_x - 220 - stride_pad) - v_rx)
            right_gate_max_loc = min(v_rw, (right_gate_x + 60) - v_rx)

            master_roi_canvas = np.full((v_rh, v_rw, 3), 255, dtype=np.uint8)
            current_run_roi = np.full((v_rh, v_rw, 3), 255, dtype=np.uint8)

            state = None

            def set_state(new_state, sec_val=0.0, detail=""):
                nonlocal state
                if state != new_state:
                    state = new_state
                    extra = f" — {detail}" if detail else ""
                    self.log(f"   [{video_name} | #{animal_id}] STATE -> {new_state} ({sec_val:.2f}s){extra}")
                    self.update_row_status(uid, f"{new_state} ({sec_val:.1f}s)")

            # Initialize 3-Run Protocol Lifecycle
            set_state("WAIT_FOR_RUN_1", 0.0, "Waiting for Run #1 at Left Gate...")

            run_count = 0
            start_time = 0.0
            last_seen_time = 0.0
            last_run_end_sec = -999.0
            run_direction = 1.0  # In L->R protocol, direction is strictly Forward (+1.0)

            dip_events = []
            in_dip_by_limb: dict[str, bool] = {}  # per limb: the dip is still going on
            last_dip_sec_by_limb: dict[str, float] = {}
            cont_dip_idx: Optional[int] = None  # the event the previous frame's dip went into (one lowering = one event)
            cont_dip_x = 0.0

            freeze_events = []
            micro_hesitation_events = []
            current_still_sec = 0.0
            in_freeze_event = False
            current_freeze_start_sec = 0.0
            current_freeze_x = 0
            current_freeze_y_top = 0
            prev_mouse_x = None

            trajectory = []
            session_trajectory = []
            zone_moving_times = [0.0, 0.0, 0.0]
            video_runs_list = []

            # Memory-safe reader buffer (always reset VideoCapture to frame 0 before starting reader)
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            reader = AsyncVideoReader(cap, v_rx, v_ry, v_rw, v_rh, stride=frame_stride, queue_size=16)

            try:
                while self.is_running:
                    item_pack = reader.read()
                    if item_pack is None:
                        break

                    frame_idx, frame, crop = item_pack
                    current_sec = frame_idx / fps

                    # 1. Kapu elő-ellenőrzés (Bal kapu VAGY Kétirányú módban Jobb kapu is)
                    if state.startswith("WAIT_FOR_RUN_"):
                        if elastic_tracker is not None and (frame_idx % 8 == 0):
                            crop_gray_pre = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                            elastic_tracker.update(crop_gray_pre, mouse_bbox_local=None, force_update=True)
                        ref_bg_gate = elastic_tracker.cached_warped_bg if elastic_tracker is not None else base_gray
                        ref_inv_gate = elastic_tracker.cached_warped_inv_ladder if elastic_tracker is not None else inv_ladder_mask

                        start_gate_bonus = 110 if (run_count == 0 and current_sec <= 2.5 and not video_runs_list) else 0
                        eff_left_max_loc = min(v_rw, left_gate_max_loc + start_gate_bonus)
                        left_has_motion = self._quick_check_start_gate(
                            crop, ref_bg_gate, ref_inv_gate, left_gate_min_loc, eff_left_max_loc, dark_t, diff_t
                        )
                        right_has_motion = False
                        if bidirectional and not lock_lr:
                            right_has_motion = self._quick_check_start_gate(
                                crop, ref_bg_gate, ref_inv_gate, right_gate_min_loc, right_gate_max_loc, dark_t, diff_t
                            )
                        if not (left_has_motion or right_has_motion):
                            continue

                    # Elastic rung tracking update
                    crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
                    if elastic_tracker is not None:
                        active_base_gray, active_inv_ladder, active_fault_target = elastic_tracker.update(
                            crop_gray, mouse_bbox_local=(last_bbox_local if state.startswith("RUNNING_") else None)
                        )
                        active_base_smooth = (
                            base_smooth_static if active_base_gray is base_gray
                            else cv2.GaussianBlur(active_base_gray, (3, 3), 0)
                        )
                        active_fault_scalar = int(np.median(active_fault_target))
                    else:
                        active_base_gray = base_gray
                        active_inv_ladder = inv_ladder_mask
                        active_fault_target = base_fault_curve_1d
                        active_base_smooth = base_smooth_static
                        active_fault_scalar = int(np.median(base_fault_curve_1d))

                    # Global experimenter occlusion filter (rejects frames where human torso/arms block the camera)
                    torso_top_chk = max(12, min(v_rh, int(active_fault_scalar) - 6))
                    upper_diff_chk = cv2.subtract(active_base_gray[:torso_top_chk, :], crop_gray[:torso_top_chk, :])
                    upper_fg_pixels = int(np.count_nonzero(
                        (upper_diff_chk > max(24, diff_t)) & (crop_gray[:torso_top_chk, :] < min(145, dark_t + 15))
                    ))
                    human_occluded = upper_fg_pixels > max(58000, int(v_rw * torso_top_chk * 0.18))

                    # Stationary & Kalman-velocity-predicted rescue bbox (only during active run)
                    previous_bbox_local = last_bbox_local if state.startswith("RUNNING_") else None
                    if (
                        previous_bbox_local is not None
                        and kalman is not None
                        and kalman.initialized
                        and state.startswith("RUNNING_")
                    ):
                        pred_pos = kalman.predict_next(dt_frames=frame_stride * max(1, bbox_miss_count + 1))
                        if pred_pos is not None:
                            lbx, lby, lbw, lbh = previous_bbox_local
                            pred_loc_cx = pred_pos[0] - v_rx
                            cur_loc_cx = lbx + lbw // 2
                            shift_x = int(np.clip(pred_loc_cx - cur_loc_cx, -45, 45))
                            new_bx = int(np.clip(lbx + shift_x, 0, max(0, v_rw - lbw)))
                            previous_bbox_local = (new_bx, lby, lbw, lbh)
                    active_static_blemish = static_blemish_base if active_base_gray is base_gray else None

                    ai_max_age_frames = max(12, frame_stride * 12)
                    if human_occluded:
                        mouse_detected, final_mouse_mask, bbox, skin_idx_map = False, None, None, None
                    else:
                        mouse_detected, final_mouse_mask, bbox, skin_idx_map = self._detect_mouse_on_crop(
                            crop, active_base_gray, active_inv_ladder, v_rw, v_rh, dark_t, diff_t,
                            fault_y_local=active_fault_target, stream_id=uid, frame_idx=frame_idx,
                            ai_max_age=ai_max_age_frames, previous_bbox=previous_bbox_local,
                            base_smooth_cached=active_base_smooth, return_skin=True, use_yolo=use_yolo_fusion,
                            gray_raw_cached=crop_gray, static_blemish_cached=active_static_blemish
                        )

                    mask_area = cv2.countNonZero(final_mouse_mask) if (mouse_detected and final_mouse_mask is not None) else 0
                    if bbox is not None and (mask_area > 54000 * k_area or bbox[2] > max(640 * k_len, int(v_rw * 0.45))):
                        mouse_detected, final_mouse_mask, bbox, mask_area = False, None, None, 0
                    eff_kalman_dt = frame_stride * max(1, bbox_miss_count + 1)

                    mouse_x_global = None
                    mouse_y_center_global = None
                    mouse_y_top_global = v_ry

                    if mouse_detected and bbox is not None and mask_area >= 1200 * k_area:
                        x_c, y_c, w_c, h_c = bbox
                        torso_top_lim = max(12, min(v_rh, int(active_fault_scalar) - 6))
                        upper_slice = final_mouse_mask[:torso_top_lim, x_c:min(v_rw, x_c + w_c)]
                        col_h = np.sum(upper_slice > 0, axis=0)
                        max_h_c = int(np.max(col_h)) if col_h.size > 0 else 0
                        thick_c = np.where(col_h >= max(8, int(max_h_c * 0.34)))[0]
                        if len(thick_c) >= 8:
                            t_c0, t_c1 = int(thick_c[0]), int(thick_c[-1]) + 1
                            ys_t, xs_t = np.where(upper_slice[:, t_c0:t_c1] > 0)
                            if len(xs_t) > 0:
                                raw_gx = int(round(v_rx + x_c + t_c0 + float(np.mean(xs_t))))
                                raw_gy = int(round(v_ry + float(np.mean(ys_t))))
                            else:
                                raw_gx = v_rx + x_c + (t_c0 + t_c1) // 2
                                raw_gy = v_ry + y_c + (h_c // 2)
                        else:
                            raw_gx = v_rx + x_c + (w_c // 2)
                            raw_gy = v_ry + y_c + (h_c // 2)

                        # Single-frame teleportation jump guard during active runs
                        dt_jump = max(0.016, current_sec - last_seen_time)
                        if (
                            state.startswith("RUNNING_")
                            and prev_mouse_x is not None
                            and dt_jump < 1.5
                            and abs(raw_gx - prev_mouse_x) > max(360, int(750 * dt_jump))
                        ):
                            mouse_detected = False
                            mask_area = 0
                            bbox_miss_count += 1
                            if bbox_miss_count > max(4, frame_stride * 4):
                                last_bbox_local = None
                        else:
                            last_bbox_local = bbox
                            bbox_miss_count = 0
                            if kalman is not None and state.startswith("RUNNING_"):
                                mouse_x_global, mouse_y_center_global = kalman.update(raw_gx, raw_gy, dt_frames=eff_kalman_dt)
                            else:
                                mouse_x_global, mouse_y_center_global = raw_gx, raw_gy
                            mouse_y_top_global = v_ry + y_c
                            session_trajectory.append((mouse_x_global, mouse_y_center_global, current_sec))
                    else:
                        bbox_miss_count += 1
                        if bbox_miss_count > max(4, frame_stride * 4):
                            last_bbox_local = None

                    # ──────────────────────────────────────────────────────────
                    # RUN LIFECYCLE (SUPPORTS BOTH L->R AND BIDIRECTIONAL R->L)
                    # ──────────────────────────────────────────────────────────
                    if state.startswith("WAIT_FOR_RUN_"):
                        target_run_num = int(state.split("_")[-1])
                        if (current_sec - last_run_end_sec >= 1.5) and mouse_detected and mouse_x_global is not None and mask_area >= 2000 * k_area:
                            start_bonus_px = 110 if (target_run_num == 1 and current_sec <= 2.5 and not video_runs_list) else 0
                            at_left_start = (left_gate_x <= mouse_x_global <= left_gate_x + 220 + stride_pad + start_bonus_px)
                            at_right_start = (
                                bidirectional and not lock_lr
                                and (right_gate_x - 220 - stride_pad <= mouse_x_global <= right_gate_x)
                            )
                            if at_left_start or at_right_start:
                                run_count = target_run_num
                                run_direction = 1.0 if at_left_start else -1.0
                                dir_tag = "L->R" if run_direction > 0 else "R->L"
                                if kalman is not None:
                                    kalman.reset(mouse_x_global, mouse_y_center_global)
                                set_state(f"RUNNING_{run_count}", current_sec, f"Run #{run_count} ({dir_tag}) started...")
                                start_time = current_sec
                                last_seen_time = current_sec
                                current_run_roi.fill(255)

                                dip_events = []
                                in_dip_by_limb.clear()
                                last_dip_sec_by_limb.clear()
                                cont_dip_idx = None

                                freeze_events = []
                                micro_hesitation_events = []
                                current_still_sec = 0.0
                                in_freeze_event = False
                                current_freeze_start_sec = current_sec
                                current_freeze_x = mouse_x_global
                                current_freeze_y_top = mouse_y_top_global
                                prev_mouse_x = mouse_x_global

                                trajectory = [(mouse_x_global, mouse_y_center_global, current_sec)]
                                zone_moving_times = [0.0, 0.0, 0.0]

                    elif state.startswith("RUNNING_"):
                        if mouse_detected and mouse_x_global is not None and mask_area >= 1800 * k_area:
                            step_dt = max(0.0, current_sec - last_seen_time)
                            last_seen_time = current_sec

                            trajectory.append((mouse_x_global, mouse_y_center_global, current_sec))
                            if step_dt < 0.5:
                                if mouse_x_global < z1_boundary:
                                    zone_moving_times[0] += step_dt
                                elif mouse_x_global < z2_boundary:
                                    zone_moving_times[1] += step_dt
                                else:
                                    zone_moving_times[2] += step_dt

                            paint_mask = cv2.morphologyEx(final_mouse_mask, cv2.MORPH_CLOSE, self.kernel_fill)
                            cv2.copyTo(cv2.min(current_run_roi, crop), paint_mask, current_run_roi)

                            valid_ladder_bounds = (
                                max(0, left_gate_x - v_rx),
                                min(v_rw, right_gate_x - v_rx),
                            )
                            gray_eff_track = (
                                np.clip(crop_gray.astype(np.float32) - 1.8 * skin_idx_map, 0, 255).astype(np.uint8)
                                if skin_idx_map is not None else crop_gray
                            )
                            # Átadjuk a tényleges run_direction-t (+1.0 vagy -1.0)
                            is_dip, dip_x_loc, dip_y_loc, dip_aspect, dip_depth, dip_meta = self._check_real_dip_below_line(
                                final_mouse_mask, active_fault_target, crop=crop, bbox=bbox,
                                previous_bbox=previous_bbox_local, inv_ladder_mask=active_inv_ladder,
                                move_dir=run_direction, return_meta=True, skin_map=skin_idx_map,
                                valid_x_bounds=valid_ladder_bounds, base_gray=active_base_gray,
                                gray=crop_gray, gray_eff=gray_eff_track, stream_id=uid,
                                frame_idx=frame_idx, ai_max_age=ai_max_age_frames
                            )

                            if is_dip:
                                dip_code = dip_meta.get("dlc_code", "PAW")
                                dip_part = dip_meta.get("dlc_part", "MELLSŐ LÁB (Lábhiba)")
                                dip_x_glob = v_rx + dip_x_loc
                                dip_y_glob = v_ry + dip_y_loc

                                body_left_glob = v_rx + bbox[0]
                                body_width_px = max(25, bbox[2])
                                torso_left_glob = v_rx + dip_meta.get("torso_left_x", bbox[0])
                                torso_width_px = max(22, dip_meta.get("torso_width", bbox[2]))

                                eff_cooldown = max(0.32, float(dip_cooldown_sec))
                                eff_min_dist = max(18, int(dip_min_dist_px))  # a setting of the user, in pixels
                                peak_score = (
                                    (60.0 if dip_code == "PAW" else (10.0 if dip_code == "NOSE" else 0.0))
                                    + float(dip_depth)
                                    + 0.15 * float(dip_meta.get("paw_skin_score", 0.0))
                                )

                                dip_fc_arr = (
                                    active_fault_target if isinstance(active_fault_target, np.ndarray)
                                    else np.full(v_rw, active_fault_scalar, dtype=np.int32)
                                )
                                fault_y_here = float(v_ry + dip_fc_arr[int(np.clip(dip_x_loc, 0, len(dip_fc_arr) - 1))])
                                candidate_event = {
                                    "x": dip_x_glob,
                                    "y": dip_y_glob,
                                    "sec": current_sec,
                                    "dip_aspect": dip_aspect,
                                    "dip_depth": dip_depth,
                                    "dip_depth_mm": dip_depth_mm(dip_depth, cur_px_per_cm),
                                    "px_per_cm": float(cur_px_per_cm),
                                    "body_left_x": body_left_glob,
                                    "body_width": body_width_px,
                                    "torso_left_x": torso_left_glob,
                                    "torso_width": torso_width_px,
                                    "rel_pos_norm": dip_meta.get("rel_pos_norm", 0.5),
                                    "paw_skin_score": dip_meta.get("paw_skin_score", 0.0),
                                    "head_pitch_down": dip_meta.get("head_pitch_down", False),
                                    "move_dir": run_direction,
                                    "anatomy": dip_meta.get("anatomy"),
                                    "roi_offset": (v_rx, v_ry),
                                    "fault_y_at_dip": fault_y_here,
                                    "fault_curve_poly": fit_poly_from_fault_curve(dip_fc_arr, v_rx, v_ry, fw),
                                    "frame_buf": None,
                                    "valid": True,
                                    "save_crop": True,
                                    "dlc_part": dip_part,
                                    "dlc_code": dip_code,
                                    "dlc_subcode": dip_meta.get(
                                        "dlc_subcode",
                                        DLCAddonManager.resolve_limb_subtype(dip_code, dip_part)
                                    ),
                                    "_peak_score": peak_score,
                                }

                                # Only a dip of the same limb can continue an event (fore and hind paw are separate)
                                limb = dip_limb_key(candidate_event)
                                prev_idx = next(
                                    (i for i in range(len(dip_events) - 1, -1, -1) if dip_limb_key(dip_events[i]) == limb), None
                                )
                                merge_into_prev = False
                                if (cont_dip_idx is not None and cont_dip_idx < len(dip_events)
                                        and abs(dip_x_glob - cont_dip_x) / k_len <= SAME_DIP_DX_REF_PX):
                                    prev_idx, merge_into_prev = cont_dip_idx, True  # the same lowering, whatever the label
                                elif prev_idx is not None:
                                    prev_ev = dip_events[prev_idx]
                                    merge_into_prev = dip_merges_into_previous(
                                        dt_active=current_sec - last_dip_sec_by_limb.get(limb, -999.0),
                                        dt_prev=current_sec - prev_ev["sec"],
                                        dx_prev=abs(dip_x_glob - prev_ev["x"]) / k_len,  # in reference pixels
                                        in_event=in_dip_by_limb.get(limb, False),
                                        eff_cooldown=eff_cooldown, eff_min_dist=eff_min_dist,
                                    )

                                in_dip_by_limb.clear()  # another limb's dip ends the continuity of the others
                                in_dip_by_limb[limb] = True
                                last_dip_sec_by_limb[limb] = current_sec
                                if merge_into_prev:
                                    prev_ev = dip_events[prev_idx]
                                    votes = prev_ev.setdefault("_limb_votes", {limb_of(prev_ev): 1})
                                    parts = prev_ev.setdefault("_limb_parts", {limb_of(prev_ev): prev_ev.get("dlc_part")})
                                    parts.setdefault(limb, candidate_event.get("dlc_part"))
                                    first = prev_ev.setdefault("_limb_first", limb_of(prev_ev))
                                    winner = dip_label_vote(votes, limb, first)
                                    if peak_score > prev_ev.get("_peak_score", -999.0):
                                        candidate_event["frame_buf"] = encode_frame_compressed(frame)
                                        candidate_event.update({"_limb_votes": votes, "_limb_parts": parts, "_limb_first": first})
                                        dip_events[prev_idx] = candidate_event
                                        prev_ev = candidate_event
                                    if winner != limb_of(prev_ev):  # the label is the majority of the lowering, not of its deepest frame
                                        prev_ev["dlc_subcode"] = winner
                                        prev_ev["dlc_part"] = parts.get(winner) or prev_ev.get("dlc_part")
                                    last_dip_sec_by_limb[limb_of(prev_ev)] = current_sec
                                    cont_dip_idx = prev_idx
                                else:
                                    candidate_event["frame_buf"] = encode_frame_compressed(frame)
                                    dip_events.append(candidate_event)
                                    cont_dip_idx = len(dip_events) - 1
                                cont_dip_x = dip_x_glob
                            else:
                                in_dip_by_limb.clear()
                                cont_dip_idx = None

                            # Stillness & micro-hesitation detector
                            if prev_mouse_x is not None:
                                if abs(mouse_x_global - prev_mouse_x) < (2.5 * k_len * frame_stride):
                                    if current_still_sec == 0.0:
                                        current_freeze_start_sec = current_sec
                                        current_freeze_x = mouse_x_global
                                        current_freeze_y_top = mouse_y_top_global
                                    current_still_sec += step_dt

                                    if current_still_sec >= 0.30 and not in_freeze_event:
                                        in_freeze_event = True
                                else:
                                    if in_freeze_event:
                                        f_dur = current_sec - current_freeze_start_sec
                                        freeze_events.append((
                                            current_freeze_start_sec, current_sec, f_dur,
                                            current_freeze_x, current_freeze_y_top
                                        ))
                                    elif 0.08 <= current_still_sec < 0.30:
                                        micro_hesitation_events.append((
                                            current_freeze_start_sec, current_sec, current_still_sec,
                                            current_freeze_x, current_freeze_y_top
                                        ))
                                    current_still_sec = 0.0
                                    in_freeze_event = False
                            prev_mouse_x = mouse_x_global

                            gate_span_x = max(80, right_gate_x - left_gate_x)
                            if run_direction >= 0:
                                max_prog = max(pt[0] for pt in trajectory) - left_gate_x
                                backed_out = (mouse_x_global < left_gate_x - 30) and (max_prog < 0.35 * gate_span_x)
                            else:
                                max_prog = right_gate_x - min(pt[0] for pt in trajectory)
                                backed_out = (mouse_x_global > right_gate_x + 30) and (max_prog < 0.35 * gate_span_x)
                            if backed_out:
                                set_state(
                                    f"WAIT_FOR_RUN_{run_count}",
                                    current_sec,
                                    f"Mouse backed out before crossing (prog={int(max_prog)}px). Waiting for Run #{run_count}..."
                                )
                                continue

                            # Célba érés ellenőrzése iránytól függően:
                            if run_direction >= 0:
                                mouse_front_edge_x = v_rx + bbox[0] + bbox[2]
                                reached_goal = (mouse_x_global >= right_gate_x - 25) or (
                                    mouse_front_edge_x >= right_gate_x and mouse_x_global >= right_gate_x - 130
                                )
                            else:
                                mouse_front_edge_x = v_rx + bbox[0]
                                reached_goal = (mouse_x_global <= left_gate_x + 25) or (
                                    mouse_front_edge_x <= left_gate_x and mouse_x_global <= left_gate_x + 130
                                )

                            if reached_goal:
                                if in_freeze_event:
                                    f_dur = current_sec - current_freeze_start_sec
                                    freeze_events.append((
                                        current_freeze_start_sec, current_sec, f_dur,
                                        current_freeze_x, current_freeze_y_top
                                    ))
                                    in_freeze_event = False
                                    current_still_sec = 0.0
                                end_time = current_sec
                                transit_time = end_time - start_time

                                traj_xs_chk = [pt[0] for pt in trajectory]
                                traj_span_x = (max(traj_xs_chk) - min(traj_xs_chk)) if traj_xs_chk else 0
                                gate_span_x = max(80, right_gate_x - left_gate_x)
                                mid_x_lo = left_gate_x + 0.25 * gate_span_x
                                mid_x_hi = right_gate_x - 0.25 * gate_span_x
                                mid_pts_cnt = sum(1 for x_p in traj_xs_chk if mid_x_lo <= x_p <= mid_x_hi)
                                valid_crossing = (
                                    transit_time > 0.4
                                    and len(trajectory) >= 4
                                    and traj_span_x >= 0.40 * gate_span_x
                                    and mid_pts_cnt >= 2
                                )

                                if valid_crossing:
                                    np.minimum(master_roi_canvas, current_run_roi, out=master_roi_canvas)

                                    # --- GAUSS-SIMÍTOTT TRAJEKTÓRIA A KINEMATIKÁHOZ ÉS JERK-HÖZ ---
                                    n_pts = len(trajectory)
                                    raw_xs = np.array([pt[0] for pt in trajectory], dtype=np.float64)
                                    raw_ys = np.array([pt[1] for pt in trajectory], dtype=np.float64)
                                    raw_ts = np.array([pt[2] for pt in trajectory], dtype=np.float64)

                                    if n_pts >= 5:
                                        g_kernel = np.array([0.06, 0.24, 0.40, 0.24, 0.06], dtype=np.float64)
                                        sm_xs = np.convolve(np.pad(raw_xs, (2, 2), mode="edge"), g_kernel, mode="valid")
                                        sm_ys = np.convolve(np.pad(raw_ys, (2, 2), mode="edge"), g_kernel, mode="valid")
                                    else:
                                        sm_xs, sm_ys = raw_xs, raw_ys

                                    path_len_px = 0.0
                                    max_speed_px_s = 0.0
                                    step_speeds_cm_s = []
                                    step_dts = []

                                    for i in range(1, n_pts):
                                        step_d = float(np.hypot(sm_xs[i] - sm_xs[i - 1], sm_ys[i] - sm_ys[i - 1]))
                                        step_t = float(raw_ts[i] - raw_ts[i - 1])
                                        path_len_px += step_d
                                        if step_t > 0.001:
                                            spd = step_d / step_t
                                            if spd > max_speed_px_s:
                                                max_speed_px_s = spd
                                            step_speeds_cm_s.append(spd / max(0.01, px_per_cm))
                                            step_dts.append(step_t)

                                    # A sebességgörbén még egy 3-pontos simítást végzünk a 2. és 3. derivált (Jerk) előtt
                                    if len(step_speeds_cm_s) >= 5:
                                        vel_arr = np.convolve(
                                            np.pad(step_speeds_cm_s, (1, 1), mode="edge"),
                                            np.array([0.25, 0.50, 0.25]), mode="valid"
                                        )
                                    else:
                                        vel_arr = np.array(step_speeds_cm_s, dtype=np.float64)

                                    # Mean speed = gate distance / transit time. The length of the smoothed
                                    # trajectory also counts the detector's jitter (it grows with fps and
                                    # resolution), so it is kept only as the path-based speed.
                                    path_speed_px_s = (path_len_px / transit_time) if transit_time > 0 else 0.0
                                    path_len_cm = path_len_px / max(0.01, px_per_cm)
                                    path_speed_cm_s = path_speed_px_s / max(0.01, px_per_cm)
                                    if transit_time > 0 and float(_gate_dist_cm) > 0:
                                        avg_speed_cm_s = float(_gate_dist_cm) / transit_time
                                        avg_speed_px_s = avg_speed_cm_s * max(0.01, px_per_cm)
                                    else:
                                        avg_speed_px_s, avg_speed_cm_s = path_speed_px_s, path_speed_cm_s
                                    net_speed_cm_s = (abs(float(sm_xs[-1] - sm_xs[0])) / max(0.01, px_per_cm) / transit_time) if (transit_time > 0 and n_pts >= 2) else 0.0
                                    max_speed_cm_s = max_speed_px_s / max(0.01, px_per_cm)

                                    if len(vel_arr) >= 4:
                                        vel_mean = float(np.mean(vel_arr))
                                        vel_std = float(np.std(vel_arr))
                                        vel_cv = float(vel_std / max(1e-4, vel_mean))
                                    else:
                                        vel_cv = 0.0

                                    if len(vel_arr) >= 6:
                                        accels = []
                                        for k in range(1, len(vel_arr)):
                                            dt_a = 0.5 * (step_dts[k - 1] + step_dts[k])
                                            if dt_a > 1e-4:
                                                accels.append(((vel_arr[k] - vel_arr[k - 1]) / dt_a, dt_a))
                                        jerks = []
                                        for k in range(1, len(accels)):
                                            accel_curr, dt_curr = accels[k]
                                            accel_prev, dt_prev = accels[k - 1]
                                            dt_j = 0.5 * (dt_curr + dt_prev)
                                            if dt_j > 1e-4:
                                                jerks.append(abs(accel_curr - accel_prev) / dt_j)
                                        ref_jerk = max(100.0, float(np.mean(vel_arr) * 80.0))
                                        mean_jerk = float(np.median(jerks)) if jerks else 0.0
                                        jerk_score = float(np.clip((mean_jerk / ref_jerk) * 35.0, 0.0, 100.0))
                                    else:
                                        jerk_score = 0.0

                                    if len(trajectory) >= 5:
                                        ys_traj = np.array([pt[1] for pt in trajectory], dtype=np.float32)
                                        half_w = min(3, (len(ys_traj) - 1) // 2)
                                        win_k = 2 * half_w + 1
                                        ys_pad = np.pad(ys_traj, (half_w, half_w), mode="edge")
                                        smooth_y = np.convolve(ys_pad, np.ones(win_k, dtype=np.float32) / win_k, mode="valid")
                                        postural_sway_px = float(np.std(ys_traj - smooth_y[:len(ys_traj)]))
                                    else:
                                        postural_sway_px = 0.0

                                    full_clean_canvas = np.full_like(first_frame, 255)
                                    full_clean_canvas[v_ry:v_ry + v_rh, v_rx:v_rx + v_rw] = current_run_roi

                                    video_runs_list.append({
                                        "run_num": run_count,
                                        "direction": "FORWARD" if run_direction >= 0 else "REVERSE",
                                        "start_time": start_time,
                                        "end_time": end_time,
                                        "transit_time": transit_time,
                                        "clean_canvas_buf": encode_frame_compressed(full_clean_canvas),
                                        "dips": list(dip_events),
                                        "freezes": list(freeze_events),
                                        "micro_hesitations": list(micro_hesitation_events),
                                        "vel_cv": vel_cv,
                                        "jerk_score": jerk_score,
                                        "postural_sway_px": postural_sway_px,
                                        "trajectory": list(trajectory),
                                        "zone_times": list(zone_moving_times),
                                        "path_len_px": path_len_px,
                                        "avg_speed_px_s": avg_speed_px_s,
                                        "max_speed_px_s": max_speed_px_s,
                                        "path_len_cm": path_len_cm,
                                        "avg_speed_cm_s": avg_speed_cm_s,
                                        "path_speed_cm_s": path_speed_cm_s,
                                        "net_speed_cm_s": net_speed_cm_s,
                                        "max_speed_cm_s": max_speed_cm_s
                                    })

                                    paw_cnt_live = sum(1 for d_ev in dip_events if d_ev.get("dlc_code") == "PAW")
                                    nose_cnt_live = sum(1 for d_ev in dip_events if d_ev.get("dlc_code") == "NOSE")
                                    self.log(
                                        f"   ✔ [#{animal_id}] Run #{run_count} ({'L->R' if run_direction >= 0 else 'R->L'}) DONE: "
                                        f"Time={transit_time:.2f}s | PawFaults={paw_cnt_live} | Explorations={nose_cnt_live} | "
                                        f"Speed={avg_speed_cm_s:.1f} cm/s"
                                    )

                                    last_run_end_sec = current_sec
                                    if run_count >= target_runs:
                                        set_state("SESSION_COMPLETED", current_sec, f"All {target_runs} protocol runs reached!")
                                        break
                                    else:
                                        next_target = run_count + 1
                                        set_state(f"WAIT_FOR_RUN_{next_target}", current_sec, f"Run #{run_count} completed. Waiting for Run #{next_target}{' (any gate)' if (bidirectional and not lock_lr) else ' at Left Gate'}...")
                                else:
                                    set_state(
                                        f"WAIT_FOR_RUN_{run_count}",
                                        current_sec,
                                        f"Ignored false/aborted trigger ({transit_time:.2f}s, span={traj_span_x}px). Waiting for Run #{run_count}..."
                                    )
                        else:
                            # If a false start occurred at the gate and no mouse is seen for > 4.0s without advancing onto the ladder, reset to WAIT_FOR_RUN_{run_count}
                            if (current_sec - last_seen_time) > 4.0:
                                traj_xs_chk = [pt[0] for pt in trajectory]
                                traj_span_x = (max(traj_xs_chk) - min(traj_xs_chk)) if traj_xs_chk else 0
                                if len(trajectory) < 12 or traj_span_x < 0.25 * max(80, right_gate_x - left_gate_x):
                                    set_state(
                                        f"WAIT_FOR_RUN_{run_count}",
                                        current_sec,
                                        f"Aborted start reset after {current_sec - last_seen_time:.1f}s inactivity. Waiting for Run #{run_count}..."
                                    )

            finally:
                reader.stop()
                cap.release()
                self.hybrid_locator.reset_stream(uid)

            if state and state.startswith("RUNNING_"):
                self.log(
                    f"   ⚠ [{video_name} | #{animal_id}] Video ended while Run #{run_count} was still in progress "
                    f"(started at {start_time:.2f}s, last seen at {last_seen_time:.2f}s; incomplete run discarded)."
                )

            if not self.is_running:
                return

            master_white_canvas = np.full_like(first_frame, 255)
            master_white_canvas[v_ry:v_ry + v_rh, v_rx:v_rx + v_rw] = master_roi_canvas

            with lock:
                if not self.is_running:
                    return
                self.pending_results.append({
                    "uid": uid,
                    "video_name": video_name,
                    "animal_id": animal_id,
                    "safe_id": safe_id,
                    "output_dir": output_dir,
                    "first_frame_buf": encode_frame_compressed(first_frame),
                    "faded_bg_buf": encode_frame_compressed(faded_bg_template),
                    "master_white_buf": encode_frame_compressed(master_white_canvas),
                    "roi_data": v_roi_data,
                    "calib_source": calib_source,
                    "scale_source": "kapu",
                    "fps_source": fps_source,
                    "runs": video_runs_list,
                    "session_trajectory": session_trajectory
                })

            self.update_row_status(uid, f"Done ({len(video_runs_list)} runs)")
            self.increment_progress(total_videos)


    # ==========================================================================
    # CSV, HEATMAP & KINEMATICS EXPORT
    # ==========================================================================
    def finalize_and_export_all(self):
        if not self.pending_results and not getattr(self, "_pending_overhead_results", []):
            self.reset_ui()
            return
        if threading.current_thread() is threading.main_thread():
            try:
                if not hasattr(self, "_run_flags") or not isinstance(self._run_flags, dict):
                    self._run_flags = {}
                self._run_flags["use_comma"] = bool(self.var_decimal.get().startswith(","))
            except (AttributeError, RuntimeError, TclError):
                pass
        self.log("\n💾 [Export] Finalizing kinematic metrics, velocity heatmaps & CSV tables in background...")
        threading.Thread(target=self._export_worker, daemon=True).start()


    @staticmethod
    def _sanitize_csv_cell(val):
        """Prevents CSV formula injection (DDE / spreadsheet macro execution) on user-supplied text."""
        if not isinstance(val, str) or not val:
            return val
        if val[0] in ("=", "+", "-", "@", "\t", "\r", "\n") or val.lstrip().startswith(("=", "+", "-", "@")):
            # Allow strictly finite plain decimal negative numbers like "-12" or "-3.5", escape everything else
            if val[0] == "-":
                body = val[1:].replace(",", ".", 1)
                if body and body.replace(".", "", 1).isdigit():
                    return val
            return f"'{val}"
        return val


    def _fmt_num(self, val, fmt_str="{:.2f}", use_comma=None):
        s = fmt_str.format(val)
        if use_comma is None:
            run_flags = getattr(self, "_run_flags", None)
            if isinstance(run_flags, dict) and "use_comma" in run_flags:
                use_comma = bool(run_flags["use_comma"])
            elif threading.current_thread() is threading.main_thread():
                try:
                    use_comma = self.var_decimal.get().startswith(",")
                except (AttributeError, RuntimeError, TclError):
                    use_comma = True
            else:
                use_comma = True
        if use_comma:
            return s.replace(".", ",")
        return s


    def _export_worker(self):
        try:
            os.makedirs(self.output_base_dir, exist_ok=True)
            results_snapshot = list(self.pending_results)
            hotpad_results = [r for r in results_snapshot if r.get("mode") == "hotpad"]
            ladder_results = [r for r in results_snapshot if r.get("mode") != "hotpad"]

            if hotpad_results:
                if hpe is None:
                    self.log("❌ [Hotpad Export] hotpad_engine module missing.")
                else:
                    run_flags = getattr(self, "_run_flags", {}) or {}
                    use_comma = bool(run_flags.get("use_comma", False))
                    save_audit = bool(run_flags.get("hotpad_audit_video", True))
                    sum_csv, ev_csv = hpe.export_hotpad_results(
                        hotpad_results,
                        self.output_base_dir,
                        use_comma=use_comma,
                        save_audit_video=save_audit,
                        log_cb=self.log,
                    )
                    for r in hotpad_results:
                        if r.get("uid"):
                            self.update_row_status(r["uid"], f"Saved ({r.get('summary', {}).get('total_events', 0)} events)")
                    self.log(f"✔ Hotpad Summary CSV: {os.path.abspath(sum_csv)}")
                    self.log(f"✔ Hotpad Events CSV:  {os.path.abspath(ev_csv)}")
                if not ladder_results:
                    self.pending_results.clear()
                    return

            master_csv = os.path.join(self.output_base_dir, "Minden_Egyed_Meresi_Adatai.csv")

            csv_headers = [
                'Egyed_ID', 'Video_Fajl', 'Futas_Sorszam', 'Irany',
                'Belepesi_Ido_mp', 'Kilepesi_Ido_mp',
                'Teljes_Athaladasi_Ido_mp', 'Netto_Mozgasi_Ido_mp',
                'Melynyulasok_Szama', 'Mancs_Labhiba_Db',
                'Mellso_Labhiba_Db', 'Hatso_Labhiba_Db',
                'Enyhe_Megcsuszas_Db', 'Mely_Leleses_Db',
                'Orr_Lenezes_Db', 'Hatso_Farok_Db',
                'Melynyulasok_Idopontjai_mp',
                'Megallasok_Szama', 'Megallasok_OsszIdeje_mp', 'Megallasok_Intervallumai_Tol_Ig',
                'Mikro_Megtorpanas_Db', 'Mikro_Megtorpanas_Ido_mp',
                'Sebesseg_Ingadozas_CV', 'Mozgas_Darabossag_Jerk', 'Testtartas_Imbolygas_px', 'Mozgasi_Rendezetlenseg_Index',
                'Skala_px_per_cm',
                'Megtett_Ut_cm', 'Atlagsebesseg_cm_mp', 'Max_Sebesseg_cm_mp',
                'Megtett_Ut_px', 'Atlagsebesseg_px_mp', 'Max_Sebesseg_px_mp',
                'Start_Zona_Ido_mp', 'Start_Lenyulas_Db', 'Start_Megallas_Db',
                'Kozep_Zona_Ido_mp', 'Kozep_Lenyulas_Db', 'Kozep_Megallas_Db',
                'Cel_Zona_Ido_mp', 'Cel_Lenyulas_Db', 'Cel_Megallas_Db'
            ]

            write_new_master = not os.path.exists(master_csv)
            if not write_new_master:
                try:
                    with open(master_csv, mode='r', encoding='utf-8-sig') as f_chk:
                        first_line = f_chk.readline().strip()
                    # renamed from Bizonytalansagi_Index_Pct: it is a movement-irregularity heuristic, not a statistical uncertainty
                    if "Mozgasi_Rendezetlenseg_Index" not in first_line and "Bizonytalansagi_Index_Pct" not in first_line:
                        write_new_master = True
                except (OSError, UnicodeDecodeError):
                    write_new_master = True

            if write_new_master:
                with open(master_csv, mode='w', newline='', encoding='utf-8-sig') as f:
                    writer = csv.writer(f, delimiter=';')
                    writer.writerow(csv_headers)

            results_to_export = ladder_results
            for res in results_to_export:
                uid = res["uid"]
                video_name = res["video_name"]
                animal_id = res["animal_id"]
                safe_id = res["safe_id"]
                output_dir = res["output_dir"]
                first_frame = decode_frame_compressed(res["first_frame_buf"])
                faded_bg_template = decode_frame_compressed(res["faded_bg_buf"])
                master_white_canvas = decode_frame_compressed(res["master_white_buf"])
                roi_data = res["roi_data"]
                runs = res["runs"]
                session_traj = res.get("session_trajectory", [])

                (rx, ry, rw, rh, left_gate_x, right_gate_x, _, _,
                 _, fault_pct, z_active, kin_active, _, _, _gate_dist_cm, px_per_cm, *_) = roi_data

                os.makedirs(output_dir, exist_ok=True)
                csv_filename = os.path.join(output_dir, f"egyed_{safe_id}_meresi_adatok.csv")

                all_video_trajectories = []
                all_video_valid_dips = []
                video_csv_rows = []

                for r in runs:
                    run_count = r["run_num"]
                    direction = r.get("direction", "FORWARD")
                    start_time = r["start_time"]
                    end_time = r["end_time"]
                    transit_time = r["transit_time"]
                    clean_canvas = decode_frame_compressed(r["clean_canvas_buf"])
                    freeze_events = r["freezes"]
                    trajectory = r["trajectory"]
                    zone_times = r["zone_times"]

                    valid_dips = [d for d in r["dips"] if d["valid"]]
                    dip_count = len(valid_dips)
                    paw_faults = sum(1 for d in valid_dips if d.get("dlc_code") == "PAW")
                    fore_paw_faults = sum(
                        1 for d in valid_dips
                        if d.get("dlc_code") == "PAW"
                        and DLCAddonManager.resolve_limb_subtype(
                            d.get("dlc_code"), d.get("dlc_part"), d.get("dlc_subcode")
                        ) == "FOREPAW"
                    )
                    hind_paw_faults = sum(
                        1 for d in valid_dips
                        if d.get("dlc_code") == "PAW"
                        and DLCAddonManager.resolve_limb_subtype(
                            d.get("dlc_code"), d.get("dlc_part"), d.get("dlc_subcode")
                        ) == "HINDPAW"
                    )
                    if fore_paw_faults + hind_paw_faults < paw_faults:
                        fore_paw_faults += (paw_faults - (fore_paw_faults + hind_paw_faults))

                    def _depth_mm(d, ppc=px_per_cm):
                        return float(d["dip_depth_mm"]) if d.get("dip_depth_mm") is not None \
                            else dip_depth_mm(d.get("dip_depth", 0.0), ppc)

                    minor_slips_cnt = sum(1 for d in valid_dips if d.get("dlc_code") == "PAW" and _depth_mm(d) < 20.0)
                    deep_falls_cnt = sum(1 for d in valid_dips if d.get("dlc_code") == "PAW" and _depth_mm(d) >= 20.0)
                    nose_peeks = sum(1 for d in valid_dips if d.get("dlc_code") == "NOSE")
                    hind_tails = sum(1 for d in valid_dips if d.get("dlc_code") == "HIND_TAIL")

                    all_video_trajectories.append(trajectory)
                    all_video_valid_dips.extend(valid_dips)

                    freeze_count = len(freeze_events)
                    freeze_sec_total = sum(ev[2] for ev in freeze_events)
                    net_moving_time = max(0.0, transit_time - freeze_sec_total)

                    micro_hes_events = r.get("micro_hesitations", [])
                    micro_hes_cnt = len(micro_hes_events)
                    micro_hes_sec = sum(ev[2] for ev in micro_hes_events)

                    vel_cv = float(r.get("vel_cv", 0.0))
                    jerk_score = float(r.get("jerk_score", 0.0))
                    postural_sway_px = float(r.get("postural_sway_px", 0.0))
                    raw_uncertainty = (
                        14.0 * min(1.5, vel_cv)
                        + 3.5 * micro_hes_cnt
                        + 8.0 * freeze_count
                        + 2.5 * nose_peeks
                        + 2.0 * max(0.0, postural_sway_px / px_scale(px_per_cm) - 1.2)  # sway in pixels at the 20 px/cm reference
                        + 0.45 * jerk_score
                        + 12.0 * minor_slips_cnt
                        + 22.0 * deep_falls_cnt
                    )
                    uncertainty_pct = float(np.clip(100.0 * np.tanh(raw_uncertainty / 85.0), 0.0, 99.5))

                    r_roi = r.get("roi_data", roi_data)
                    r_rx, r_ry, r_rw, r_rh = r_roi[0], r_roi[1], r_roi[2], r_roi[3]
                    r_lg, r_rg = r_roi[4], r_roi[5]
                    r_fault_pct = r_roi[9]
                    r_fault_y_local = int(r_rh * (r_fault_pct / 100.0))
                    r_zw = (r_rg - r_lg) / 3.0
                    r_z1 = r_lg + r_zw
                    r_z2 = r_lg + 2.0 * r_zw
                    r_first = decode_frame_compressed(r["first_frame_buf"]) if r.get("first_frame_buf") is not None else first_frame
                    r_faded = decode_frame_compressed(r["faded_bg_buf"]) if r.get("faded_bg_buf") is not None else faded_bg_template

                    for idx_pt, d in enumerate(valid_dips, start=1):
                        if d["save_crop"]:
                            snap = decode_frame_compressed(d["frame_buf"])
                            if snap is not None:
                                ox, oy = d.get("roi_offset", (r_rx, r_ry))
                                if d.get("fault_curve_poly") is not None:
                                    sh_snap, sw_snap = snap.shape[:2]
                                    f_curve = eval_fault_curve_poly_local(d["fault_curve_poly"], sw_snap, sh_snap)
                                    xs_c = np.linspace(0, sw_snap - 1, 72, dtype=np.int32)
                                    pts_c = np.array([[int(x), int(f_curve[int(x)])] for x in xs_c], dtype=np.int32)
                                    cv2.polylines(snap, [pts_c.reshape(-1, 1, 2)], False, (0, 0, 255), 2, cv2.LINE_AA)
                                elif "rail_slope" in d and "rail_intercept" in d:
                                    sw_snap = snap.shape[1]
                                    fy0 = int(round(d["rail_intercept"] + 14.0))
                                    fy1 = int(round(d["rail_slope"] * (sw_snap - 1) + d["rail_intercept"] + 14.0))
                                    cv2.line(snap, (0, fy0), (sw_snap - 1, fy1), (0, 0, 255), 1)
                                elif "fault_y_at_dip" in d:
                                    fy_d = int(round(d["fault_y_at_dip"]))
                                    cv2.line(snap, (ox, fy_d), (ox + r_rw, fy_d), (0, 0, 255), 1)
                                else:
                                    cv2.line(snap, (ox, oy + r_fault_y_local), (ox + r_rw, oy + r_fault_y_local), (0, 0, 255), 1)
                                anat = d.get("anatomy")
                                if anat is not None:
                                    self._draw_rodent_skeleton(snap, anat, offset_x=ox, offset_y=oy)
                                cv2.circle(snap, (d["x"], d["y"]), 16, (0, 0, 255), 3)
                                part_lbl = d.get("dlc_part", "")
                                cv2.putText(
                                    snap,
                                    f"ID #{animal_id} | Run #{run_count} | Dip #{idx_pt} ({d['sec']:.2f}s) [{part_lbl}]",
                                    (25, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2
                                )
                                snap_path = os.path.join(output_dir, f"egyed_{safe_id}_futas_{run_count}_lenyulas_{idx_pt}.jpg")
                                save_image_unicode(snap_path, snap)

                    zone_dips = [0, 0, 0]
                    zone_freezes = [0, 0, 0]
                    for d in valid_dips:
                        zx_d = d.get("zone_x", d["x"])
                        if zx_d < r_z1:
                            zone_dips[0] += 1
                        elif zx_d < r_z2:
                            zone_dips[1] += 1
                        else:
                            zone_dips[2] += 1

                    for _, _, _, fx, _ in freeze_events:
                        if fx < r_z1:
                            zone_freezes[0] += 1
                        elif fx < r_z2:
                            zone_freezes[1] += 1
                        else:
                            zone_freezes[2] += 1

                    freeze_intervals_str = (
                        " | ".join(f"{fs:.2f}s-{fe:.2f}s ({fd:.2f}s)" for fs, fe, fd, _, _ in freeze_events)
                        if freeze_events else "None"
                    )
                    dip_times_str = (
                        ", ".join(f"{d['sec']:.2f}s[{d.get('dlc_code', 'PAW')}]" for d in valid_dips)
                        if valid_dips else "None"
                    )

                    if r_faded is not None and clean_canvas is not None:
                        if clean_canvas.shape[:2] != r_faded.shape[:2]:
                            clean_canvas = cv2.resize(clean_canvas, (r_faded.shape[1], r_faded.shape[0]))
                        run_with_faded_ladder = np.minimum(r_faded, clean_canvas)
                    elif r_faded is not None:
                        run_with_faded_ladder = r_faded.copy()
                    elif clean_canvas is not None:
                        run_with_faded_ladder = clean_canvas.copy()
                    else:
                        run_with_faded_ladder = np.full((max(64, int(r_rh)), max(64, int(r_rw)), 3), 255, dtype=np.uint8)

                    if z_active:
                        cv2.line(run_with_faded_ladder, (int(r_z1), r_ry), (int(r_z1), r_ry + r_rh), (150, 150, 150), 1, cv2.LINE_AA)
                        cv2.line(run_with_faded_ladder, (int(r_z2), r_ry), (int(r_z2), r_ry + r_rh), (150, 150, 150), 1, cv2.LINE_AA)

                    faded_base_for_hm = run_with_faded_ladder.copy()

                    for idx_pt, d in enumerate(valid_dips, start=1):
                        dx, dy, d_sec = int(d.get("zone_x", d["x"])), int(d.get("summary_y", d["y"])), d["sec"]
                        short_code = d.get("dlc_code", "PAW")
                        cv2.circle(run_with_faded_ladder, (dx, dy), 12, (0, 0, 255), 2)
                        cv2.putText(
                            run_with_faded_ladder, f"#{idx_pt}[{short_code}] ({d_sec:.2f}s)", (dx - 30, dy + 26),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 2
                        )

                    info_line1 = (
                        f"ID #{animal_id} | Run #{run_count} ({direction}) | "
                        f"Total: {transit_time:.2f}s | Net: {net_moving_time:.2f}s | "
                        f"Vel: {r['avg_speed_cm_s']:.1f} cm/s"
                    )
                    info_line2 = (
                        f"Dips: {dip_count} (Paw:{paw_faults}[F:{fore_paw_faults}/H:{hind_paw_faults}], Nose:{nose_peeks}) | "
                        f"Freezes: {freeze_count} | Hesit: {micro_hes_cnt} | Irregularity index: {uncertainty_pct:.1f}"
                    )

                    cv2.rectangle(run_with_faded_ladder, (18, 16), (int(run_with_faded_ladder.shape[1] * 0.96), 72), (255, 255, 255), -1)
                    cv2.rectangle(run_with_faded_ladder, (18, 16), (int(run_with_faded_ladder.shape[1] * 0.96), 72), (0, 0, 0), 1)
                    cv2.putText(run_with_faded_ladder, info_line1, (28, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1)
                    cv2.putText(run_with_faded_ladder, info_line2, (28, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180, 0, 0), 1)

                    run_img_name = f"egyed_{safe_id}_futas_{run_count}_osszefoglalo.jpg"
                    save_image_unicode(os.path.join(output_dir, run_img_name), run_with_faded_ladder)

                    if kin_active:
                        hm_title = f"ID #{animal_id} Run #{run_count} Heatmap & Speed Profile"
                        run_hm = self._generate_heatmap_image(
                            r_first, [trajectory], valid_dips, hm_title, blend_alpha=0.48, draw_dip_circles_red=False
                        )
                        save_image_unicode(os.path.join(output_dir, f"egyed_{safe_id}_futas_{run_count}_heatmap.jpg"), run_hm)

                        run_faded_hm = self._generate_heatmap_image(
                            faded_base_for_hm, [trajectory], valid_dips, hm_title, blend_alpha=0.42, draw_dip_circles_red=True
                        )
                        save_image_unicode(os.path.join(output_dir, f"egyed_{safe_id}_futas_{run_count}_halvany_heatmap.jpg"), run_faded_hm)

                    fn = self._fmt_num
                    run_video_name = r.get("video_name", video_name)
                    row_data = [
                        self._sanitize_csv_cell(str(animal_id)),
                        self._sanitize_csv_cell(str(run_video_name)),
                        run_count,
                        self._sanitize_csv_cell(str(direction)),
                        fn(start_time), fn(end_time),
                        fn(transit_time), fn(net_moving_time),
                        dip_count, paw_faults,
                        fore_paw_faults, hind_paw_faults,
                        minor_slips_cnt, deep_falls_cnt,
                        nose_peeks, hind_tails,
                        self._sanitize_csv_cell(str(dip_times_str)),
                        freeze_count, fn(freeze_sec_total),
                        self._sanitize_csv_cell(str(freeze_intervals_str)),
                        micro_hes_cnt, fn(micro_hes_sec),
                        fn(vel_cv, "{:.3f}"), fn(jerk_score, "{:.1f}"), fn(postural_sway_px, "{:.2f}"), fn(uncertainty_pct, "{:.1f}"),
                        fn(px_per_cm),
                        fn(r['path_len_cm']),
                        fn(r['avg_speed_cm_s']),
                        fn(r['max_speed_cm_s']),
                        fn(r['path_len_px'], "{:.1f}"),
                        fn(r['avg_speed_px_s'], "{:.1f}"),
                        fn(r['max_speed_px_s'], "{:.1f}"),
                        fn(zone_times[0]), zone_dips[0], zone_freezes[0],
                        fn(zone_times[1]), zone_dips[1], zone_freezes[1],
                        fn(zone_times[2]), zone_dips[2], zone_freezes[2]
                    ]
                    video_csv_rows.append(row_data)

                with open(csv_filename, mode='w', newline='', encoding='utf-8-sig') as f_vid:
                    writer_vid = csv.writer(f_vid, delimiter=';')
                    writer_vid.writerow(csv_headers)
                    writer_vid.writerows(video_csv_rows)

                if video_csv_rows:
                    with open(master_csv, mode='a', newline='', encoding='utf-8-sig') as f_master:
                        writer_master = csv.writer(f_master, delimiter=';')
                        writer_master.writerows(video_csv_rows)

                saved_runs_for_video = len(runs)
                if saved_runs_for_video > 0:
                    if faded_bg_template is not None and master_white_canvas is not None:
                        if master_white_canvas.shape[:2] != faded_bg_template.shape[:2]:
                            master_white_canvas = cv2.resize(master_white_canvas, (faded_bg_template.shape[1], faded_bg_template.shape[0]))
                        master_faded_clean = np.minimum(faded_bg_template, master_white_canvas)
                    elif faded_bg_template is not None:
                        master_faded_clean = faded_bg_template.copy()
                    else:
                        master_faded_clean = master_white_canvas.copy() if master_white_canvas is not None else first_frame.copy()
                    master_faded = master_faded_clean.copy()
                    summary_title = f"ID #{animal_id} Summary ({saved_runs_for_video} runs) - {video_name}"
                    cv2.putText(master_faded, summary_title, (25, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 0, 0), 2)
                    save_image_unicode(
                        os.path.join(output_dir, f"egyed_{safe_id}_OSSZESITETT_{saved_runs_for_video}_futas.jpg"),
                        master_faded
                    )

                    if kin_active:
                        master_hm_title = f"ID #{animal_id} COMBINED Heatmap & Velocity ({saved_runs_for_video} runs)"
                        master_hm = self._generate_heatmap_image(
                            first_frame, all_video_trajectories, all_video_valid_dips, master_hm_title,
                            blend_alpha=0.48, draw_dip_circles_red=False
                        )
                        save_image_unicode(os.path.join(output_dir, f"egyed_{safe_id}_OSSZESITETT_heatmap.jpg"), master_hm)

                        master_faded_hm = self._generate_heatmap_image(
                            master_faded_clean, all_video_trajectories, all_video_valid_dips, master_hm_title,
                            blend_alpha=0.42, draw_dip_circles_red=True
                        )
                        save_image_unicode(os.path.join(output_dir, f"egyed_{safe_id}_OSSZESITETT_halvany_heatmap.jpg"), master_faded_hm)

                # Export continuous 100% whole-session trajectory if session trajectory was tracked
                if session_traj and kin_active:
                    session_hm = self._generate_heatmap_image(
                        first_frame, [session_traj], all_video_valid_dips,
                        f"ID #{animal_id} FULL SESSION Continuous Trajectory (100% Movement)",
                        blend_alpha=0.45, draw_dip_circles_red=True
                    )
                    save_image_unicode(os.path.join(output_dir, f"egyed_{safe_id}_TELJES_SESSION_heatmap.jpg"), session_hm)

                self.update_row_status(uid, f"Saved ({saved_runs_for_video} runs)")
                self.log(f"✔ Saved: {video_name} -> ID #{animal_id} ({saved_runs_for_video} runs)")

            # Export paired overhead lateral drift & cross-camera summary CSVs if moving-camera overhead recordings were analyzed
            overhead_snap = list(getattr(self, "_pending_overhead_results", []) or [])
            if overhead_snap:
                ov_csv = os.path.join(self.output_base_dir, "felulrol_drift_adatok.csv")
                ov_headers = [
                    "Egyed_ID", "Felulrol_Video", "Futas_Sorszam", "Irany",
                    "Belepesi_Ido_mp", "Kilepesi_Ido_mp", "Athaladasi_Ido_mp",
                    "Megtett_Ut_cm", "Atlagsebesseg_cm_mp", "Max_Sebesseg_cm_mp",
                    "Lateral_Drift_Mean_Abs_cm", "Lateral_Drift_SD_cm", "Lateral_Drift_Max_cm",
                    "Lateral_Bias_cm", "Lateral_Total_Travel_cm", "Straightness_Index",
                ]
                with open(ov_csv, "w", newline="", encoding="utf-8-sig") as f_ov:
                    w_ov = csv.writer(f_ov, delimiter=";")
                    w_ov.writerow(ov_headers)
                    for ov_res in overhead_snap:
                        for r_ov in ov_res.get("runs", []):
                            w_ov.writerow([
                                self._sanitize_csv_cell(str(ov_res["subject_id"])),
                                self._sanitize_csv_cell(str(ov_res["video_name"])),
                                r_ov["run_num"],
                                self._sanitize_csv_cell(str(r_ov["direction"])),
                                f"{r_ov['start_time_s']:.3f}",
                                f"{r_ov['end_time_s']:.3f}",
                                f"{r_ov['transit_time_s']:.3f}",
                                f"{r_ov['path_len_cm']:.2f}",
                                f"{r_ov['avg_speed_cm_s']:.2f}",
                                f"{r_ov['max_speed_cm_s']:.2f}",
                                f"{r_ov['lateral_drift_mean_abs_cm']:.3f}",
                                f"{r_ov['lateral_drift_sd_cm']:.3f}",
                                f"{r_ov['lateral_drift_max_cm']:.3f}",
                                f"{r_ov['lateral_bias_cm']:+.3f}",
                                f"{r_ov['lateral_total_travel_cm']:.2f}",
                                f"{r_ov['straightness_index']:.4f}",
                            ])
                self.log(f"Overhead Drift CSV: {os.path.abspath(ov_csv)}")

                if results_to_export:
                    ov_by_id = {str(ov_r["subject_id"]): ov_r for ov_r in overhead_snap}
                    paired_csv = os.path.join(self.output_base_dir, "parositott_osszesito.csv")
                    paired_headers = [
                        "Egyed_ID", "MTS_Video", "MTS_Runs",
                        "MTS_Mean_Transit_s", "MTS_Mean_Speed_cm_s", "MTS_Total_Paw_Faults",
                        "MTS_Forepaw_Faults", "MTS_Hindpaw_Faults", "MTS_Nose_Dips", "MTS_Scale_px_per_cm",
                        "Felulrol_Video", "Felulrol_Runs",
                        "Felulrol_Mean_Transit_s", "Felulrol_Mean_Speed_cm_s",
                        "Felulrol_Mean_Drift_SD_cm", "Felulrol_Max_Drift_cm", "Felulrol_Mean_Bias_cm",
                        "Speed_Diff_Pct",
                    ]
                    with open(paired_csv, "w", newline="", encoding="utf-8-sig") as f_pr:
                        w_pr = csv.writer(f_pr, delimiter=";")
                        w_pr.writerow(paired_headers)
                        for res in results_to_export:
                            sid = str(res["animal_id"])
                            r_list = res.get("runs", [])
                            px_cm = res["roi_data"][15] if len(res.get("roi_data", ())) > 15 else 0.0
                            mts_t = float(np.mean([rx["transit_time"] for rx in r_list])) if r_list else 0.0
                            mts_v = float(np.mean([rx["avg_speed_cm_s"] for rx in r_list])) if r_list else 0.0
                            paws = fore = hind = nose = 0
                            for rx in r_list:
                                for d in rx.get("dips", []):
                                    if not d.get("valid", True):
                                        continue
                                    code = d.get("dlc_code")
                                    sub = d.get("dlc_subcode")
                                    if code == "PAW":
                                        paws += 1
                                        if sub == "HINDPAW":
                                            hind += 1
                                        else:
                                            fore += 1
                                    elif code == "NOSE":
                                        nose += 1
                            ov = ov_by_id.get(sid)
                            ov_runs = ov.get("runs", []) if ov else []
                            ov_name = ov["video_name"] if ov else ""
                            ov_t = float(np.mean([rx["transit_time_s"] for rx in ov_runs])) if ov_runs else 0.0
                            ov_v = float(np.mean([rx["avg_speed_cm_s"] for rx in ov_runs])) if ov_runs else 0.0
                            ov_sd = float(np.mean([rx["lateral_drift_sd_cm"] for rx in ov_runs])) if ov_runs else 0.0
                            ov_mx = float(np.max([rx["lateral_drift_max_cm"] for rx in ov_runs])) if ov_runs else 0.0
                            ov_bias = float(np.mean([rx["lateral_bias_cm"] for rx in ov_runs])) if ov_runs else 0.0
                            spd_diff_pct = ((mts_v - ov_v) / max(0.1, ov_v) * 100.0) if (mts_v > 0 and ov_v > 0) else 0.0
                            w_pr.writerow([
                                self._sanitize_csv_cell(sid), self._sanitize_csv_cell(str(res["video_name"])), len(r_list),
                                f"{mts_t:.2f}", f"{mts_v:.2f}", paws, fore, hind, nose, f"{px_cm:.2f}",
                                self._sanitize_csv_cell(str(ov_name)), len(ov_runs),
                                f"{ov_t:.2f}" if ov_runs else "",
                                f"{ov_v:.2f}" if ov_runs else "",
                                f"{ov_sd:.3f}" if ov_runs else "",
                                f"{ov_mx:.3f}" if ov_runs else "",
                                f"{ov_bias:+.3f}" if ov_runs else "",
                                f"{spd_diff_pct:+.1f}%" if (mts_v > 0 and ov_v > 0) else "",
                            ])
                    self.log(f"Paired Summary CSV: {os.path.abspath(paired_csv)}")

            self.pending_results.clear()
            self._pending_overhead_results.clear()
            self.log("\n==========================================")
            self.log("ALL EXPORTS COMPLETED SUCCESSFULLY!")
            self.log(f"Master CSV: {os.path.abspath(master_csv)}")
            self.log("==========================================")
        except Exception as e:
            self.log(f"❌ Export error: {e}")
        finally:
            try:
                self._post_ui(self.reset_ui)
            except (RuntimeError, TclError) as e:
                logger.debug("Final UI reset dispatch skipped: %s", e)


    def stop_analysis(self):
        self.is_running = False
        self.pending_results.clear()
        self.log("Stopping... closing worker threads cleanly...")


def main():
    """Start the desktop GUI (kept so ``python MouseTracker.py`` still opens the workstation)."""
    import MouseTrackerGUI
    MouseTrackerGUI.main()


if __name__ == "__main__":
    main()
