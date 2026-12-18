import os
import gc
import sys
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
# DESKTOP GUI LIVES IN mouseanalyzer_app.py (Tkinter is not needed by the engine)
# ==============================================================================
_GUI_NAMES = frozenset({"PerVideoIDTrackerApp", "ToolTip", "apply_window_icon", "main", "tk"})


def __getattr__(name):
    """Backward compatible access (``MouseTracker.PerVideoIDTrackerApp`` ...): the GUI module loads on first use."""
    if name in _GUI_NAMES:
        import mouseanalyzer_app
        return getattr(mouseanalyzer_app, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if __name__ == "__main__":
    sys.modules.setdefault("MouseTracker", sys.modules["__main__"])
    import mouseanalyzer_app
    mouseanalyzer_app.main()
