# 🐁 MouseAnalyzer PRO

A high-performance, multi-threaded scientific desktop workstation for automated rodent behavioral analysis across three experimental paradigms: **static horizontal ladder** tracking & foot-fault (*paw slip*) classification, **panning / moving-camera horizontal ladder** tracking with cylindrical panorama stitching + overhead lateral-drift pairing, and top-view **Hotpad (Hotplate)** behavioral event analysis. Combines sub-pixel OpenCV morphological segmentation, Kalman & elastic ladder-sag tracking, DeepLabCut 3.x integration, and a specialized **9-Keypoint Rodent Pose AI (`mouse_pose_ai.pt`)**.

---

## ✨ Key Features

* **🚀 Hardware Acceleration & Zero-Copy Async Prefetch:**
  * Automatic compute device detection supporting **Apple Silicon Metal (MPS)**, **NVIDIA CUDA**, and **OpenCL (UMat)** alongside multi-threaded `AsyncVideoReader` zero-copy ROI frame prefetching and cached static background morphology.
* **🦴 9-Keypoint Rodent Pose AI & Anatomical Dip Classification:**
  * Real-time dual-engine inference (`ParallelYoloOpenCVEngine`) combining custom 9-keypoint pose estimation (*Snout, Head, Shoulder, Forepaw, Spine, Hip, Hindpaw, Tail Base, Tail Tip*) with sub-pixel morphological segmentation and pink-skin chromaticity scoring.
  * Automatically distinguishes **Forepaw faults**, **Hindpaw faults**, **Snout explorations**, and **Tail dips** using language-independent canonical limb subcodes (`FOREPAW`, `HINDPAW`, `NOSE`, `HIND_TAIL`), while categorizing slips into minor slips vs. deep falls.
  * Optional **DeepLabCut (*SuperAnimal-Quadruped*)** addon integration and Active Learning training dataset export.
* **🎯 Robust Protocol & Gate Lifecycle (`ROIConfig`):**
  * Automatic adaptive ladder ROI, rung keypoint, and Start/Goal gate calibration (`AutoAdaptiveLadderEngine`) backed by an immutable `ROIConfig` dataclass.
  * Multi-run protocol state machine (`WAIT_FOR_RUN_1` $\to$ `RUNNING_1` $\to \dots \to$ `SESSION_COMPLETED`) with optional Left-to-Right heading lock, bidirectional tracking, and automatic diagnostics for incomplete runs at video EOF.
  * Tracks transit time, net moving time, freezing intervals, micro-hesitations, velocity CV, jerk score, postural sway, and composite uncertainty index (%).
* **🧠 Interactive AI Training & Preview Studio:**
  * Built-in dataset harvester & interactive keypoint annotator (`🧠 AI Training & Preview`) to inspect candidate frames, drag/place manual paw/snout/tail keypoints, exclude blurred frames, and fine-tune `mouse_pose_ai.pt` or `rodent_detector.pt` in-process via a unified PyInstaller-safe training pipeline (`_run_yolo_training_pipeline`).
* **🔍 Interactive Event Inspector & Colorblind-Safe Exports:**
  * Post-analysis review workstation with zoom/pan, 1-click body-part reclassification (`[1]` Forepaw, `[2]` Hindpaw, `[3]` Snout, `[4]` Tail), `Shift+Click` point relocation, and `[Space]` validity toggling.
  * Generates colorblind-accessible (Magenta $\to$ Amber $\to$ Cyan) velocity-graded trajectory heatmaps and formula-sanitized individual & master CSV reports (`Minden_Egyed_Meresi_Adatai.csv`).
* **🔥 Hotpad (Hotplate) Top-View Behavioral Analysis (`hotpad_engine.py`):**
  * Automatic timer start (`t0`: experimenter hand/tail-hold exit with all 4 paws on the plate) and configurable cutoff / hand re-entry end (`30.0s` default).
  * **DeepLabCut 3.x** (`SuperAnimal-TopViewMouse`, optional with OpenCV fallback) + OpenCV multi-channel fusion to detect **Rearing**, **Paw Licking**, and **Jump / Flinch** events with video & relative timestamps.
  * Built-in interactive **Hotpad Event Review Workstation** (`open_hotpad_review_window`) with `t0` nudging, event reclassification and validity toggling, annotated audit video (`.mp4`) export, summary/events CSV reports, and headless CLI batching (`scripts/analyze_hotpad_batch.py`).
* **🎥 Moving-Camera Cylindrical Panorama & Overhead Drift (`moving_camera_engine.py`):**
  * Supports interlaced panning side-view `.MTS`/`.M2TS` ladder recordings via deinterlacing, `CylindricalPanoramaBuilder` (Lucas-Kanade optical flow + SIFT keyframe loop closure + luminance-normalized median mouse-free panorama stitching), curved ladder rail fitting (`fit_panorama_rail_curve`), and automatic red Start/Finish gate trimming.
  * Panoramic background-subtraction paw-slip & nose-dip detector (`detect_panorama_bg_dip`) to suppress static rungs, acrylic cages, and handler gloves.
  * Automatic pairing with static overhead corridor videos (`*felulrol*.MOV`) for lateral drift (SD, max, bias, straightness) and cross-camera speed validation via `scripts/analyze_moving_batch.py`.
* **🌐 Cloud & Teams Video Support (SSRF & DNS Rebinding Hardened):**
  * Supports local video files (`.mp4`, `.avi`, `.mov`, `.mkv`, `.mts`, `.m2ts`), synced Microsoft Teams / OneDrive Files On-Demand placeholders, and direct cloud video URLs with SSRF IP validation, post-connect peer socket verification (`_validate_peer_socket`) against DNS rebinding, and strict stream size-cap enforcement.

---

## 📁 Repository Structure

```text
├── .github/workflows/build.yml        # Automated CI test suite & Windows/macOS release builder
├── assets/
│   ├── icon.icns                      # macOS application bundle icon
│   ├── icon.ico                       # Windows executable & window icon
│   ├── ladder_model.json              # Default calibrated 30-rung (530 mm) ladder geometry
│   └── mouse_pose_ai.pt               # Pre-trained 9-keypoint Rodent Pose YOLOv8 model
├── docs/
│   ├── AUTOMATA_FUTTATAS.md           # Headless batch automation guide
│   ├── CSV_COLUMNS_EXPLANATION.md     # English explanation of exported CSV columns
│   └── CSV_OSZLOPOK_MAGYARAZATA.md    # Hungarian explanation of exported CSV columns
├── scripts/
│   ├── analyze_hotpad_batch.py        # Headless Hotpad (hotplate) batch CLI
│   ├── analyze_moving_batch.py        # Moving-camera panorama & overhead drift batch CLI
│   ├── batch_analyze.py               # Headless static/moving ladder batch CLI
│   ├── detect_red_gates.py            # Red gate detector utility
│   ├── make_audit_sheets.py           # Audit contact-sheet generator
│   └── verify_exports.py              # Export consistency & image integrity checker
├── tests/
│   ├── test_hotpad.py                 # Hotpad top-view engine & CSV/review tests
│   ├── test_ladder_geometry.py        # Ladder geometry, registration & ortho panorama tests
│   ├── test_mousetracker.py           # Automated core unit & security test suite
│   └── test_moving_camera.py          # Moving-camera panorama, drift & dip tests
├── hotpad_engine.py                   # Top-view Hotpad (hotplate) detection & review engine
├── ladder_geometry.py                 # Calibrated ladder geometry & orthographic panorama engine
├── moving_camera_engine.py            # Panning ladder cylindrical panorama & drift engine
├── LICENSE                            # MIT License
├── MouseTracker.py                    # Headless analysis engine (no tkinter needed): queue, tracking, export
├── MouseTrackerGUI.py                 # Tk workstation window on top of the engine
└── README.md                          # Documentation
```

---

## 💾 Installation & Standalone Binaries

Pre-compiled standalone releases (`.exe` for Windows and `.dmg` for macOS) are built automatically on version tags via GitHub Actions:

### Windows (`.exe`)
1. Download `MouseAnalyzer_PRO.exe` from the latest GitHub Release.
2. Double-click to launch *(no Python installation required)*.

### macOS (`.dmg`)
1. Download `MouseAnalyzer_PRO_macOS.dmg` from the latest GitHub Release.
2. Open the disk image and drag **MouseAnalyzer PRO** into your **Applications** folder.
3. *Note:* If macOS Gatekeeper prompts on first launch, right-click (or Control-click) the app icon and select **Open**.

---

## 🛠️ Running from Source & Tests

Ensure Python 3.10+ is installed, then install the dependencies:

```bash
pip install opencv-python numpy numba ultralytics torch torchvision pillow yt-dlp
```

Launch the workstation:

```bash
python MouseTrackerGUI.py   # (python MouseTracker.py does the same)
```

The analysis engine itself needs no display and no tkinter: `import MouseTracker as mt; app = mt.PerVideoIDTrackerApp()` gives a headless session (this is what the batch scripts and MouseKinetics Studio use).

Headless CLI batch pipelines (Moving-Camera + Overhead Drift & Hotpad):

```bash
python scripts/analyze_moving_batch.py --input "/path/to/videos" --out "/path/to/results" --stride 2 --runs 3 --audit-video
python scripts/analyze_hotpad_batch.py --videos "/path/to/hotpad" --out "/path/to/hotpad_results" --cutoff 30.0 --audit-video
```

Run the automated unit and security test suite:

```bash
python -m unittest discover -s tests -v
```

Run static analysis / linting (`ruff`):

```bash
ruff check --select E9,F,B MouseTracker.py MouseTrackerGUI.py tests/test_headless_session.py moving_camera_engine.py ladder_geometry.py hotpad_engine.py tests/test_mousetracker.py tests/test_moving_camera.py tests/test_ladder_geometry.py tests/test_hotpad.py scripts/batch_analyze.py scripts/analyze_moving_batch.py scripts/analyze_hotpad_batch.py stats_engine.py scripts/statisztika_jelentes.py tests/test_stats_engine.py
```

---

## 📊 Round statistics

```bash
python scripts/statisztika_jelentes.py "<round>/statisztika_config.json"
```

Group comparison (mixed models, Kaplan–Meier / log-rank, FDR), figures, blinded validation sample and a PDF report from the results of one experimental round. Method notes: `docs/STATISZTIKA.md`.

## 📜 Changelog

See [`CHANGELOG.md`](CHANGELOG.md).

