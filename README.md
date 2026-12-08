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
├── MouseTracker.py                    # Main GUI workstation & core tracking engine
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
python MouseTracker.py
```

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
ruff check --select E9,F,B MouseTracker.py moving_camera_engine.py ladder_geometry.py hotpad_engine.py tests/test_mousetracker.py tests/test_moving_camera.py tests/test_ladder_geometry.py tests/test_hotpad.py scripts/batch_analyze.py scripts/analyze_moving_batch.py scripts/analyze_hotpad_batch.py stats_engine.py scripts/statisztika_jelentes.py tests/test_stats_engine.py
```

---

## 📦 Release Notes (`v1.6.12`)

* **📊 Round statistics and report (`stats_engine.py`, `scripts/statisztika_jelentes.py`):** one command turns all ladder and hotpad results of an experimental round into group comparisons, figures, a blinded validation sample and a PDF report. The round folder holds `allatok.csv` (animal → group / dose / covariate, `Bevon` to exclude) and `statisztika_config.json` (time points, result folders, comparisons).
  ```bash
  python scripts/statisztika_jelentes.py "<round>/statisztika_config.json" --out "<round>/statisztika_v1.6.12"
  ```
  * Ladder: every run is a row; linear mixed model `metric ~ time × group + (1 | animal)`, time × group interaction by likelihood-ratio test (times log-, counts sqrt-transformed; only time points where all groups were measured). Fallback without statsmodels: change of animal means, Kruskal–Wallis / Spearman.
  * Hotpad: the 20 s score is right-censored (cap reached, or video ended before removal), so Kaplan–Meier curves and log-rank tests (trend test for dose) instead of means of capped values. Verified against lifelines.
  * All p values of a round are FDR-corrected together (Benjamini–Hochberg `q`).
  * Raw IDs are cleaned and every decision is listed: retests (`_ujra`, `_megegy`) dropped (first exposure counts), `_elso` preferred, `_folyt` runs merged, `13_1` over `13_2`, `13-as` → `13`, top-view `_felulrol` and free text excluded.
  * Figures: per-animal lines + group medians per time point (dose groups on a sequential scale), Kaplan–Meier per time point, ladder fault heat map by rung, covariate vs. change. Validation: stratified 12 % blinded video sample + scoring sheet; `--validacio` computes ICC(2,1) and Bland–Altman from the filled sheet.
* **✅ Verified:** 8 new unit tests on synthetic data (102 total); log-rank matches the lifelines reference. Experimental data, animal tables and reports stay in the local round folders and are never committed. Method notes: `docs/STATISZTIKA.md`. Change report: `docs/MouseAnalyzer_v1.6.12_valtozasnaplo.pdf`.

### Previous Release (`v1.6.11`)

* **🎬 Several animals in one hotpad recording (`scripts/split_hotpad_multi.py`):** 2nd-round takes such as `1-5Diab.MOV`, `6-10Kontroll.MOV`, `19,20Kontroll.MOV` hold one trial per animal. The splitter reads the animal IDs from the file name (`1-5` → 1…5, `19,20`, the rest of the name is kept as a suffix), finds the trials from a motion signal (plate pixels changing between ~0.2 s samples, held ±3 s — a static background fails because droppings accumulate and the exposure jumps), drops short start/stop bursts of the camera, cuts one clip per trial with stream copy (padded into the empty gaps) and links single-animal files unchanged, so the output folder goes straight into `analyze_hotpad_batch.py --videos`. `_felosztas.csv` lists every clip with its source time range; a trial count that does not match the IDs is cut as `<name>_trial<k>` and flagged.
  ```bash
  python scripts/split_hotpad_multi.py --videos "<recordings>" --out "<clips>"
  python scripts/analyze_hotpad_batch.py --videos "<clips>" --out "<results>"
  ```
* **💡 Room-light changes (`hotpad_engine.py` · `_compensate_illumination`):** a light switched on/off mid-recording made every frame look like a camera move, so t0 was found after the change (2nd round `23Diab`: 39.4 s → 2.5 s; `19Diab`: 67.2 s → 53.6 s). A per-channel gain toward the empty-plate background is measured on the walls in the four image quadrants and applied only when all quadrants agree (a mouse leaping toward the camera or a hand changes only part of them — 1st round `IMG_9253` stays 17.04 s) and the gain differs from 1 by > 8 %.
* **⏹ Removal vs. end of recording (`assess_trial_observation`):** when the trial ends < 2 s before the last frame, the frames after t_end decide: mouse still seen → the removal was not recorded (`Videó vége`, warning); plate empty → removal (`11Diab`: lifted out at the top edge). 1st round `IMG_9245` is now correctly `Videó vége`.
* **✅ Verified:** 1st round (37 hotpad videos) re-run: identical to v1.6.10 except `IMG_9245` (correct) and ≤ 0.06 s on two videos. 2nd round (Teams / OneDrive): 0. nap 27 files → 49 clips, 5th week 6 videos. 94 unit tests pass. Change report: `docs/MouseAnalyzer_v1.6.11_valtozasnaplo.pdf`.

### Previous Release (`v1.6.10`)

* **🪜 Robust ladder registration (`ladder_geometry.py` · `register_ladder_model_to_panorama`):** the 1st-round batch showed that the `ladder_model.json` match failed or landed on a periodic alias on about half of the recordings (ghosted rods, a 20 mm rung grid with only a few 10 mm doublets), so those runs fell back to heuristic timing. Now:
  * the mouse nose trajectory over the detected runs (`estimate_nose_trajectory_extent_u_s`) is an independent prior: the search is confined to gate positions consistent with it and candidates are ranked by pattern score minus a small deviation penalty (`trajectory_dev`, `candidate_margin` logged and saved);
  * fine 2.5 px coarse grid, several basins per start, and the final score keeps the better of the search / re-extracted rod signal (`0. nap/10`: −0.02 → 0.62 confidence);
  * the rig's usual orientation is preferred (`preferred_flipped`, roi_cfg `ladder_flipped`, default unflipped); wide pans (whole room in the panorama) keep the prior (absolute span floor).
  * Result: 58/58 registrations valid, all unflipped; 166/179 runs timed by the nose gates (the rest — the nose never crosses both gates inside the detected run — are flagged `HEURISTIC_*`).
* **🦶 Missed paw slips (`moving_camera_engine.py` · `detect_panorama_bg_dip`):** a leg hanging through the ladder below the pose bounding box was discarded by a "too far below the mouse" guard; the guard is now relative to the fault line as well. A blob far below a confidently tracked nose is labelled as a paw, not a nose poke (`0. nap/10` run 3 @ 103.84 s: missed → `FOREPAW`).
* **🔥 Hotpad scoring cap (`hotpad_engine.py`, `--score-cap`):** the animal may stay on the plate up to the 30 s cutoff, but the reported animal time is capped at **20 s** (`Allat_Ideje_mp` = 20, source e.g. `Max 20 s (Kivétel: 22.41 s)`; raw removal time stays in `Kivetel_Latencia_mp`). A recording that ends after 20 s without the removal is then a valid 20 s.
* **🔥 Stretched wall / tube rearing:** body stays long from above, only a small part reaches over the plate edge, but the mouse is at the wall with an enlarged head silhouette → now detected, including 0.3–0.5 s bouts. Pre-removal reaction also accepts a bout still ongoing when the window opens (up to 2× the window).
* **✅ Verified:** full 1st round on macOS — 37 hotpad videos and 61 ladder recordings (58 moving-camera recordings, 179 runs, 35 time-stamped paw faults reviewed on the fault sheets); 91 unit tests pass. Change report: `docs/MouseAnalyzer_v1.6.10_valtozasnaplo.pdf`.

### Previous Release (`v1.6.9`)

* **🪜 Ladder metrics on the calibrated window (`moving_camera_engine.py` · `_recompute_run_metrics_in_gate_window`):** after the v1.6.8 nose-gate timing, path length, average / max speed, freezes, micro-hesitations, net moving time, velocity CV, jerk, postural sway, the Start/Middle/Goal zone times and the plotted trajectory are now recomputed on exactly the same start→goal window, with distances on the ladder-millimetre axis. Before, they still described the longer heuristic window (e.g. `0. nap/9` run 1: 7.32 s transit but 16 s of zone time and 77 cm path on a 53 cm ladder → now 7.32 s / 7.32 s / 52 cm).
* **🔥 Hotpad: censored trials are flagged (`hotpad_engine.py` · `assess_trial_observation`):** new `Figyelmeztetes` column. If the camera reaches the plate after the mouse is already on it, the placement is not observed (t0 uncertain, latency under-estimated); if the recording stops before the mouse is taken out, the animal time source becomes `Videó vége (≥, nincs kivétel)` instead of `Kivétel`. Frames flagged as "hand" while the camera moves / settles no longer count as a placement.
* **✅ Verified on the 1st-round data:** 37 hotpad videos (0. nap + félidő) and 3 moving-camera recordings (9 runs) on macOS; 87 unit tests pass (3 new). Change report: `docs/MouseAnalyzer_v1.6.9_valtozasnaplo.pdf`.

### Previous Release (`v1.6.8`)

* **🪜 Calibrated, uniform ladder timing (`moving_camera_engine.py` · `compute_ladder_gate_timing`):**
  * When the `ladder_model.json` registration is valid, every run is timed the same way: **start = last nose crossing of the start gate before the goal**, **goal = first nose crossing of the goal gate** (pose nose keypoint, else leading bbox edge; linear interpolation between samples; works for both directions and flipped registrations). Replaces the red-tape / 3 % plateau heuristics (kept as `start_time_heuristic` / `end_time_heuristic`).
  * Example: `0. nap/10` run 1 was 19.84 s (the mouse lingering at the goal was counted) → 7.25 s nose-to-nose.
* **⏱ Every fault time-stamped:** Pass 2 gates faults with the calibrated gate columns and keeps only faults between the start and goal crossings; new `egyed_<ID>_letra_hibak.csv` (START / HIBA / CEL rows with video time, time since start, type, rung id, position mm, distance to rung, depth, timing source and detection gap around each crossing).
* **🖼 Audit frames:** `egyed_<ID>_futas_<n>_start_cel.jpg` shows the exact START and GOAL frames with the calibrated gate line and the nose (frames captured during sequential decoding — `.MTS` seeking is unreliable).
* **✅ Tests:** 5 new tests in `tests/test_moving_camera.py`. Change report: `docs/MouseAnalyzer_v1.6.8_valtozasnaplo.pdf`.

### Previous Release (`v1.6.7`)

* **🔥 Hotpad accuracy fixes validated against hand-timed measurements (`hotpad_engine.py`):**
  * **Plate mask:** `detect_hotpad_plate_roi` now takes the convex hull of the dark plate and carves back only warm cardboard (wall flaps / tube notches), and also accepts cool-tinted (blue white-balance) plates. The central glare that leaked to the plate edge used to be excluded as "wall", halving the mouse silhouette and raising `over_wall_frac` to ~0.6 (false rearing); `27 egér.mov` fell back to a rectangle that included a wall.
  * **Glove vs. glossy fur:** blue-glove thresholds raised (S ≥ 92, B−R ≥ 64). Black fur reflecting the bluish glare (S≈62, B−R≈40) was classified as glove, carving the back out of the mask and ending trials early (`28.mov`: t_end 15.1 s → 23.2 s).
  * **Robust trial segmentation:** hand flags shorter than 0.2 s are debounced; area-only outliers with the mouse visible and no hand no longer split the trial; plausibility uses the tail-stripped torso area; a tail tip touching the frame edge after release no longer delays t0 (`27.mov`: t0 7.87 s → 6.97 s).
  * **YOLO t0 refinement** keeps the full cutoff window when t0 moves later instead of silently shortening it.
  * **Rearing on walls / cardboard tubes** (body stays elongated from above) is now detected via sustained over-wall torso share.
* **⏱ Animal time / latency (`hotpad_engine.py`, `MouseTracker.py`, `scripts/analyze_hotpad_batch.py`):**
  * New summary columns `Allat_Ideje_mp`, `Allat_Ideje_Forras`, `Kivetel_Latencia_mp`, `Kivetel_Elotti_Reakcio_Rel_mp/_Tipus`, `Elso_Nociceptiv_Rel_mp/_Tipus` (appended after the existing columns).
  * Selectable in the GUI (*Hotpad állat ideje*) and via `--latency-mode removal|reaction`: default = time until the assistant removes the animal; alternatively the reaction right before removal (within `--reaction-window`, default 3 s). Cutoff stays 30 s (maximum time on the plate).
  * Validation: `28.mov` 18.54 s vs. hand-timed 18.51 s; `27.mov` 10.07 s vs. 9.92 s.
* **💾 Memory & speed:** analysis-window frames are stored JPEG-compressed (`_JpegFrameList`), YOLO crops are built per batch and optical-flow grays lazily; a 30 s trial dropped from >6 GB (OOM-killed) to ~1.5 GB peak. A huge elliptical dilation in `_extract_mask_geometry` was replaced by a distance transform (seconds → milliseconds on large blobs).
* **✅ Tests:** 6 new regression tests in `tests/test_hotpad.py` (plate hull, glossy fur vs. glove, hand-flicker/area-outlier segmentation, cutoff-window refinement, nociceptive summary, animal-time modes).

### Previous Release (`v1.6.6`)

* **📦 Portable Pure-NumPy ML Classifier & CI/PyInstaller Bundling (`.github/workflows/build.yml`, `hotpad_engine.py`, `scripts/train_hotpad_behavior.py`, `assets/hotpad_behavior_clf.npz`):**
  * Fixed GitHub Actions `build-windows` & `build-macos` CI dependency installation (`scikit-learn joblib`) and extended CI `ruff` coverage to `scripts/hotpad_pose_trainer.py` & `scripts/train_hotpad_behavior.py`.
  * Exported the trained RandomForest behavioral classifier to a compact version-independent pure-NumPy `.npz` (`assets/hotpad_behavior_clf.npz`, `_PortableRandomForest`, `< 1e-16` parity with `sklearn`), updated `_resolve_hotpad_asset` for frozen `sys._MEIPASS/assets`, and bundled `hotpad_pose_ai.pt` + `hotpad_behavior_clf.npz` into both Windows `.exe` and macOS `.dmg` builds.

### Previous Release (`v1.6.5`)

* **🦴 Custom 8-Keypoint Hotpad YOLO-Pose Engine (`hotpad_engine.py`, `assets/hotpad_pose_ai.pt`, `scripts/hotpad_pose_trainer.py`):**
  * Trained and bundled a dedicated 8-keypoint top-view mouse pose model (`yolo11s-pose` at `imgsz=320` on square mouse-centered crops with exact 4×90° discrete rotation expansion; `mAP50 Box = 0.995`, `mAP50 Pose = 0.995`, `mAP50-95 = 0.755`), integrated via `find_hotpad_yolo_model`, `compute_hotpad_pose_crop`, `map_yolo8_to_hotpad_kps`, `run_yolo_hotpad_pose_on_frames`, and `--pose-backend auto` with full-plate recovery fallback.
  * Built `scripts/hotpad_pose_trainer.py` with `extract` (diverse keyframe selection + SAM2.1/DLC pre-labeling), `label` (interactive Tkinter 8-keypoint studio), `mine` (Active Learning hard-frame uncertainty scoring via `score_pose_uncertainty`), and `train`.
* **⚡ >10× Faster Scanning & Hardened `t0 / t_end` (`hotpad_engine.py`):**
  * Added precomputed ~640px downscaled workspace buffers (`bg_small`, `bg_lab_small`, `work_scale`) inside `detect_hotpad_plate_roi` / `_detect_hand_and_mouse`, cutting real 6-video end-to-end runtime (including audit MP4 rendering) to **182.0s (~30s/video)**.
  * Hardened `scan_video_presence` `ref_area` and segment scoring (`seg_med_area >= 0.35 * ref_area`) plus `_refine_t0_tend_with_yolo` so empty-plate bedding specks no longer hijack `t0` (fixing `IMG_9252.MOV` `35.22s → 8.27s`).
* **🤖 ML Behavioral Classifier Fusion (`hotpad_engine.py`, `scripts/train_hotpad_behavior.py`, `assets/hotpad_behavior_clf.joblib`, `tests/test_hotpad.py`):**
  * Added a 24-feature spatiotemporal matrix (`build_behavior_feature_matrix`) and `RandomForestClassifier` bundle fused conservatively with physical posture guards (`detect_hotpad_events`, `--ml-behavior / --no-ml-behavior`), and expanded the automated suite to **77/77 passing tests**.

### Previous Release (`v1.6.4`)

* **🧭 GUI Ladder Model JSON Loader & Profile Persistence (`MouseTracker.py`):**
  * Added **File → Load Ladder Model (JSON)...** (`load_ladder_model_json`) and **Reset Ladder Model (Auto)** (`clear_ladder_model_json`), alongside a live selector row in **Advanced Settings**, so calibrated `ladder_model.json` files can be selected or cleared directly in the GUI with automatic rung-count/length validation.
  * Persisted `ladder_model_path` inside JSON calibration profiles (`_build_profile_dict` / `_apply_profile_dict`), displayed the active model filename in the Moving-Camera KPI card, and forwarded it thread-safely to worker threads via `self._run_flags`.
* **📂 Automatic Video-Folder Discovery & Bundled Default (`ladder_geometry.py`, `moving_camera_engine.py`, `.github/workflows/build.yml`):**
  * Updated `load_ladder_model(path, video_path=...)` to automatically walk up to 3 ancestor directories of each input video looking for `ladder_model.json`, falling back to the bundled calibrated 30-rung (`530.0 mm`) `assets/ladder_model.json` packaged into both Windows `.exe` and macOS `.dmg` builds (`sys._MEIPASS/assets`).
* **✅ Expanded Unit Coverage (`tests/test_ladder_geometry.py`, `tests/test_moving_camera.py`):**
  * Added tests verifying ancestor-folder `ladder_model.json` discovery, invalid-path handling, bundled default `assets/ladder_model.json` loading, and `ladder_model_path` calibration profile round-trip persistence.

### Previous Release (`v1.6.3`)

* **📏 Calibrated `ladder_model.json` Rung Registration (`ladder_geometry.py`, `moving_camera_engine.py`):**
  * Automatically loads calibrated `ladder_model.json` layouts and registers the asymmetric millimeter rung-spacing "barcode" onto panning side-view panoramas (`register_ladder_model_to_panorama`), supporting both standard and flipped ladder orientations (`flipped`), projecting exact `rung_id` / `x_mm` / `gap_from_prev_mm` tags onto every frame and paw-slip event, and suppressing static overhanging metal-rung false positives.
* **📷 Auto Focal-Length Estimation & Ghost-Free Panorama Stitching (`ladder_geometry.py`, `moving_camera_engine.py`):**
  * Added SIFT homography focal-length estimation (`estimate_video_focal_length`) replacing the fixed `1450 px` assumption, upgraded `CylindricalPanoramaBuilder` with ladder-band sub-pixel overlap alignment (`_refine_sample_offset`), center-proximity-weighted median compositing, corridor black-mouse guard, and unmasked FOV fallback to eliminate rung ghosting and mouse remnants.
  * Exported straightened, millimeter-scaled `4.0 px/mm` orthographic ladder panoramas (`egyed_<id>_ladder_ortho.jpg`) and calibration metadata (`egyed_<id>_ladder_registration.json`).
* **✅ Self-Contained Verification (`tests/test_ladder_geometry.py`):**
  * Added automated unit tests for calibrated model loading, normal/flipped cylindrical registration, `x_mm ↔ u_s` round-trip invertibility, and orthographic panorama remap dimensions.

### Previous Release (`v1.6.2`)

* **✂️ Hotpad SAM2.1 Segmentation & Light-Background DLC Input (`hotpad_engine.py`, `scripts/analyze_hotpad_batch.py`):**
  * Replaced single-threshold body masking with strong/weak `lab_l2` hysteresis region-growing (`_extract_mask_geometry`), added Ultralytics `sam2.1_t.pt` mask refinement (`refine_records_with_sam`, `use_sam=True`, plus `--sam` / `--no-sam` CLI flags) to trim shadow halos on black plates without leaking onto cardboard tubes, and composited contours onto a studio light-gray background (`_composite_mouse_on_light_bg`, `bg_val=215`, `gamma=0.80`) before DeepLabCut `SuperAnimal-TopViewMouse` inference.
* **🦴 Anatomical Skeleton Constraints & Bidirectional LK Optical Flow (`hotpad_engine.py`):**
  * Added `_refine_skeleton_anatomical_flow` with body-contour margin filtering, ear-spread outlier rejection, OpenCV `tail_base_ocv -> head_tip_ocv` elongation orientation verification, bidirectional `cv2.calcOpticalFlowPyrLK` gap repair (`< 6.0` px forward-backward error), and confidence-weighted temporal smoothing, alongside refined vertical-rearing & `bright_head_frac` posture calibration.
* **✅ Expanded Verification (`tests/test_hotpad.py` — `69` unit tests):**
  * Added unit tests covering hysteresis anchors & light-background compositing, SAM2.1 fallback/shadow trimming, and anatomical + optical-flow spike/gap repair (`11` Hotpad tests, `69/69` passing tests across the repository).

### Previous Release (`v1.6.1`)

* **🔥 Improved Hotpad Tracking & DLC Top-View Pose Accuracy (`hotpad_engine.py`):**
  * Rejected initial auto-exposure flash frames in `compute_clean_hotpad_bg`, expanded `search_mask` across cardboard walls/tubes so rearing heads are not clipped, fed tail-stripped core bounding boxes (`dlc_bbox`, `0.45 * torso_major` dilation) with gamma `0.65` + CLAHE contrast enhancement into DeepLabCut `SuperAnimal-TopViewMouse` (`hrnet_w32`), and added a posterior-glitched `nose` fallback to `head_midpoint`/`ears`.
* **🧠 Physical Overhead Behavioral Classification:**
  * Quantified **Rearing** via enlarged overhead head scale (`head_scale_ratio`: ear distance, head triangle area, and anterior silhouette growth) and wall/tube extension (`over_wall_frac`), while tightening flat center-walking exclusions.
  * Quantified **Paw Licking** via compacted stationary posture coupled with shrinking or disappearing anterior head silhouette (`head_sil_ratio`, `nose_protrusion_ratio`, corroborated `head_missing_flag`), and excluded final `0.25s` pickup transients from `JUMP_FLINCH`.
* **⏱️ Orientation-Agnostic `t0` / `t_end` & Verification (`65` unit tests):**
  * Handled both standard and `180°`-rotated hotplate videos, filtered out drop-in hand/arm shadows (`area > 1.85 * ref_area` and leading border entries), prevented mid-trial cardboard tube exploration from prematurely ending `t_end`, and expanded `tests/test_hotpad.py` (`65/65` passing tests across the repository).

### Previous Release (`v1.6.0`)

* **Curved Fault Line Everywhere:**
  * Added automatic 3-point quadratic rail/fault curve fitting (`AutoAdaptiveLadderEngine.fit_static_fault_curve_3pt`) plus interactive 3-handle bending in the calibration preview (`[C]` auto-fit, `[0]` flatten) via `build_curved_fault_from_3pt`.
  * Extended `ElasticLadderTracker`, `_create_ladder_mask`, `_compute_spectral_rung_suppression_mask`, and `_detect_mouse_on_crop` for per-column curved 1D fault evaluation, and rendered curved red fault lines across the event review inspector (`open_review_window`), dip snapshot exports (`eval_fault_curve_poly_local`), and stitched panoramas.
* **Light Clinical Instrument UI & Streamlined 3-Mode Selector:**
  * Redesigned the workstation UI with a light clinical instrument theme (`#EEF2F6` / `#FFFFFF` / `#0F4C81`), streamlined main control dock displaying only the 3 paradigm buttons (*Fixed Camera Ladder*, *Moving Camera Ladder + Overhead*, *Hotpad*), and a classic top Menu Bar (`File`, `Settings`, `Tools`, `Language`) for advanced parameters, profiles, URL/Teams, and AI training.
* **Recursive Folder Loading & Stability Fixes:**
  * Added recursive parent-directory video discovery (`discover_videos_in_folder`, `browse_folder`) with automatic subfolder Subject ID disambiguation, automatic `*felulrol*` overhead drift pairing inside the GUI in Moving-Camera mode, Unicode-safe image saving (`save_image_unicode`) across moving-camera and hotpad engines, monotonic queue UIDs (`_next_uid`), and hardened worker/export error handling (`59` automated unit tests).

### Previous Release (`v1.5.0`)

* **🔥 Hotpad (Hotplate) Top-View Behavioral Analysis Engine & Review UI:**
  * Added `hotpad_engine.py`, GUI controls in `MouseTracker.py` (`var_hotpad_mode`, `open_hotpad_review_window`), headless batch runner `scripts/analyze_hotpad_batch.py`, and `tests/test_hotpad.py`.
  * Automatically identifies `t0` (handler hand/tail release with all four paws on the plate) and session end (`min(t0 + cutoff, hand re-entry, EOF)`), while fusing optional DeepLabCut 3.x `SuperAnimal-TopViewMouse` poses with OpenCV motion/posture cues to classify **Rearing**, **Paw Licking**, and **Jump / Flinch** events and export summary/events CSVs plus annotated `.mp4` audit videos.
* **🎥 Moving-Camera Cylindrical Panorama & Panoramic Paw-Slip Detection:**
  * Added `moving_camera_engine.py` and integrated moving-camera mode across `MouseTracker.py`, `scripts/batch_analyze.py`, `scripts/analyze_moving_batch.py`, and `tests/test_moving_camera.py`.
  * Deinterlaces `.MTS`/`.M2TS` panning videos, stitches seamless mouse-free cylindrical background panoramas (`CylindricalPanoramaBuilder` with LK optical flow + SIFT loop closure), fits curved ladder rails (`fit_panorama_rail_curve`), trims runs to red Start/Finish gates, and runs `detect_panorama_bg_dip` for panoramic background-subtraction paw-slip & nose-dip detection.
* **📐 Overhead Lateral-Drift Pairing & CI Packaging Updates:**
  * Added automatic pairing with static top-view corridor videos (`*felulrol*.MOV`) for lateral drift SD/max/bias/straightness quantification and cross-camera speed verification (`parositott_osszesito.csv`).
  * Updated `.github/workflows/build.yml` with explicit PyInstaller `--hidden-import moving_camera_engine` and `--hidden-import hotpad_engine` flags and expanded CI `ruff` checks.

### Previous Release (`v1.4.10`)

* **Automatic Red Gate Marker Detection & Crossing Validation:**
  * Added `AutoAdaptiveLadderEngine.red_gate_column_profile` and `aggregate_red_gate_hits` to automatically detect vertical red gate markers at both ends of the ladder during auto-calibration (falling back to default `10%`/`86%` gates when not found).
  * Added `valid_crossing` span/trajectory validation and a 4-second inactivity reset in `PerVideoIDTrackerApp` to ignore false or aborted gate triggers.
* **Anatomical Classification, Thread Safety & Subject ID Naming:**
  * Refined deep pink hindlimb detection (`is_deep_pink_hindlimb`, `tip_skin_score`) to prevent misclassifying hindlimb slips as tail/shadow events.
  * Switched `_skin_chromaticity_numba_core` from `parallel=True`/`prange` to `nogil=True` for safe multi-threaded batch execution.
  * Improved `_append_video_list` to preserve clean filename stems as Subject IDs (while stripping generic camera prefixes such as `IMG_`, `MOV_`, `VID_`).
* **Headless Batch Automation & Audit Tools:**
  * Added `scripts/batch_analyze.py`, `scripts/detect_red_gates.py`, `scripts/verify_exports.py`, `scripts/make_audit_sheets.py`, and `docs/AUTOMATA_FUTTATAS.md` for reproducible GUI-free batch runs.

### Previous Release (`v1.4.9`)

* **Per-Video Interactive Calibration (`var_per_video_calib`):**
  * Added an optional **"Ask for per-video calibration settings (gates, ROI, thresholds)"** (`chk_per_video_calib`) setting in the main control dock and Advanced Settings dialog (persisted in JSON calibration profiles).
  * When enabled, clicking **Start Calibration & Analysis** opens the interactive visual preview sequentially for each queued video (`1/N`, `2/N`, $\dots$) to configure Start/Goal gate positions (`Left-Click`), custom ladder ROI box (`Shift + Left-Drag`), and brightness/motion/ladder/fault-line thresholds before launching parallel batch analysis.
  * Added the **`[A]` ("Apply to All")** shortcut in the multi-video calibration preview to apply the current video's settings to all remaining videos in the queue, and updated `execute_parallel_processing` so each worker thread applies its video's `custom_calib` geometry and `px_per_cm` scaling.
* **Trained AI Model Loading & Paw-Slip Reinforcement:**
  * Updated `ParallelYoloOpenCVEngine._init_yolo`, `_run_yolo_training_pipeline`, and `_test_current_model` to prioritize user-trained `.pt` weights in `SAFE_BASE_DIR` (or whichever file has the newer modification timestamp) over read-only bundled PyInstaller assets.
  * Reinforced `_extract_rodent_anatomy` (`_blend_paw`) and `_anatomical_dip_mask` so high-confidence AI-predicted `fore_paw_pt` and `hind_paw_pt` keypoints dipping below the fault curve are projected into `paw_zone` even when the raw brightness/motion mask is faint.
  * Expanded automated test coverage to 38 tests (`test_per_video_calibration_workflow_and_custom_calib_application` and `test_trained_ai_weights_priority_and_analysis_usage`).

### Previous Release (`v1.4.8`)

* **Windows `.exe` Compatibility & High-DPI Hardening:**
  * Added native Windows Per-Monitor High-DPI awareness (`shcore.SetProcessDpiAwareness` with `user32.SetProcessDPIAware` fallback) in `configure_native_os_identity`.
  * Added Unicode-safe `PhotoImage` fallback in `apply_window_icon` when `iconbitmap` encounters paths with accented characters, plus automatic `OneDrive/Documents` fallback in `get_safe_base_dir` and writable `APPDATA\Ultralytics` config initialization (`_ensure_writable_yolo_config_dir`).
* **Detection & Kalman Tracking Improvements:**
  * Preserved pink-paw pixels across ladder rungs, supported 1D elastic fault-curve arrays in `_detect_mouse_on_crop` and `_check_real_dip_below_line`, and added frame-age expiration (`max_age`) to prevent stale AI poses from creating ghost detections.
  * Added `dt_frames` velocity extrapolation and single-frame outlier damping to `MouseKalmanTracker.predict_next` and `MouseKalmanTracker.update`.
  * Expanded automated test coverage to 36 unit, security, Windows runtime, and end-to-end `.exe` pipeline simulation tests.

### Previous Release (`v1.4.7`)

* **Responsive UI & Anti-Jitter Architecture:**
  * **Eliminated Section Jumping:** Locked Tkinter geometry propagation (`pack_propagate(False)`) across KPI strip cards, main workspace panels (`list_outer`, `ctrl_outer`), and child inspector panels (`left_outer`, `right_outer`), and isolated dynamic hover hints (`lbl_annot_hint`) onto dedicated status lines so text updates never shift adjacent sections or buttons.
  * **Hysteresis-Guarded Responsive Breakpoints:** Added smooth, flicker-free layout transitions down to `640×520` on the main workstation (`"split"` vs. `"stacked"` workspace, `4col` vs. `2x2` KPI strip, `1row` vs. `2row` toolbars, and `2col` vs. `1col` parameter grids) and `680×520` on the AI Training & Preview Studio and Interactive Dip & Pose Inspector.
  * **Scrollable Control Panel & Proportional Tables:** Added an auto-hiding scrollable settings canvas (`ctrl_canvas`) above the pinned Execution Dock, proportional column scaling with horizontal scrolling and live inline Subject ID entry repositioning on `Treeview` tables, middle-ellipsis path truncation, and `3×2` uniform parameter grids in the Advanced Settings dialog.

### Previous Release (`v1.4.6`)

* **Architecture & Maintainability:**
  * Introduced immutable `ROIConfig` dataclass with full legacy tuple unpacking compatibility.
  * Added language-independent canonical limb subtype resolution (`DLCAddonManager.resolve_limb_subtype` / `dlc_subcode`) for consistent Forepaw/Hindpaw classification across Hungarian and English UI modes.
  * Unified `train_rodent_detector_from_samples` and `train_rodent_pose_from_samples` into a shared, PyInstaller-safe training pipeline (`_run_yolo_training_pipeline`).
* **Security & Reliability:**
  * Added post-connect socket peer IP verification (`CloudVideoResolver._validate_peer_socket`) to prevent DNS rebinding TOCTOU attacks during cloud video downloads.
  * Hardened GUI queue concurrency during active analysis runs and ensured `cv2.setNumThreads` is always restored in a `finally:` block.
  * Added automatic warning logs when a video ends while a protocol run (`RUNNING_*`) is still in progress.
* **Performance:**
  * Eliminated redundant per-frame ROI `.copy()` allocations in `AsyncVideoReader._worker` and reused precomputed grayscale & static background morphology masks in the per-frame detection loop.
