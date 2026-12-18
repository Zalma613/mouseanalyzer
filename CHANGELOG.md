# Changelog

Feature-level summary of each release. Experimental data, recordings and results are never part of this repository.

## v1.6.14
- The analysis engine (`MouseTracker.py`) no longer needs Tkinter: the desktop window code moved to `mouseanalyzer_app.py` (start the app with `python mouseanalyzer_app.py`; `MouseTracker.PerVideoIDTrackerApp` still works and loads the window module on first use)
- The physical (mm) dip depth thresholds and the statistics engine changes used by MouseKinetics Studio are now part of this repository, so the Studio copy is the same code

## v1.6.13
- Ladder faults carry a confidence (`Megbizhatosag`, 0–1) in `egyed_<id>_letra_hibak.csv` (moving-camera and calibrated static ladder): how clearly the fault meets its detection criteria (dip depth, paw-colour score, position along the body). It is a ranking for the review, not a calibrated probability
- The ladder pose model (`assets/mouse_pose_ai.pt`) no longer carries a local folder path in its metadata; weights and predictions are unchanged

## v1.6.12
- Round statistics and report

## v1.6.11
- Several animals in one hotpad recording
- Room-light changes
- Removal vs. end of recording

## v1.6.10
- Robust ladder registration
- Missed paw slips
- Hotpad scoring cap
- Stretched wall / tube rearing

## v1.6.9
- Ladder metrics on the calibrated window
- Hotpad: censored trials are flagged

## v1.6.8
- Calibrated, uniform ladder timing
- Every fault time-stamped
- Audit frames

## v1.6.7
- Hotpad accuracy fixes validated against hand-timed measurements
- Animal time / latency
- Memory & speed

## v1.6.6
- Portable Pure-NumPy ML Classifier & CI/PyInstaller Bundling

## v1.6.5
- Custom 8-Keypoint Hotpad YOLO-Pose Engine
- 10× Faster Scanning & Hardened `t0 / t_end`
- ML Behavioral Classifier Fusion

## v1.6.4
- GUI Ladder Model JSON Loader & Profile Persistence
- Automatic Video-Folder Discovery & Bundled Default
- Expanded Unit Coverage

## v1.6.3
- Calibrated `ladder_model.json` Rung Registration
- Auto Focal-Length Estimation & Ghost-Free Panorama Stitching

## v1.6.2
- Hotpad SAM2.1 Segmentation & Light-Background DLC Input
- Anatomical Skeleton Constraints & Bidirectional LK Optical Flow

## v1.6.1
- Improved Hotpad Tracking & DLC Top-View Pose Accuracy
- Physical Overhead Behavioral Classification

## v1.6.0
- Curved Fault Line Everywhere
- Light Clinical Instrument UI & Streamlined 3-Mode Selector
- Recursive Folder Loading & Stability Fixes

## v1.5.0
- Hotpad (Hotplate) Top-View Behavioral Analysis Engine & Review UI
- Moving-Camera Cylindrical Panorama & Panoramic Paw-Slip Detection
- Overhead Lateral-Drift Pairing & CI Packaging Updates

## v1.4.10
- Automatic Red Gate Marker Detection & Crossing Validation
- Anatomical Classification, Thread Safety & Subject ID Naming
- Headless Batch Automation & Audit Tools

## v1.4.9
- Per-Video Interactive Calibration
- Trained AI Model Loading & Paw-Slip Reinforcement

## v1.4.8
- Windows `.exe` Compatibility & High-DPI Hardening
- Detection & Kalman Tracking Improvements

## v1.4.7
- Responsive UI & Anti-Jitter Architecture

## v1.4.6
- Architecture & Maintainability
- Security & Reliability
- Performance
