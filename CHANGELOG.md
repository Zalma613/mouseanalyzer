# Changelog

Feature-level summary of each release. Experimental data, recordings and results are never part of this repository.

## v1.6.33
- **The time x group test of the count models is checked against glmmTMB.** `tests/glmm_interaction_reference.json` holds four animal x time data sets with glmmTMB 1.1.14's likelihood-ratio test and a 300-replicate parametric bootstrap (`glmm_interaction_reference.R` regenerates it): the LR statistic and the chi-square p agree, the small-sample F-corrected p is never below the chi-square p, reaches the same significant / not significant decision as glmmTMB's bootstrap, and the own bootstrap agrees with it within Monte-Carlo error. The primary measure now gets the parametric bootstrap p by default below 60 animals (it was 30), and the method text states which p is reported (bootstrap or F-corrected LRT)

## v1.6.32
- **The quality filter leaves a trace.** Every candidate it excludes (blurred, bright background, static rung tip, hand in the top strip, empty image) and every re-classification (HIND_TAIL to HINDPAW) gets `filter_action` (`kizarva` / `atsorolva`) and `filter_reason` on the event, and `scripts/batch_analyze.py` writes them to `_minosegszures.csv` in the output folder (video, run, dip, time, action, reason, type, depth, position). The event file `*_letra_hibak.csv` has the new columns `Szures_Muvelet` / `Szures_Ok`, and an excluded candidate stays in it as an `Esemeny = KIZART` row (never counted as a fault, so the review can show it greyed and restore it)

## v1.6.31
- **Dip events of one limb (ladder faults)**: (1) a later dip of the same limb continues the previous event only when the paw was away for less than 0.3 s (never longer than the cooldown setting). The old rule also merged any dip within 2.5 s and about 2.5 cm of the previous one, so a paw that slipped, was put back and slipped again at the same rung counted once; now the second slip is its own fault. (2) One continuous lowering is one event whatever label each frame got: the fore/hind label is an anatomical heuristic and could flip within one lowering (two events, an over-count). Frame after frame dip detections within about 1.5 cm are one event and its limb is the majority of the frames (a tie keeps the first label). Two paws that dip at the same time are further apart and stay two events. Applies to the static and the moving-camera engine; results of earlier versions are not directly comparable in the fault count

## v1.6.30
- **Count mixed models (statistics)**: (1) the ladder fault/count model works on one row per animal x time point (counts and steps/trials summed over the runs), not on single runs. Runs of the same animal at the same time point are not independent, and with animals that change differently from time point to time point the old time x group p value was far too liberal (about 47% false positives in the simulation of the tests, now about 7%). The p value uses the small-sample F form of the likelihood-ratio test (it equals the chi-square test for many rows); the method text names the aggregation. (2) The quadrature is now adaptive Gauss-Hermite (nodes centred on each animal's mode): with a large animal SD and many runs per animal the fixed nodes gave standard errors of group effects that were far too small (0.15 instead of 0.37 / 0.51). The results are checked against glmmTMB on four fixed data sets (`tests/glmm_reference.json`: beta within 2%, SE within 5%). (3) A count model that did not converge is shown as a fallback (VISSZAESÉS, in the method text) and not listed among the significant findings

## v1.6.29
- Hot plate statistics: one censoring rule (`hotpad_censored`, with `hotpad_cap`) that every analysis can call: a latency is censored when its source is a maximum or "video ended", or when it reaches the row's own score cap. A trial where no reaction was detected and nobody chose an endpoint ("reakció nem detektálva") is now left out of the statistics by default, counted in the report and listed in the decisions file; `RoundConfig.include_undecided_hotpad` keeps such trials as events (explicit setting). A manual endpoint brings the trial back as usual

## v1.6.28
- Thresholds that follow the recording: the moving-camera dip merge distances are physical sizes (given for 20 px/cm, following the video's px/cm), and the quality filter's grey-level limits (blur, bright background, static rung tip, hand in the top strip) are brought to a reference exposure first, so a darker or brighter video is not judged by another standard (unchanged within +-15 % of the reference brightness; the reference value is provisional until it is checked on real recordings). A test shows the same number of merged dips at half and double scale

## v1.6.27
- Ladder mean speed (`Atlagsebesseg_cm_mp`, `Atlagsebesseg_px_mp`) is now the gate distance divided by the transit time. Before, it was the length of the smoothed trajectory divided by the time, which also counted the detector's jitter and so rose with the frame rate and resolution; the path length stays in `Megtett_Ut_*`. Results from earlier versions are therefore not directly comparable in speed. Per run the engine also holds the net (start to end) and the path-based speed. The pixel-based sway term of the movement-irregularity index follows the video's scale. The jerk score was never part of the statistics and stays a descriptive value only

## v1.6.26
- Frame step from the frame rate: the new default step (`--stride 0`, also in the settings) analyses about 60 frames per second whatever the camera recorded: 30 and 60 fps are read frame by frame (before: every second frame), 120 fps every second, 240 fps every fourth. A fixed step above 1 on a recording below 60 fps now logs a warning with the resulting time resolution. Ladder, moving-camera and hot plate analyses all use it

## v1.6.25
- Statistics: effect-size texts name the comparison ("Kezelt vs Kontroll") instead of an internal column name, and an ANCOVA row is no longer written for a measure with no spread at all (for example a count that is always 0)

## v1.6.24
- Statistics: a pre-chosen primary endpoint (`primary` in the round config: a ladder measure column or `hotpad`). Its time x group test is marked `elsodleges` in `statisztika.csv`, forms its own FDR family (`q_csalad = elsődleges`; the other measures are corrected among themselves and are exploratory) and opens the report in a section of its own. Without a choice the report says that nothing is confirmatory. The small-sample bootstrap p applies to the chosen primary measure

## v1.6.23
- Statistics, hot plate: every per-time group comparison now also reports the hazard ratio with a 95% CI (Cox model; above 1 = the reaction comes sooner) next to the log-rank p
- With two or more exposure times a stratified Cox model tests the time x group interaction: each exposure time has its own baseline hazard (so learning or tolerance shared by all groups is not read as a treatment effect) and the standard errors are cluster-robust per animal, which takes the place of a frailty term. The group effect at the last exposure is reported as a hazard ratio. A comparison that mixes score caps is still refused

## v1.6.22
- Statistics: besides the time x group interaction every ladder measure gets an ANCOVA (post-measurement ~ baseline + group, on animal means) for each time point after the baseline, usually the stronger test when a baseline exists. Rows are marked `ANCOVA` in the measure and in `q_csalad` and form their own FDR family; the effect is the adjusted difference (ratio for log-scale and count measures) with a 95% CI. `"ancova": false` in a comparison switches it off, `baseline` names another baseline time

## v1.6.21
- Statistics, continuous measures (times, speed): the mixed model gets a random time slope per animal when there are at least three time points and the data bear it; otherwise the slope is left out and the method text says why. The effect (last vs first time point) comes from the REML fit with a Wald 95% CI (ratio for log-transformed measures, difference otherwise)
- Small experiments (fewer than 30 animals): the primary measure's p value comes from a parametric-bootstrap likelihood-ratio test (199 replicates) instead of the chi-square approximation; `bootstrap` in a comparison sets the number for every measure (0 = off). The asymptotic p stays in `p_lrt_chi2`

## v1.6.20
- Statistics: the primary ladder measure is now the fault rate: faulty steps per step (`Hibas_Lepes_Db` with the step count `Lepesek_Db` as exposure, negative-binomial mixed model), listed first and marked `primary`. Runs without a step count are left out of that rate model and the method text counts them. It is used when the results carry the step columns written by the pose-track analysis; otherwise the earlier foot-fault count is the only fault measure

## v1.6.19
- Statistics: ladder counts (foot faults, nose dips) are modelled with a negative-binomial mixed model (random animal intercept, log link) instead of a square-root-transformed linear model. When the step count is available it is the exposure (`offset = log(steps)`), so the result is about the fault rate per step, not the count per run; without it the count per run is modelled and the method text says so. Poisson and logit-binomial families are available for other count metrics
- Every count comparison reports an effect size with a 95% confidence interval (ratio of the rate ratios, last vs first time point) next to p and q; an optional `bootstrap` setting in a comparison replaces the asymptotic p by a parametric-bootstrap p for small groups
- If the count model cannot be fitted the comparison falls back to the earlier linear model and says so in `modell_megjegyzes`

## v1.6.19
- Ladder detection thresholds are physical sizes: the mouse-size limits (mask area, maximum width), the standstill speed, the minimum distance between two dips and the quality filter's search windows are converted with each video's own px/cm (`px_scale`, reference 20 px/cm, limited to 0.25 ... 4). At the usual set-up (about 20 px/cm) nothing changes; a video filmed closer, farther or at another resolution no longer detects differently because of that. The grey-level thresholds and the moving-camera detection still use pixels

## v1.6.18
- Ladder: a fore paw and a hind paw that slip at the same rung are two faults. Dip detections are merged into one event only when they belong to the same limb (static and moving camera); before, the hind paw stepping where the fore paw had been was counted as the same event and the higher-scoring one was kept. The time and distance windows of the merge are unchanged (they move to millimetres with the other thresholds)

## v1.6.17
- Silent fall-backs now leave a trace: `_kalibracio/kalibracio.csv` gets `Kalibracio_forras` (`auto`, `egyedi`, `elso_video`, `elso_video_fallback` when the automatic calibration failed and the first video's was used, `mozgo_kamera`), `Skala_forras` (`kapu`, or `tartalek_40` for the fixed 40 px/cm of a moving-camera video with nothing to measure from), `FPS_forras` (`container` or `default_30` / `default_25` when the file gave no frame rate) and `Visszaeses` (`igen`/`nem`). The batch script prints a warning line for each
- A calibration failure is logged as a warning (it was debug level), and a hot-plate video with an unreadable frame rate gets a warning in its result
- Statistics: when the mixed model cannot be fitted the method text starts with `VISSZAESÉS` and names the reason, the result carries `visszaeses`, the fallback tests form their own FDR family (`q_csalad`) and are never listed as significant results

## v1.6.16
- Hot plate: the reported latency is now the animal's first nociceptive reaction (paw licking or jump/flinch), not the time the experimenter takes it off the plate. New default mode "Első nociceptív reakció"; the removal time stays in `Kivetel_Latencia_mp` and the mode used is exported as `Latencia_Mod`
- If the first reaction is more than 3 s before the removal, the trial gets a warning; if no nociceptive reaction was detected before the removal the source reads "Kivétel (reakció nem detektálva)" and a manual decision is flagged instead of silently using the removal time
- The "reaction before removal" mode no longer accepts rearing as the reaction
- Cutoff and end-of-recording handling are unchanged

## v1.6.15
- Ladder dip depth is judged in millimetres (converted with the video's own px/cm) instead of raw pixels; minor slip / deep fall use the mm value
- The movement-irregularity heuristic is exported as `Mozgasi_Rendezetlenseg_Index` (was `Bizonytalansagi_Index_Pct`); it is a heuristic, not a statistical uncertainty. Older result files with the old header are still recognised
- Estimated knee/elbow joints are drawn thin and hollow in the skeleton so they are not mistaken for detected points
- Hot plate statistics read the score cap per animal and refuse a comparison that mixes caps; the round report notes how the settings relate to a locked analysis plan

## v1.6.14
- The analysis engine no longer needs Tk: `MouseTracker.py` is the headless engine and `MouseTrackerGUI.py` holds the desktop window (`python MouseTracker.py` still opens it). The batch scripts and embedding applications create the session without a window
- The analysis results are unchanged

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
