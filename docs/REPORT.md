# Technical report — cricket activity tagging

## 1. Problem and approach

The brief asks for (1) delivery-outcome classification (Wide, Leg Bye, Boundary)
from a sequence of frames, (2) detection, tracking and role classification of
everyone on screen, and (3) processed videos with overlays and per-frame
annotations.

**Key modelling decision: read the outcome from the umpire.** No public dataset
labels broadcast *delivery clips* with wide / leg-bye / boundary outcomes and
player roles together (LCric has per-ball runs and wides but needs ~1000 h of
YouTube; CricketEC has fours and sixes but no wides or leg byes). In contrast,
all three outcomes are signalled by the umpire with a distinct, Law-defined
gesture (wide: both arms horizontal; leg bye: raised knee touched by the hand;
four: arm swept across the chest; six: both arms above the head), and ~5k
labelled umpire images exist publicly. The brief itself allows identifying
wides "by the umpire's wide signal". So the activity stage is an umpire-signal
recogniser whose per-frame output is aggregated over time into events and a
clip-level outcome. No Ball and Out are recognised as additional classes.

**Second decision: pose, not pixels.** The signal classifier sees only body
keypoints (§4.3 explains why: the pixel model learnt backgrounds and captions,
not gestures).

## 2. Architecture

```
frame ─► YOLOv8s-pose (COCO person) ─► ByteTrack ─► boxes, IDs, det conf
          │
          ├─► role:   crop ─► YOLOv8n-cls fine-tuned (batter/bowler/umpire/keeper/other)
          │           ─► per-track EMA (α=0.15) ─► greedy assignment under caps
          │              (≤2 batters, ≤1 keeper, ≤2 umpires, ≤1 bowler)
          │           ─► striker = batter nearest the keeper (normalised by height);
          │              no keeper visible → the smaller (farther) batter
          │
          └─► signal: umpire crop ─► YOLOv8n-pose AND YOLOv8m-pose (17 COCO keypoints)
                      ─► 66-d features: shoulder-centred coords scaled by torso
                         (or 1.6× shoulder width when hips are off-screen) + confidences
                         + 15 geometric cues (arm angles, wrist-above-shoulder,
                         wrist spread, knee-height difference, hand–knee distance …)
                         [+ 26 wrist/elbow motion stats over a causal ~0.3 s track window]
                      ─► ensemble of 2 HistGradientBoosting models (n-pose static,
                         m-pose + motion), trained with match-play hard negatives,
                         flip test-time augmentation, per-class log-prob offsets
                         ─► per-frame probabilities
                      ─► per-frame thresholds (0.4; leg bye 0.3), tuned on
                         out-of-fold predictions over 10 train/val videos
                      ─► clip outcome: merge same-label events < 1 s apart, score
                         each label by Σ duration × peak confidence (×1.2 for the
                         brief's primary classes); highest score wins
```

Implementation: `src/pipeline.py` (inference), `src/pose_features.py` (features),
`src/train_umpire_pose.py`, `tools/build_role_crops.py` + Ultralytics classify
training, `src/eval_roles.py`, `src/eval_sequences.py`.

Everything was trained on **CPU** (2 cores), which drove the choice of small
models and of a feature-based signal classifier: feature extraction for 5.2k
crops took ~2 min, and the classifier trains in under a minute.

## 3. Data

See `docs/DATA.md` for sources, licences and the full preparation procedure.
In short: 5,221 umpire crops from 6 public datasets in 7 classes; 6,740 + 396 +
256 player crops from 6 public datasets. Splits are leakage-aware:

* **Umpire signals:** group-aware split where a group is a *source video*
  (derived from file names) or a near-duplicate cluster (pHash, Hamming ≤ 2).
  No group crosses splits; verified by `dataset_audit.py verify`. Leg-bye test
  videos (`imgE`, `umpire7`, the 13 web images of `zgrrr`) are chosen so that
  no leg-bye test footage is seen in training. The test split (832 crops) is
  locked by SHA-256 (`configs/umpire_test_lock.json`).
* **Roles:** split by whole source dataset, so test = two datasets (different
  matches, different annotators) never seen in training.

**What the audit caught** (all fixed before training):
1. Roboflow augmented copies and consecutive video frames straddling the original
   splits: 155 clusters / 3,928 crops leaked across train/val/test as downloaded.
2. Two uploads (Kaggle, `umpire_gestures-6brud`) are re-uploads of SNOW.
3. 14 near-identical pairs with conflicting labels (e.g. a six labelled wide),
   fixed after visual inspection (`configs/umpire_label_corrections.csv`).
4. An instructional video whose frames I first grouped in windows of 25 ids
   spanned train *and* test; regrouped as one video.
5. Burned-in captions ("Leg bye", "Boundary 6") inside crops (see §4.3).

## 4. Results

All test numbers are from a single scoring of locked test data after every model
choice was made on validation. 95% CIs are percentile bootstrap (1,000 resamples).

### 4.1 Umpire-signal classifier (crop level, 832 locked test crops from unseen videos)

**Final model (v6).** Every choice is made by 5-fold *grouped* cross-validation
over train+val (groups = source videos / duplicate clusters), compared on the
uncorrected out-of-fold (OOF) macro-F1; per-class offsets are then tuned on the
same OOF predictions and are not used for choosing.

v6 = v4 + **match-play hard negatives**: 992 + 120 umpire crops from the
player-role *train* / *val* sources (ordinary play: standing, hands clasped,
back to camera) added to the `none` class (`tools/make_hard_negatives.py`).
The locked test split is unchanged.

| member set | n-static | m-static | m-motion | n+m static | **n-static + m-motion** | all three |
|---|---|---|---|---|---|---|
| OOF macro-F1 | 0.749 | 0.739 | 0.737 | 0.783 | **0.793** | 0.785 |

Selected: n-static + m-motion, flip TTA, offsets (out +0.4, wide +0.2), refit
on train+val.

| class | n | precision | recall [95% CI] | F1 |
|---|---|---|---|---|
| wide | 114 | 0.96 | 0.93 [0.89, 0.97] | **0.95** |
| six | 116 | 0.92 | 0.94 [0.90, 0.97] | **0.93** |
| legbye | 63 | **1.00** | 0.63 [0.52, 0.75] | **0.78** |
| none | 117 | 0.67 | 0.90 [0.84, 0.95] | 0.77 |
| out | 157 | 0.61 | 0.94 [0.90, 0.97] | 0.74 |
| four | 201 | 0.91 | 0.43 [0.36, 0.50] | 0.58 |
| noball | 64 | 0.45 | 0.50 [0.38, 0.62] | 0.47 |
| **overall** | 832 | | accuracy **0.75** [0.72, 0.78] | macro-F1 **0.75** [0.72, 0.77] |

**Experiment history.** Test numbers are shown for transparency; the test split
has now been scored after each version, so the final number carries some
selection optimism even though no choice was made on it (except where flagged).

| version | change | how chosen | test acc | macro-F1 | leg-bye R | four R |
|---|---|---|---|---|---|---|
| v1 | n-pose static HGB, refit train+val | single val split | 0.619 | 0.589 | 0.33 | 0.10 |
| v2 | + flip TTA + per-class offsets | single val split (0.61→0.70) | 0.607 | 0.585 | 0.24 | 0.12 |
| v3 | grouped 5-fold CV; n+m-pose ensemble with motion member | OOF | 0.641 | 0.641 | 0.44 | 0.13 |
| v4 | shoulder-anchored normalisation (hips may be hidden) | OOF ⚑ | 0.659 | 0.649 | 0.41 | 0.09 |
| v5 | link multi-person frames for motion windows | OOF: rejected | 0.651 | 0.636 | 0.30 | 0.09 |
| **v6** | **+ 1.1k match-play umpire crops as `none` hard negatives** | OOF ⚑⚑ | **0.752** | **0.746** | **0.63** | **0.43** |

⚑ The v4 bug was found by inspecting test failures. ⚑⚑ The hard-negative idea came
from inspecting false *four* events on the external match clips (§4.5); the data
used is unrelated to those clips and the variant was selected on OOF.

Why v6 helps four and leg bye: the old `none` class came from signalling datasets
and contained few ordinary stances, so a resting umpire with hands clasped in
front (which resembles the start of the four sweep) had nowhere to go. With real
match-play negatives the model can reserve *four* for the sweep itself, and the
offsets no longer need to suppress four (v4 offset −0.8 → v6 0.0).

### 4.2 Player roles (256 crops from 2 unseen source datasets)

| | val (1 unseen source) | test (2 unseen sources) |
|---|---|---|
| accuracy | 0.73 [0.69, 0.77] | 0.60 [0.54, 0.66] |

Test per class: batter F1 0.76, umpire 0.58, wicketkeeper 0.55, bowler 0.39.
**Striker rule:** given correct roles, it picks the striker in **35/35** frames
that label both batters. End to end with per-crop argmax roles: 0.49 [0.31, 0.66];
with the pipeline's frame-level assignment (≤1 bowler, ≤2 batters …):
**0.63** [0.46, 0.77] (0.57 before fixing a normalisation bug: each batter's
distance to the keeper was divided by his own height, favouring the batter nearest
the camera) (`src/eval_roles_frames.py`). The residual error is the
non-striker, who stands at the bowler's end and is often classified as bowler.

**Tried and not adopted:** a 192-px role classifier. Ultralytics' crop-level val
top-1 rose 0.73 → 0.78, but on the pipeline-faithful frame-level validation
(crops cut as the pipeline cuts them) it was 0.706 → 0.711, within noise; test
unchanged (0.61). The gap came from the measurement, not the model, so the
128-px model stays.

### 4.2b Person detection and end-to-end roles (actual detector, full frames)

§4.2 scores roles on hand-drawn boxes. Here the pipeline's real detector runs on
full frames of the two unseen test sources (179 frames, 256 labelled people);
detections are matched to labels at IoU ≥ 0.5 (`src/eval_detection.py`).
Precision is a lower bound: these datasets do not label every person in frame.

Diagnosis on the **validation** source first: recall was 0.53 at IoU 0.5 but 0.80
at IoU 0.3, so most "misses" are box-convention mismatches (bats, crouched
keepers, images stretched to 640×640), not missed people. Lower confidence or
looser NMS bought ≤ 3 points of recall for a large precision loss (not adopted).

**Fine-tuned detector (tried).** YOLOv8n fine-tuned with the 5 role classes on
the role-train sources (5 epochs, 448 px, CPU; `tools/build_role_det.py`).
Validation (unseen match): recall 0.525 → 0.535, precision (lb) 0.30 → 0.38,
end-to-end role accuracy 0.73 → **0.80** (roles from the existing classifier on
its boxes; its own class labels gave 0.70). But umpire recall fell 0.98 → 0.92
(IoU 0.3) and it found a person in 65/70 vs 70/70 frames of the validation
umpire video. Because the primary task (delivery outcome) depends entirely on
finding the umpire, **the default stays YOLOv8s-pose**; the fine-tuned detector
is available as `--det weights/role_det.pt` for role-focused use.

| test sources (scored once) | YOLOv8s-pose (default) | fine-tuned YOLOv8n (option) |
|---|---|---|
| person recall @ IoU 0.5 | 0.67 [0.62, 0.73] | **0.73** [0.68, 0.79] |
| — umpire | **0.92** | 0.71 |
| — batter | 0.62 | **0.76** |
| — wicketkeeper | 0.34 | **0.59** |
| — bowler | **0.87** | 0.84 |
| precision (lower bound) | **0.68** | 0.59 |
| end-to-end role accuracy (matched) | 0.59 [0.51, 0.66] | **0.67** [0.61, 0.73] |

Tracking (ByteTrack IDs) is not scored quantitatively: none of the public
datasets has identity-annotated sequences.

### 4.3 Why pose and not pixels (validation-selected, test-reported)

| model | val macro-F1 | test acc | test macro-F1 | test leg-bye recall |
|---|---|---|---|---|
| pose (selected) | 0.613 | 0.60 | 0.58 | 0.32 |
| appearance, YOLOv8n-cls fine-tuned | — | 0.52 | 0.46 | 0.06 |
| appearance, bottom 30% masked (caption probe) | — | 0.51 | 0.45 | 0.06 |
| late fusion (best weight on val = pose only) | 0.613 | — | — | — |

(Numbers before the train+val refit.) The appearance model reached training loss
0.18 but only 0.35 validation accuracy: it memorised each video's background,
kit and captions. Validation picks pose-only at every fusion weight tried.

### 4.4 Detector choice

On held-out frames, the plain COCO YOLOv8s detector found the umpire in only
4/10 sampled frames of the instructional video; YOLOv8s-pose found a person in
33/33 sampled frames from both held-out sequences, at the same speed on the
match clip (0.35 s/frame on CPU at 960 px). The pipeline therefore uses the pose
model as its person detector.

### 4.5 External test: 6 never-seen club-match clips

Protocol (`configs/external_test.json`): six CC BY-SA club-match clips from
Wikimedia Commons, labelled from their titles/descriptions *before* any output
was inspected, code frozen by checksum (`configs/external_test_frozen_md5.txt`),
scored once with v4. The development match clip (Pimlico) is excluded.

| clip | expected | umpire signal visible? | v4 (clean, first scoring) | v6 + one-video smoothing | **final** (v6 + OOF smoothing) |
|---|---|---|---|---|---|
| `wide_northmiddx_106` | WIDE | yes (clearly) | BOUNDARY - FOUR | WIDE | WIDE (1.00) |
| `wide_bohemians_153` | WIDE | unverified | BOUNDARY - FOUR | OUT | LEG BYE (0.55) |
| `four_hatfield_v2_pull` | BOUNDARY | unverified | BOUNDARY - FOUR | LEG BYE | BOUNDARY - FOUR (0.72) |
| `four_bohemians_65_hook` | BOUNDARY | unverified | BOUNDARY - FOUR | BOUNDARY - FOUR | BOUNDARY - FOUR (0.96) |
| `four_hatfield_v6_drive` | BOUNDARY | **no** | NO SIGNAL DETECTED | NO SIGNAL DETECTED | BOUNDARY - FOUR (0.44) |
| `six_aythorpe_v4` | BOUNDARY | **no** | NO BALL | NO SIGNAL DETECTED | BOUNDARY - SIX (0.99) |

* **Clean, untouched result: 2/6 (v4).** This is the only fully out-of-sample
  clip-level number.
* **Final settings: 5/6, expected scenario fired in 6/6, but read this with care.**
  (1) The clips were reused after analysing v4's failures (the hard-negative idea
  came from them), although every later choice was made on OOF/validation data.
  (2) Two of the five hits are on clips where **no umpire signal is on camera**
  (checked by sampling frames); with the lower final thresholds several signal
  types fire in every clip, so those two are probably right for the wrong reason
  (e.g. a bowler's raised arm read as *six*). (3) On the one clip with a clearly
  visible, verified signal, the final model is correct (WIDE, 0.999).
* A credible summary: the clip with a verified signal is right; both four clips
  with possibly visible signals are now right; the other wide clip is wrong
  (LEG BYE, 0.55); the two signal-less clips are not meaningful tests of this
  design.
* **Takeaway:** lower thresholds trade precision for recall; more short false
  events now fire per clip. Crop-level accuracy (0.75) still overstates
  reliability on amateur footage with distant, often back-turned umpires.

## 5. Video-level results

Demo inputs processed end to end (`outputs/`); each folder holds the annotated
MP4, `detections.csv`, `annotations.json` (per frame) and `summary.json`.

| clip | content | ground truth | final pipeline (v6) |
|---|---|---|---|
| `wide_pimlico_78b` | club match, 13.4 s, full field (dev clip) | wide | **WIDE**, conf 1.00, 100.0% of evidence |
| `match_*` (6 clips) | external test, §4.5 | from Commons titles | see §4.5 |
| `heldout_signals_imgE` | instructional video, every signal in turn, **test split** | per-frame labels | below |
| `heldout_legbye_umpire7` | umpire video with leg byes, **test split** | per-frame labels | below |

**Smoothing, final: tuned on many videos with out-of-fold predictions.**
The single-video tuning above did not transfer. `src/oof_smoothing.py` regenerates
the v6 ensemble's out-of-fold predictions (same folds and offsets) and orders them
by frame inside every train/val video with frame numbers: 10 videos, 771 frames,
each frame predicted by a model that never saw its video. Replaying the smoothing
over all of them (`docs/metrics/oof_smoothing.json`):

| setting | OOF frame macro-F1 | OOF leg-bye frame recall |
|---|---|---|
| raw per-frame argmax (no thresholds) | 0.795 | — |
| previous: 0.75 s window, threshold 0.5 | 0.654 | — |
| **selected: no window, threshold 0.4, leg bye 0.3** | **0.776** | **0.96** |

So averaging over a window was hurting; the selected setting keeps per-frame
decisions and only thresholds them, with a lower threshold for leg bye (which is
never predicted wrongly at crop level). Clip-level aggregation (duration ×
confidence) still handles flicker. Held-out sequences, scored after the choice:

| sequence | annotated frames | frame acc raw / smoothed | segments detected | false events |
|---|---|---|---|---|
| imgE | 136 | 0.80 / **0.79** | noball 2/2, legbye 1/2, out 1/1, wide 1/1, four 1/1, six 1/1 | 8 |
| umpire7 | 32 | 0.47 / 0.47 | out 1/1, wide 1/1, noball 0/1, legbye 0/1, six 1/1 | 4 |

imgE per-class frame recall after smoothing: four 0.69, legbye 0.35, noball 0.92, none 0.98, out 0.59, six 0.73, wide 1.00.

* Smoothed frame accuracy on imgE 0.54 → **0.79** (raw 0.80), and the leg-bye and
  four segments are found again (7/8 segments).
* Cost: more short false events (8 and 4), which the clip-level vote absorbs.
* umpire7's leg byes remain missed: the umpire is not found or reads as *none*
  in those frames, which no smoothing can fix.

## 6. Assumptions

* The camera shows the umpire making the signal at some point in the clip;
  outcomes are inferred from the signal, not from ball trajectory.
* One delivery per clip for the "delivery outcome"; all events are still
  logged with timestamps for longer clips.
* Striker/non-striker rely on the wicketkeeper being visible, else on apparent
  size (the farther batter is assumed to be the striker, which holds for the
  standard behind-the-bowler broadcast view).

## 7. Limitations

* **Four** recall is 0.43 at crop level: it is a motion, and a mostly per-frame
  pose model cannot always separate a mid-sweep frame from a held arm. A short temporal model over keypoint sequences (e.g. a 1-D
  conv or GRU over 1 s of poses) is the obvious next step; the sequence
  evaluation data needed for it is already set up (`src/eval_sequences.py`).
* **Leg bye** recall is 0.63 at crop level (precision 1.00) but 0/3 segments on held-out video after smoothing:
  few independent training videos (~5), confusion with no ball, and the largest
  leg-bye source (`umpire-me-1`) is a back-lit silhouette on which keypoints are
  unreliable, so a geometric knee-lift rule fitted on validation gained nothing
  (val recall 0.03 at precision ≥ 0.9). More leg-bye footage, or a pose model
  fine-tuned on umpire keypoints (Project3020 ships 15-point umpire keypoints),
  is the main need.
* **Roles** generalise moderately to new matches (0.60 on given boxes, 0.59 end
  to end); keepers and batters are the hardest to detect with box conventions
  that match the annotations. A fine-tuned detector fixes much of that (§4.2b)
  but loses umpires; a two-detector union or longer GPU training would remove
  the trade-off. Small far-away players (< 80 px tall) are the main failure.
  Tracking quality is not measured (no identity-labelled data).
* Striker/non-striker is re-decided every frame; on side-on club cameras, where
  batters and keepers look alike (pads, helmets, gloves), labels can flip within a
  clip. Locking the decision per track for the duration of a delivery is the next fix. Fine-tuning a detector with role classes
  at higher resolution on GPU would help.
* **No signal → no outcome.** Broadcasts often cut away before the umpire signals;
  a ball-trajectory or scoreboard-OCR branch would cover those.
* Test sets are modest (63 leg-bye crops from 3 sources), so CIs are wide.

## 8. Improvements made during development

1. Tightened duplicate clustering (Hamming 6 → 2) after finding it chained all
   white-coated umpires into one cluster.
2. Regrouped instructional frames by whole video after spotting cross-split leakage.
3. Visual label cleaning of 14 conflicting pairs.
4. Switched the signal model from pixels to pose after measuring the gap
   (and the caption risk).
5. Refit the validation-selected model on train+val (test acc 0.60 → 0.62).
6. Swapped YOLOv8s for YOLOv8s-pose as the detector after it missed umpires.
7. Outcome by duration × confidence instead of single peak confidence, after a
   0.5 s false "four" blip in the wide clip.
8. Stronger per-track role smoothing after seeing role flicker on small players.
9. Replaced single-split model selection with grouped 5-fold CV after a
   val-tuned model failed to transfer (v2); added YOLOv8m-pose keypoints and a
   3-model ensemble with a motion member (v3).
10. Shoulder-anchored pose normalisation so waist-up broadcast close-ups are
    usable; the pipeline now needs only shoulders, not hips (v4).
11. Time-based smoothing tuned on a validation video (val frame macro-F1
    0.43 → 0.51); on held-out imgE, signal segments found went from 4/8 to 7/8
    (leg bye 0/2 → 1/2, four 0/1 → 1/1).
12. Match-play hard negatives (v6): test acc 0.66 → 0.75, leg-bye recall
    0.41 → 0.63, four 0.09 → 0.43 (crop level). With v6 the re-tuned smoothing
    loses the imgE leg-bye segment again (§5); frame-level accuracy there rose
    0.73 → 0.80.
13. Smoothing tuned on 10 videos of out-of-fold predictions instead of one
    validation video: averaging was removed and leg bye got its own threshold;
    held-out imgE smoothed frame accuracy 0.54 → 0.79, segments 6/8 → 7/8.
14. Measured the real detector end to end on unseen matches (§4.2b); trained a
    role-aware detector (better roles, worse umpire recall; kept as an option).
15. Fixed the striker rule's distance normalisation (end-to-end striker accuracy
    0.57 → 0.63 on labelled test frames; 35/35 unchanged given correct roles).
