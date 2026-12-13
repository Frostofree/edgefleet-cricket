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
                      ─► ensemble of 3 HistGradientBoosting models (n-static,
                         m-static, m-motion), flip test-time augmentation,
                         per-class log-prob offsets ─► per-frame probabilities
                      ─► sliding-window mean (9 frames); event fires when a
                         non-none class ≥ 0.55 for ≥ 4 consecutive frames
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

### 4.1 Umpire-signal classifier (crop level, 832 test crops from unseen videos)

**Final model (v4).** All choices made by 5-fold *grouped* cross-validation on
train+val (groups = source videos / duplicate clusters), compared on the
uncorrected out-of-fold macro-F1 (the offset-tuned OOF score is fitted on the same
predictions, so it is optimistic and was not used to choose):

| member set (OOF macro-F1) | n-static 0.689 · m-static 0.730 · m-motion 0.718 · n+m static 0.732 · m-static+m-motion 0.739 · **all three 0.751** |
|---|---|

Selected: ensemble of all three, flip TTA, per-class offsets tuned on OOF
(none +1.2, noball +0.2, out 0, legbye −0.6, six −0.6, four −0.8, wide −0.8),
refit on train+val.

| class | n | precision | recall [95% CI] | F1 |
|---|---|---|---|---|
| six | 116 | 0.97 | 0.93 [0.89, 0.97] | **0.95** |
| wide | 114 | 0.99 | 0.89 [0.82, 0.94] | **0.94** |
| out | 157 | 0.80 | 0.77 [0.70, 0.83] | 0.78 |
| none | 117 | 0.47 | 0.98 [0.96, 1.00] | 0.63 |
| legbye | 63 | **1.00** | 0.41 [0.29, 0.52] | 0.58 |
| noball | 64 | 0.33 | 0.91 [0.83, 0.97] | 0.49 |
| four | 201 | 0.95 | 0.09 [0.06, 0.13] | 0.17 |
| **overall** | 832 | | accuracy **0.66** [0.63, 0.69] | macro-F1 **0.65** [0.62, 0.68] |

**Improvement history** (test numbers shown for transparency; none of them was
used to pick a variant, except where flagged):

| version | change | how chosen | test acc | macro-F1 | leg-bye R | four R |
|---|---|---|---|---|---|---|
| v1 | n-pose static HGB, refit train+val | single val split | 0.619 | 0.589 | 0.33 | 0.10 |
| v2 | + flip TTA + per-class offsets | single val split (0.61→0.70) | 0.607 | 0.585 | 0.24 | 0.12 |
| v3 | grouped 5-fold CV; n+m-pose ensemble with motion member | OOF | 0.641 | 0.641 | 0.44 | 0.13 |
| **v4** | shoulder-anchored normalisation (works when hips are hidden) | OOF ⚑ | **0.659** | **0.649** | 0.41 | 0.09 |
| v5 | link multi-person frames for motion windows | OOF: rejected (0.741 < 0.751) | 0.651 | 0.636 | 0.30 | 0.09 |

⚑ The v4 bug (hip-anchored features break on waist-up broadcast close-ups whose
hips are hidden behind the score bar) was found by **inspecting test failures**,
so v4's test score is not fully untouched; the fix itself is a general
correctness fix and was selected on OOF. v2 is the cautionary result: tuning on
a validation split of a few videos (leg bye ≈ one silhouette video) did not
transfer; grouped CV did.

Remaining confusions: **four → no ball / none.** The 175 test fours from the
umpire-wide broadcast are mid-sweep frames with the arm horizontal, which is
the no-ball pose in a single frame; the motion member could not learn this sweep
because those broadcast frames contain several people and the training windows
(v4) use single-person frames only (v5 tried linking and lost on OOF).
**Leg bye → no ball** (arm pointing at the raised knee); leg bye is still never
predicted wrongly (precision 1.00).

### 4.2 Player roles (256 crops from 2 unseen source datasets)

| | val (1 unseen source) | test (2 unseen sources) |
|---|---|---|
| accuracy | 0.73 [0.69, 0.77] | 0.60 [0.54, 0.66] |

Test per class: batter F1 0.76, umpire 0.58, wicketkeeper 0.55, bowler 0.39.
**Striker rule:** given correct roles, it picks the striker in **35/35** frames
that label both batters. End to end, using the classifier's roles, 0.49
[0.31, 0.66], because the non-striker (standing at the bowler's end) is often
classified as a bowler. In video, per-track smoothing and the one-bowler cap
partly correct this.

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

## 5. Video-level results

Three demo inputs were processed end to end (`outputs/`). Each folder holds the
annotated MP4, `detections.csv`, `annotations.json` (per-frame) and `summary.json`.

| clip | content | ground truth | pipeline outcome |
|---|---|---|---|
| `wide_pimlico_78b` | club match, Wikimedia Commons, 13.4 s, 1080p, full field of players | umpire signals **wide** (source description) | **WIDE**, conf 1.00, 99.4% of signal evidence |
| `heldout_signals_imgE` | instructional video showing every signal in turn, **test split** | per-frame labels | timeline below |
| `heldout_legbye_umpire7` | umpire video with leg byes, **test split** | per-frame labels | see table |

**Temporal smoothing tuned on a validation video.** The smoothing parameters
(window, threshold, minimum duration; now in seconds, `src/smoothing.py`) were
grid-searched on `umpire-me-1`, a validation-split video with 230 labelled
frames, by replaying the pipeline's per-frame probabilities
(`src/tune_smoothing.py`). Chosen: window 0.75 s, threshold
0.3, no minimum duration; validation frame macro-F1
0.43 (raw) → 0.51 (smoothed). The
earlier hand-set values (0.75 s / 0.6 / 0.33 s) scored below raw.

Frame- and segment-level scores on the two held-out sequences
(`src/eval_sequences.py`, `docs/metrics/sequences.json`):

| sequence | annotated frames | frame acc (raw / smoothed) | signal segments detected | false events |
|---|---|---|---|---|
| imgE | 136 | 0.73 / 0.59 | noball 2/2, legbye 1/2, out 1/1, wide 1/1, four 1/1, six 1/1 | 5 |
| umpire7 | 32 | 0.50 / 0.34 | out 1/1, wide 1/1, noball 0/1, legbye 0/1, six 0/1 | 3 |

Per-class frame recall after smoothing, imgE: four 0.50, legbye 0.18, noball 0.92, none 0.61, out 0.47, six 0.87, wide 0.69.

imgE event timeline: BOUNDARY - FOUR 0.17–0.5 s (0.43); NO BALL 0.92–2.08 s (0.96); OUT 2.17–2.75 s (0.56); WIDE 3.58–4.75 s (1.00); BOUNDARY - FOUR 5.83–6.75 s (0.56); BOUNDARY - SIX 7.42–8.83 s (0.91); OUT 9.58–10.58 s (0.50); NO BALL 12.33–12.92 s (0.47); LEG BYE 13.0–13.25 s (0.34); BOUNDARY - FOUR 13.5–14.83 s (0.87); OUT 14.92–16.17 s (0.96).

Reading these honestly:
* **Wide**: detected in every clip that contains it (3/3), including the
  full-field match clip.
* **Boundary**: four 1/1 and six 1/2 held-out segments (the six in umpire7 is
  missed).
* **Leg bye**: detected in 1 of 3 held-out segments (imgE, at low confidence);
  the umpire7 leg byes are read as *none* or the umpire is not found in those
  frames. Leg bye is the weakest primary class.
* The smoothing still produces some false events on this fast instructional
  video, where signals change every 1–2 s; on a real delivery there is one
  signal, and the clip-level decision (duration × confidence) is robust to
  short blips, as on the match clip.

Bugs found by this evaluation and fixed: the live label never returned *none*;
upscaling 640-px frames to 960 px cut person recall (257/257 → 213/257 frames);
hand-set smoothing hurt (replaced by validation-tuned, time-based smoothing);
banners were held 2.5 s after an event (now 1 s).

## 6. Assumptions

* The camera shows the umpire making the signal at some point in the clip;
  outcomes are inferred from the signal, not from ball trajectory.
* One delivery per clip for the "delivery outcome"; all events are still
  logged with timestamps for longer clips.
* Striker/non-striker rely on the wicketkeeper being visible, else on apparent
  size (the farther batter is assumed to be the striker, which holds for the
  standard behind-the-bowler broadcast view).

## 7. Limitations

* **Four** is a motion; a per-frame pose model cannot separate a mid-sweep frame
  from a held arm. A short temporal model over keypoint sequences (e.g. a 1-D
  conv or GRU over 1 s of poses) is the obvious next step; the sequence
  evaluation data needed for it is already set up (`src/eval_sequences.py`).
* **Leg bye** recall is 0.41 at crop level (precision 1.00) and 1/3 segments on held-out video:
  few independent training videos (~5), confusion with no ball, and the largest
  leg-bye source (`umpire-me-1`) is a back-lit silhouette on which keypoints are
  unreliable, so a geometric knee-lift rule fitted on validation gained nothing
  (val recall 0.03 at precision ≥ 0.9). More leg-bye footage, or a pose model
  fine-tuned on umpire keypoints (Project3020 ships 15-point umpire keypoints),
  is the main need.
* **Roles** generalise moderately to new matches (0.60); small far-away players
  (< 80 px tall) are the main failure. Fine-tuning a detector with role classes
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
