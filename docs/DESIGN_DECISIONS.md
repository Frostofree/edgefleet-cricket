# Design decisions under scarce data and scarce compute

This note explains *why* the system looks the way it does. Two constraints
shaped almost every choice: there is no public dataset that matches the task,
and all training ran on a 2-core CPU in roughly a day. Full numbers are in
[`REPORT.md`](REPORT.md).

## 1. The data problem, and how it set the architecture

**What the task needs:** broadcast delivery clips labelled with the outcome
(wide, leg bye, boundary) *and* every person labelled with a role.

**What exists publicly:**

| need | best public option | why it falls short |
|---|---|---|
| outcome-labelled delivery clips | LCric (per-ball runs/wides), CricketEC (fours/sixes) | LCric needs ~1000 h of YouTube; neither covers leg byes |
| leg-bye examples of any kind | ~260 umpire images, ~5 source videos | tiny, few independent videos |
| player roles | 6 small Roboflow sets | different matches, annotators and box conventions |

**Decision 1: classify the outcome from the umpire's signal.** Every target
outcome has a distinct, Law-defined umpire signal, and ~5k labelled umpire
images exist across six public datasets. That turns an impossible
video-classification problem into a feasible pose-classification one. The cost
is explicit: if the camera never shows the umpire signalling, the system answers
"no signal detected" (2 of the 6 external clips are like this).

**Decision 2: use body keypoints, not pixels, for the signal.** A fine-tuned image
classifier reached 0.18 training loss but only 0.35 validation accuracy: it
memorised each video's background, kit and the captions burned into
instructional videos ("Leg bye", "Boundary 6"). Keypoints cannot see any of
that, transfer across videos, and are cheap to train on. Pose won at every
fusion weight on validation.

**Decision 3: borrow negatives from a different task.** The signal datasets
photograph umpires *while* signalling, so the model had never seen an umpire
simply standing with hands clasped, which it read as the start of a *four*. The
player-role datasets contain ~1,100 umpires in ordinary play; adding them as
"no signal" was the single biggest gain (test accuracy 0.66 → 0.75, leg-bye
recall 0.41 → 0.63, four 0.09 → 0.43).

**Decision 4: merge, audit and clean rather than annotate.** With no time to
label new data, the work went into making the existing labels trustworthy:
unifying 40+ class names, grouping crops by source video (Roboflow augmentations
and consecutive frames had leaked across the original splits: 3,928 crops),
detecting duplicates across datasets (two "different" datasets were re-uploads
of the same images), and fixing 14 conflicting labels by eye.

## 2. The compute problem, and how it set the models

**Decision 5: small pretrained models plus light heads.** Every model is either
pretrained and frozen (YOLOv8s-pose, YOLOv8n/m-pose keypoints) or small and
quick to train (a YOLOv8n-cls role classifier; gradient-boosted trees on
keypoint features). Keypoint extraction for 5k crops took ~2 minutes; the
signal classifier trains in under a minute, which made proper cross-validation
affordable.

**Decision 6: spend compute on evaluation, not bigger models.** Because the
signal model is cheap, 5-fold cross-validation grouped by video could be used for
every choice. This mattered: tuning on a single validation split improved
validation and *hurt* test, because that split held essentially one leg-bye
video. Grouped cross-validation fixed it.

**Decision 7: accept known trade-offs rather than chase them.** A role-aware
detector fine-tuned on CPU (5 epochs) improved player roles (0.59 → 0.67 end to
end) but found fewer umpires (0.92 → 0.71). Since the primary task depends on
the umpire, the original detector stays the default and the fine-tuned one is an
option. Larger models and long GPU training would likely remove the trade-off.

## 3. Evaluation discipline, given small data

* **Leakage-proof splits:** groups are whole source videos; the test split is
  locked by SHA-256 and verified before every evaluation.
* **Held-out by construction:** leg-bye test videos were chosen so that none of
  their footage appears in training; role test sets are entire unseen datasets.
* **Choices on validation or out-of-fold predictions only;** test scored after.
  Where test failures inspired an idea, the report flags it.
* **A fresh external test:** six club-match clips, labels fixed and code frozen
  before running. Clean result 2/6, reported alongside the optimistic re-score.
* **Confidence intervals everywhere,** because 63 leg-bye test crops from three
  sources cannot support bare point estimates.

## 4. What I would do with more data and compute

1. Label ~200 broadcast delivery clips with outcomes, to evaluate (and train)
   at the level the task is actually defined.
2. A temporal model over whole umpire tracks (keypoint sequences), to separate
   the four sweep from a held arm and to remove the need for hand-tuned thresholds.
3. Fine-tune detector and pose models on cricket footage on GPU, removing the
   player/umpire detection trade-off.
4. A second outcome cue that does not need the umpire (ball trajectory or
   scoreboard OCR) for clips where the signal is off-camera.
