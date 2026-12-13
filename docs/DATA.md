# Data: sources, preparation, annotation, splits

Every dataset used is public. Downloads are scripted in `tools/fetch_datasets.py`,
which also writes an acknowledgement table (`DATA_SOURCES.md`).

## 1. Sources

### Umpire signals (activity / delivery-outcome model)

| Source | Licence | Raw boxes used | Signal classes taken |
|---|---|---|---|
| Roboflow `project3020/cricket-umpire` (keypoint task, 1.17k imgs) | CC BY 4.0 | 1,313 | 4, 6, leg-bye, wide, no ball, out, idle |
| Roboflow `dil-project/umpire-wide` (2.5k imgs) | CC BY 4.0 | 2,515 | four, six, wide, out, no_action |
| Roboflow `umpire/umpire_gestures-zgrrr` | CC BY 4.0 | 113 | LegBye, WideBall, NoBall |
| Roboflow `umpire/umpire_gestures-6brud` | CC BY 4.0 | 464 | Six, Wide_Ball, No_Ball, Out, No_Action |
| Roboflow `prabu/cricket-umpire-action-detection` | CC BY 4.0 | 511 | Six, Wide, No_Ball, Out, No_Action |
| Kaggle `sudarshan24byte/cricket-umpire-signal-dataset` | see Kaggle page | 312 | six, wide, noball, out |

Not used: Roboflow `cricket-glheg/cricket_events` (its classes `bold`, `previous`,
`wicket` look like scoreboard graphics, not umpires; excluded pending a visual check),
and the SNOW Google-Drive release (download failed; its images also appear inside
the Kaggle and 6brud uploads, see §3).

Classes dropped on purpose: `bye` (a different signal from leg bye), `dead-ball`,
`hand out`, `hand up`, `one-short`, `take-backs`, `DRS`, and the generic `umpire`
box, which in some projects sits around an umpire who is *also* boxed with a
signal class and would plant label conflicts.

### Player roles

| Source | Licence | Split role | Classes |
|---|---|---|---|
| Roboflow `neel-ckwq4/cricket-players-mugu4` | CC BY 4.0 | train | Batsman, Bowler, Umpire, Wicket Keeper, players |
| Roboflow `admin-xy1st/cricket_players_detection` | CC BY 4.0 | train | Batsman, Bowler, Umpire, wicketkeeper, players |
| Roboflow `ronith/cricket-work` | CC BY 4.0 | train | batsman, non striker, bowler, umpire, wicket keeper, fielder |
| Roboflow `richa/cricket_player_detection-uvr6z` | CC BY 4.0 | **val** | Batsman, Bowler, Umpire, Wicketkeeper |
| Roboflow `cricketdataset/cricket-dataset-p4fjj` | see page | **test** | batsman-striker, batsman-non-striker, bowler, umpire, wicket-keeper |
| Roboflow `cardiff-university-moxse/batsman` | see page | **test** | Batsman (= striker), Non-striker, Bowler, Umpire, Wicket-keeper |

### Demo footage

| File | Source | Licence | Used for |
|---|---|---|---|
| `wide_pimlico_78b.webm` | Wikimedia Commons, *Pimlico Strollers CC v I Don't Like CC at Crouch End … 78b Video*, by Acabashi | CC BY-SA 4.0 | Wide scenario, full scene |
| `imgE` frame sequence | Frames of one instructional video inside `project3020/cricket-umpire`, **held-out test split** | CC BY 4.0 | All signals (wide, leg bye, four, six) on unseen footage |
| `umpire7` frame sequence | Frames of another video in `project3020/cricket-umpire`, **held-out test split** | CC BY 4.0 | Leg bye on unseen footage |

## 2. Preparation and annotation methodology

No new boxes were drawn by hand. Labels come from the source datasets and were
**unified, cleaned and re-split**:

1. **Crop extraction** (`tools/merge_umpire_signals.py`): every labelled umpire box
   is cropped with 15% padding so training crops look like the tracker crops seen
   at inference. Class names from all sources map to 7 canonical classes:
   `wide, legbye, four, six, noball, out, none`.
2. **Leakage groups** (`tools/make_groups.py`): Roboflow exports contain
   augmented copies of each image and many consecutive frames of the same video.
   File names were inspected per source and every crop got a *group* = the video
   it came from (`umpire-me-3_mp4-0149` -> `umpire-me-3`; `imgE_57` -> `imgE`;
   `frame_1234` -> a 150-frame window). SNOW-named files (`sixes_12`) are grouped
   across the Kaggle and 6brud uploads, which are re-uploads of the same images.
3. **Near-duplicate detection** (`tools/dataset_audit.py`): a 64-bit DCT
   perceptual hash per crop; pairs within Hamming distance 2 are merged into the
   same group (a looser threshold of 6 chained every white-coated umpire into one
   giant cluster, so it was tightened after inspection).
4. **Label cleaning**: 14 near-identical pairs carried different labels. Each was
   inspected visually and fixed or dropped; every change and its reason is in
   `configs/umpire_label_corrections.csv` (e.g. *arms straight up + "Boundary 6"
   caption labelled wide -> six*).
5. **Group-aware split** (`dataset_audit.py resplit`): stratified by class, no
   group or near-duplicate cluster crosses a split boundary. Leg bye comes from
   only ~5 independent videos, so its test videos were chosen deliberately:
   `imgE`, `umpire7` and the 13 stand-alone web images of `zgrrr` are forced
   into **test**, so leg-bye test footage is never seen in training.
6. **Test lock**: `configs/umpire_test_lock.json` holds a SHA-256 of every test
   crop; `dataset_audit.py verify` fails if any test file, label or split
   membership changes or a near-duplicate appears in train/val.

Final umpire-signal split (crops):

| class | train | val | test |
|---|---|---|---|
| four | 625 | 297 | 201 |
| legbye | 118 | 76 | 63 |
| noball | 296 | 129 | 64 |
| none | 930 | 117 | 117 |
| out | 404 | 145 | 157 |
| six | 458 | 138 | 116 |
| wide | 530 | 126 | 114 |

Player roles are split **by whole source dataset** (train: neel, admin, ronith;
val: richa; test: cricketdataset + Cardiff) to measure generalisation to unseen
matches. In val/test sources only one copy per original image is kept (Roboflow
augmentations dropped). Crops: 6,740 train / 396 val / 256 test.

### Hard negatives (v6)
The signalling datasets contain few ordinary stances, so 1,112 umpire crops from
the player-role datasets (ordinary match play) were added as `none`: 992 from the
role *train* sources -> umpire-signal train, 120 from the role *val* source ->
umpire-signal val. Groups are carried over, so cross-validation folds stay
leakage-free. The locked umpire-signal test split is unchanged. A few of these
umpires may be signalling; that label noise was accepted.

## 3. Known data issues found by the audit

* **Burned-in captions.** Instructional videos print the signal name ("Leg bye",
  "Boundary 6") on screen, inside the crop. A pixel model can learn to read the
  caption. This is why the deployed signal model uses **pose keypoints only**;
  the appearance model's reliance on captions was measured (REPORT §4.3).
* **Few independent videos.** `umpire-wide` (2.5k crops) is frames 0-691 of what
  is effectively one video; leg bye comes from ~5 videos. Crop counts overstate
  the amount of independent evidence; confidence intervals are reported.
* **Duplicates across sources.** The Kaggle set and `umpire_gestures-6brud` reuse
  SNOW images; grouped together so they cannot straddle splits.
