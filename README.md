# Cricket Activity Tagging — EdgeFleet.AI CV assessment

Detects and tracks every person in cricket footage, assigns roles
(**Striker, Non-Striker, Umpire, Wicketkeeper, Other Person**, plus Bowler as an
extra role), and classifies the delivery outcome (**Wide, Leg Bye, Boundary 4/6**,
plus No Ball and Out as extra classes) from the umpire's signal. Output is an
annotated MP4 and per-frame CSV/JSON.

```
frames ──► YOLOv8s-pose + ByteTrack ──► per-person boxes, track IDs, conf
              │
              ├─► role classifier (fine-tuned YOLOv8n-cls on person crops)
              │     + per-track temporal smoothing + one-per-frame caps
              │     + geometric striker rule (batter nearest the keeper)
              │
              └─► umpire crops ─► YOLOv8n-pose + YOLOv8m-pose keypoints
                     ─► pose (+ motion) features ─► 2-model gradient-boosted ensemble
                         (chosen by grouped 5-fold CV, trained with match-play
                         hard negatives) ─► 7 signal classes
                     ─► sliding-window smoothing ─► events ─► delivery outcome
```

**Why it is built this way (scarce data, CPU-only compute):** [`docs/DESIGN_DECISIONS.md`](docs/DESIGN_DECISIONS.md).
Full details, results and limitations: [`docs/REPORT.md`](docs/REPORT.md).
Data sources and annotation method: [`docs/DATA.md`](docs/DATA.md).

## Results (held-out data, 95% bootstrap CIs)

| Component | Test set | Metric |
|---|---|---|
| Umpire signal, 7 classes | 832 crops from videos never seen in training | accuracy **0.75** [0.72, 0.78], macro-F1 0.75 [0.72, 0.77] |
| — Wide | 114 | F1 **0.95** (P 0.96, R 0.93) |
| — Six | 116 | F1 **0.93** (P 0.92, R 0.94) |
| — Leg bye | 63 | F1 **0.78** (P **1.00**, R 0.63) |
| — Four | 201 | F1 0.58 (P 0.91, R 0.43): a sweep; see limitations |
| Player role, 4 classes | 256 crops from 2 unseen source datasets | accuracy 0.60 [0.54, 0.66] |
| Striker rule given correct roles | 35 frames | 35 / 35 (end to end with pipeline role assignment: 0.63) |
| Person detection (real detector, full frames) | 256 people, 2 unseen sources | recall 0.67 (umpire 0.92); roles end to end 0.59 |
| Optional fine-tuned role detector (`--det weights/role_det.pt`) | same | recall 0.73, roles end to end 0.67, but umpire recall 0.71 |

Video-level results on the demo clips are in `outputs/*/summary.json` and in
REPORT §5.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Weights in `weights/` (all needed for inference):
`yolov8s-pose.pt` (detector + tracker input), `yolov8n-pose.pt` (umpire keypoints),
`yolov8m-pose.pt` (umpire keypoints), `role_cls.pt` (trained here),
`role_det.pt` (optional role-aware detector, trained here),
`umpire_signal_v6.joblib` (final signal ensemble, trained here).
`umpire_pose_clf.joblib` is the v1 single model, kept for the record (it used
the earlier hip-anchored features, so the current pipeline does not load it).
`umpire_app_cls.pt` is the appearance baseline used only in the comparison.

## Run inference

```bash
# a video file
python src/pipeline.py --source clip.mp4 --out outputs/clip
# a folder of frames
python src/pipeline.py --source frames_dir/ --fps 12 --out outputs/seq
# options: --stride 2 (every 2nd frame), --imgsz 960, --sig-thresh 0.55
```
Writes to `--out`: `<name>.mp4` (overlays), `detections.csv` (one row per person
per frame: frame, time, track_id, role, role_conf, det_conf, x1,y1,x2,y2),
`annotations.json` (per-frame persons + umpire-signal probabilities + active event),
`summary.json` (delivery outcome, confidence, all events with timestamps).

## Reproduce training and evaluation

```bash
# 1. download sources (needs ROBOFLOW_API_KEY, Kaggle credentials)
python tools/fetch_datasets.py --out data/raw
# 2. umpire-signal crops, leakage groups, audit, group-aware split, test lock
python tools/merge_umpire_signals.py --roboflow data/raw/umpire/rf_project3020_cricket_umpire \
    data/raw/umpire/rf_umpire_wide_2k5 data/raw/umpire/rf_umpire_gestures_zgrrr \
    data/raw/umpire/rf_umpire_gestures_6brud data/raw/umpire/rf_prabu_umpire_action \
    --folder data/raw/umpire/kaggle_umpire_signal --out data/umpire_signals
python tools/make_groups.py data/umpire_signals/manifest.csv
#    (the exact split used is committed: configs/umpire_manifest_split.csv + umpire_test_lock.json)
python tools/dataset_audit.py verify --root data/umpire_signals \
    --manifest configs/umpire_manifest_split.csv --lock configs/umpire_test_lock.json --dup-thr 2
# 3. umpire-signal model
python src/extract_pose.py --manifest configs/umpire_manifest_split.csv \
    --root data/umpire_signals --out data/umpire_pose.npz
python src/extract_pose.py --manifest configs/umpire_manifest_split.csv \
    --root data/umpire_signals --out data/umpire_pose_m.npz --weights weights/yolov8m-pose.pt
python tools/build_role_crops.py --players data/raw/players --out data/role_crops   # (also step 4)
python tools/make_hard_negatives.py --role-crops data/role_crops \
    --manifest configs/umpire_manifest_split.csv \
    --pose-n data/umpire_pose.npz --pose-m data/umpire_pose_m.npz --out data/hn
python src/train_umpire_signal_cv.py --manifest data/hn/manifest_hn.csv \
    --pose-n data/hn/pose_hn_n.npz --pose-m data/hn/pose_hn_m.npz \
    --out-model weights/umpire_signal_v6.joblib --out-metrics docs/metrics/umpire_signal_v6.json
#    smoothing: tuned on the validation video umpire-me-1 -> configs/smoothing.json
python src/pipeline.py --source data/sequences/umpire-me-1 --fps 12 --out work/val_umpire-me-1
python src/tune_smoothing.py work/val_umpire-me-1/annotations.json
#    final smoothing: tuned on out-of-fold predictions over 10 train/val videos
python src/oof_smoothing.py data/hn/manifest_hn.csv data/hn/pose_hn_n.npz data/hn/pose_hn_m.npz \
    weights/umpire_signal_v6.joblib docs/metrics/oof_smoothing.json
# 4. roles
python tools/build_role_crops.py --players data/raw/players --out data/role_crops
yolo classify train model=yolov8n-cls.pt data=data/role_crops imgsz=128 epochs=10 batch=64
python src/eval_roles.py --crops data/role_crops --model weights/role_cls.pt --out docs/metrics/roles.json
python src/eval_detection.py --frames data/role_crops/test_frames.json          # real detector, full frames
python tools/build_role_det.py --players data/raw/players --out data/role_det    # optional role detector
yolo detect train model=yolov8n.pt data=data/role_det/data.yaml imgsz=448 epochs=5
# 5. video-level evaluation on the held-out sequences
python src/eval_sequences.py
```

## Repository layout

```
src/        pipeline.py, pose_features.py, train/eval scripts
tools/      fetch, merge, grouping, audit/split/lock, role-crop builder
configs/    committed split manifest, test lock, label corrections
weights/    trained + pretrained weights
docs/       REPORT.md, DATA.md, metrics/*.json, umpire_audit/
outputs/    processed demo videos + CSV/JSON annotations
samples/    sample annotation files
```

## Acknowledgements
Ultralytics YOLOv8 (AGPL-3.0); ByteTrack; scikit-learn. Datasets: see
`docs/DATA.md` (Roboflow Universe projects listed there, CC BY 4.0 unless noted;
Kaggle *Cricket Umpire Signal Dataset*; Wikimedia Commons video by Acabashi,
CC BY-SA 4.0). SNOW dataset: Ravi et al., 2018, whose images are re-used inside
two of the sources above.
