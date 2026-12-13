#!/usr/bin/env python3
"""
Merge umpire-signal datasets into one cropped, ImageFolder-style dataset,
and optionally extract pose keypoints for a keypoint-based signal classifier.

Sources supported
-----------------
1. Roboflow detection exports in **YOLOv8 format** (download each project with
   "Export -> YOLOv8"), e.g.
     - umpire/umpire_gestures-zgrrr          (DRS, LegBye, NoBall, WideBall)
     - prabu/cricket-umpire-action-detection (No_Action, No_Ball, Out, Six, Wide)
   Each export dir has data.yaml + {train,valid,test}/{images,labels}.
   Every labelled box is cropped (with padding) and filed under its class.
2. SNOW (aaravindravi GitHub / Google Drive): data/umpire_poses/*.jpg with
   filename prefixes no_ball_, out_, sixes_, wide_, no_action_.
   Images are used whole (already umpire-centred).

Output
------
OUT/
  train/<class>/*.jpg   val/<class>/*.jpg   test/<class>/*.jpg
  manifest.csv          (path, split, label, source, orig_file)
  keypoints.npz         (only with --pose): per-crop 17x3 COCO keypoints,
                         normalised to the crop, plus labels and paths
Canonical classes: wide, legbye, four, six, noball, out, none

Splits: Roboflow splits are kept as exported (train/valid/test). Roboflow
augments only its train split, so augmented copies never leak into val/test.
SNOW is split 70/15/15 with a fixed seed.

Usage
-----
python merge_umpire_signals.py \
    --roboflow data/raw/umpire_gestures data/raw/prabu_umpire \
    --snow data/raw/SNOW/data/umpire_poses \
    --out data/umpire_signals --pose
"""
import argparse
import csv
import random
import re
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image

CANON = ["wide", "legbye", "four", "six", "noball", "out", "none"]

# normalised source name -> canonical (None = drop)
NAME_MAP = {
    "wide": "wide", "wideball": "wide", "umpirewide": "wide",
    "legbye": "legbye", "legbyes": "legbye",
    "four": "four", "boundary4": "four", "4": "four", "umpirefour": "four",
    "six": "six", "sixes": "six", "6": "six", "umpiresix": "six",
    "noball": "noball", "umpirenoball": "noball",
    "out": "out", "umpireout": "out",
    "noaction": "none", "none": "none", "idle": "none", "umpirenoaction": "none",
    # A generic "umpire" box is NOT a no-signal label: in several projects it sits
    # around an umpire who is also boxed with a signal class -> would plant conflicts.
    "umpire": None, "nonumpire": None,
    "bye": None,  # different signal from leg bye; keep out rather than confuse
    "drs": None, "thirdumpire": None, "deadball": None, "revokesignal": None,
    "handout": None, "handup": None, "oneshort": None, "takebacks": None,
    "umpireboundarysignal": None, "otherumpiresignal": None,
}
SNOW_PREFIX = {"no_ball": "noball", "out": "out", "sixes": "six",
               "wide": "wide", "no_action": "none"}
SPLIT_MAP = {"train": "train", "valid": "val", "val": "val", "test": "test"}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def norm(name: str):
    return NAME_MAP.get(re.sub(r"[^a-z0-9]", "", name.lower()), "UNMAPPED")


def crop_box(img, cx, cy, w, h, pad=0.15):
    W, H = img.size
    w, h = w * (1 + 2 * pad), h * (1 + 2 * pad)
    x0, y0 = max(0, (cx - w / 2) * W), max(0, (cy - h / 2) * H)
    x1, y1 = min(W, (cx + w / 2) * W), min(H, (cy + h / 2) * H)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    return img.crop((int(x0), int(y0), int(x1), int(y1)))


def ingest_roboflow(root: Path, out: Path, rows, pad):
    cfg = yaml.safe_load((root / "data.yaml").read_text())
    names = cfg["names"]
    is_kpt = "kpt_shape" in cfg  # keypoint export: cls cx cy w h kx ky v ...
    if isinstance(names, dict):  # newer exports: {0: 'a', 1: 'b'}
        names = [names[k] for k in sorted(names)]
    unmapped = {n for n in names if norm(n) == "UNMAPPED"}
    if unmapped:
        print(f"[warn] {root.name}: unmapped classes {unmapped} -> skipped; "
              f"add them to NAME_MAP if wanted")
    src = root.name
    for split_dir in root.iterdir():
        split = SPLIT_MAP.get(split_dir.name)
        if split is None or not (split_dir / "images").is_dir():
            continue
        for ip in (split_dir / "images").iterdir():
            if ip.suffix.lower() not in IMG_EXT:
                continue
            lp = split_dir / "labels" / (ip.stem + ".txt")
            if not lp.exists():
                continue
            img = Image.open(ip).convert("RGB")
            for k, line in enumerate(lp.read_text().splitlines()):
                parts = line.split()
                if len(parts) < 5:
                    continue
                cls = int(parts[0])
                label = norm(names[cls])
                if label in (None, "UNMAPPED"):
                    continue
                vals = list(map(float, parts[1:]))
                if is_kpt:
                    cx, cy, w, h = vals[:4]
                elif len(vals) > 4:  # polygon export -> bbox
                    xs, ys = vals[0::2], vals[1::2]
                    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
                    w, h = max(xs) - min(xs), max(ys) - min(ys)
                else:
                    cx, cy, w, h = vals
                c = crop_box(img, cx, cy, w, h, pad)
                if c is None:
                    continue
                dst = out / split / label / f"{src}__{ip.stem}__{k}.jpg"
                dst.parent.mkdir(parents=True, exist_ok=True)
                c.save(dst, quality=95)
                rows.append([str(dst.relative_to(out)), split, label, src, ip.name])


def ingest_folder(root: Path, out: Path, rows):
    """Folder-per-class dataset: root/<split>/<class>/*.jpg (e.g. the Kaggle set).
    Images are used whole and the dataset's own splits are kept."""
    src = root.name
    for split_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        split = SPLIT_MAP.get(split_dir.name.lower(),
                              "val" if split_dir.name.lower() == "validate" else None)
        if split is None:
            continue
        for cdir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            label = norm(cdir.name)
            if label in (None, "UNMAPPED"):
                print(f"[warn] {src}: folder '{cdir.name}' unmapped -> skipped")
                continue
            for ip in sorted(cdir.iterdir()):
                if ip.suffix.lower() not in IMG_EXT:
                    continue
                dst = out / split / label / f"{src}__{ip.stem}.jpg"
                dst.parent.mkdir(parents=True, exist_ok=True)
                Image.open(ip).convert("RGB").save(dst, quality=95)
                rows.append([str(dst.relative_to(out)), split, label, src, ip.name])


def ingest_snow(root: Path, out: Path, rows, seed):
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXT)
    rng = random.Random(seed)
    by_label = {}
    for p in files:
        for pre, lab in sorted(SNOW_PREFIX.items(), key=lambda x: -len(x[0])):
            if p.name.startswith(pre + "_"):
                by_label.setdefault(lab, []).append(p)
                break
    for lab, ps in by_label.items():  # stratified 70/15/15
        rng.shuffle(ps)
        n = len(ps)
        cut1, cut2 = int(0.7 * n), int(0.85 * n)
        for i, p in enumerate(ps):
            split = "train" if i < cut1 else "val" if i < cut2 else "test"
            dst = out / split / lab / f"snow__{p.stem}.jpg"
            dst.parent.mkdir(parents=True, exist_ok=True)
            Image.open(p).convert("RGB").save(dst, quality=95)
            rows.append([str(dst.relative_to(out)), split, lab, "snow", p.name])


# ---------------------------------------------------------------- pose ----
# COCO keypoint indices
L_SH, R_SH, L_WR, R_WR, L_HIP, R_HIP, L_KN, R_KN = 5, 6, 9, 10, 11, 12, 13, 14


def legbye_rule_score(kp):
    """Hand-crafted baseline: one knee raised well above the other, with a
    wrist near the raised knee. kp: (17,3) in crop-normalised coords
    (y grows downward). Returns a score in [0, 1]."""
    import numpy as np
    xy, conf = kp[:, :2], kp[:, 2]
    if min(conf[[L_HIP, R_HIP, L_KN, R_KN]]) < 0.3:
        return 0.0
    torso = np.linalg.norm(xy[[L_SH, R_SH]].mean(0) - xy[[L_HIP, R_HIP]].mean(0)) + 1e-6
    lift = (xy[[L_KN, R_KN], 1].max() - xy[[L_KN, R_KN], 1].min()) / torso
    raised = L_KN if xy[L_KN, 1] < xy[R_KN, 1] else R_KN
    wr = [w for w in (L_WR, R_WR) if conf[w] > 0.3]
    if not wr:
        return 0.0
    hand = min(np.linalg.norm(xy[w] - xy[raised]) for w in wr) / torso
    s_lift = np.clip((lift - 0.15) / 0.35, 0, 1)   # needs ~>0.3 torso lengths
    s_hand = np.clip(1 - (hand - 0.2) / 0.5, 0, 1)  # wrist within ~0.5 torso
    return float(s_lift * s_hand)


def extract_pose(out: Path, rows, model_name):
    import numpy as np
    from ultralytics import YOLO
    model = YOLO(model_name)
    kps, labels, paths, splits, ok = [], [], [], [], []
    for rel, split, label, _, _ in rows:
        p = out / rel
        r = model(str(p), verbose=False)[0]
        k = np.zeros((17, 3), np.float32)
        found = r.keypoints is not None and len(r.boxes) > 0
        if found:
            i = int(r.boxes.conf.argmax())
            H, W = r.orig_shape
            k[:, :2] = r.keypoints.xy[i].cpu().numpy() / [W, H]
            k[:, 2] = r.keypoints.conf[i].cpu().numpy()
        kps.append(k); labels.append(label); paths.append(rel)
        splits.append(split); ok.append(found)
    kps = np.stack(kps)
    np.savez(out / "keypoints.npz", kp=kps, label=np.array(labels),
             path=np.array(paths), split=np.array(splits), found=np.array(ok))
    print(f"[pose] person found in {sum(ok)}/{len(ok)} crops -> keypoints.npz")

    # quick sanity check of the rule baseline on legbye vs everything else
    scores = np.array([legbye_rule_score(k) for k in kps])
    lb = np.array(labels) == "legbye"
    if lb.any() and (~lb).any():
        for t in (0.3, 0.5):
            pred = scores >= t
            tp, fp = (pred & lb).sum(), (pred & ~lb).sum()
            fn = (~pred & lb).sum()
            print(f"[rule legbye @ {t}] precision={tp/max(tp+fp,1):.2f} "
                  f"recall={tp/max(tp+fn,1):.2f}  (n_legbye={lb.sum()})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roboflow", nargs="*", default=[], type=Path)
    ap.add_argument("--snow", type=Path)
    ap.add_argument("--folder", nargs="*", default=[], type=Path,
                    help="folder-per-class datasets: <root>/<split>/<class>/*.jpg")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--pad", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pose", action="store_true",
                    help="extract COCO keypoints with ultralytics pose model")
    ap.add_argument("--pose-model", default="yolov8n-pose.pt")
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in a.roboflow:
        ingest_roboflow(r, a.out, rows, a.pad)
    for r in a.folder:
        ingest_folder(r, a.out, rows)
    if a.snow:
        ingest_snow(a.snow, a.out, rows, a.seed)

    with open(a.out / "manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "split", "label", "source", "orig_file"])
        w.writerows(rows)

    cnt = Counter((s, l) for _, s, l, _, _ in rows)
    print(f"{'class':<8}" + "".join(f"{s:>7}" for s in ("train", "val", "test")))
    for c in CANON:
        print(f"{c:<8}" + "".join(f"{cnt[(s, c)]:>7}" for s in ("train", "val", "test")))
    print(f"total crops: {len(rows)}  -> {a.out}")

    if a.pose:
        extract_pose(a.out, rows, a.pose_model)


if __name__ == "__main__":
    main()
