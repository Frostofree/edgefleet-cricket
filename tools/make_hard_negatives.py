#!/usr/bin/env python3
"""
Hard negatives for the umpire-signal model (v6).

The umpire-signal datasets photograph umpires *while* signalling, so their
'none' class barely covers ordinary match play (standing, hands clasped, back to
camera). Those poses produced false 'four' events on real match video. The
player-role datasets contain ~1.1k umpire crops from ordinary play; this script
adds the ones from the role TRAIN sources as extra 'none' training data and the
role VAL source as extra 'none' validation data. The locked umpire-signal test
split is not changed. Writes the combined manifest and pose files used by
src/train_umpire_signal_cv.py.

  python tools/make_hard_negatives.py --role-crops data/role_crops \
      --manifest configs/umpire_manifest_split.csv \
      --pose-n data/umpire_pose.npz --pose-m data/umpire_pose_m.npz --out data/hn
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pose_features import extract  # noqa: E402

W = Path(__file__).resolve().parents[1] / "weights"

ap = argparse.ArgumentParser()
ap.add_argument("--role-crops", required=True, type=Path)
ap.add_argument("--manifest", required=True)
ap.add_argument("--pose-n", required=True)
ap.add_argument("--pose-m", required=True)
ap.add_argument("--out", required=True, type=Path)
a = ap.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
r = pd.read_csv(a.role_crops / "manifest.csv")
u = r[(r.label == "umpire") & (r.split.isin(["train", "val"]))].copy()
neg = pd.DataFrame({"path": "ROLE/" + u.path, "split": u.split, "label": "none",
                    "source": "role_" + u.source, "orig_file": u.path.str.split("/").str[-1],
                    "group": "role::" + u.group})
m = pd.read_csv(a.manifest)
pd.concat([m, neg], ignore_index=True).to_csv(a.out / "manifest_hn.csv", index=False)
paths = [str(a.role_crops / p) for p in u.path]
for src, base in (("n", a.pose_n), ("m", a.pose_m)):
    kp, found, sizes = extract(YOLO(str(W / f"yolov8{src}-pose.pt")), paths, imgsz=320, batch=32)
    b = np.load(base, allow_pickle=True)
    np.savez(a.out / f"pose_hn_{src}.npz", kp=np.concatenate([b["kp"], kp]),
             found=np.concatenate([b["found"], found]), sizes=np.concatenate([b["sizes"], sizes]),
             path=np.concatenate([b["path"], neg.path.values]))
print(f"added {len(neg)} hard negatives ({(neg.split == 'train').sum()} train, {(neg.split == 'val').sum()} val)")
