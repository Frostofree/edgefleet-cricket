"""Extract YOLOv8n-pose keypoints for every crop in a manifest (input to train_umpire_pose.py)."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent))
from pose_features import extract  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True)
ap.add_argument("--root", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--weights", default=str(Path(__file__).resolve().parents[1] / "weights" / "yolov8n-pose.pt"))
a = ap.parse_args()
m = pd.read_csv(a.manifest)
t = time.time()
kp, found, sizes = extract(YOLO(a.weights), [str(Path(a.root) / p) for p in m.path], imgsz=320, batch=32)
np.savez(a.out, kp=kp, found=found, sizes=sizes, path=m.path.values)
print(f"done {len(m)} in {time.time() - t:.0f}s, person found {found.mean():.3f}")
