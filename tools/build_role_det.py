#!/usr/bin/env python3
"""
Build a YOLO detection dataset with unified role classes for fine-tuning the
person detector: 0 batter, 1 bowler, 2 umpire, 3 wicketkeeper, 4 other.
Same source-level split as the role classifier (tools/build_role_crops.py):
train = neel, admin, ronith; val = richa; test sources are NOT included.
"""
import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent))
from build_role_crops import SPLIT_OF, coarse, fine  # noqa: E402

CLASSES = ["batter", "bowler", "umpire", "wicketkeeper", "other"]

ap = argparse.ArgumentParser()
ap.add_argument("--players", required=True, type=Path)
ap.add_argument("--out", required=True, type=Path)
a = ap.parse_args()
n = {"train": 0, "val": 0}
for src, split in SPLIT_OF.items():
    if split == "test":
        continue
    root = a.players / src
    names = yaml.safe_load((root / "data.yaml").read_text())["names"]
    for sd in ("train", "valid", "test"):
        for ip in sorted((root / sd / "images").glob("*")):
            lp = root / sd / "labels" / (ip.stem + ".txt")
            if not lp.exists():
                continue
            out = []
            for line in lp.read_text().splitlines():
                p = line.split()
                if len(p) < 5:
                    continue
                f = fine(src, names[int(p[0])])
                if f is None:
                    continue
                out.append(f"{CLASSES.index(coarse(f))} {' '.join(p[1:5])}")
            (a.out / split / "images").mkdir(parents=True, exist_ok=True)
            (a.out / split / "labels").mkdir(parents=True, exist_ok=True)
            dst = a.out / split / "images" / f"{src}__{ip.name}"
            if not dst.exists():
                dst.symlink_to(ip.resolve())
            (a.out / split / "labels" / f"{src}__{ip.stem}.txt").write_text("\n".join(out))
            n[split] += 1
(a.out / "data.yaml").write_text(yaml.safe_dump({"path": str(a.out.resolve()), "train": "train/images",
                                                  "val": "val/images", "names": dict(enumerate(CLASSES))}))
print(n)
