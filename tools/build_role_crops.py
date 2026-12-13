#!/usr/bin/env python3
"""
Build the player-role crop dataset from the Roboflow player-detection exports.

Unified roles: batter, bowler, umpire, wicketkeeper, other
  * 'batsman-striker', 'batsman-non-striker', 'Non-striker', 'Batsman' -> batter
    (striker vs non-striker is decided geometrically at inference time; the
    explicit striker labels are kept in `fine_label` to evaluate that rule)
  * 'players', 'fielder' -> other
Splits are by WHOLE SOURCE DATASET to measure generalisation to unseen matches:
  test  = rf_striker_nonstriker, rf_cardiff_batsman   (have striker labels)
  val   = rf_richa_players
  train = rf_neel_players, rf_admin_players, rf_ronith_cricket_work
Within a source, every Roboflow augmented copy shares its original's group.

Also writes frames.json: per source image, the boxes with fine labels, used to
evaluate the striker / non-striker rule on whole frames.
"""
import argparse
import csv
import json
import re
from pathlib import Path

import yaml
from PIL import Image

SPLIT_OF = {"rf_striker_nonstriker": "test", "rf_cardiff_batsman": "test",
            "rf_richa_players": "val",
            "rf_neel_players": "train", "rf_admin_players": "train", "rf_ronith_cricket_work": "train"}
STRIKER_SOURCES = {"rf_cardiff_batsman": "Batsman"}  # in these, 'Batsman' means the striker


def fine(src, name):
    k = re.sub(r"[^a-z]", "", name.lower())
    if k in ("batsmanstriker",) or (src in ("rf_cardiff_batsman", "rf_ronith_cricket_work") and k == "batsman"):
        return "striker"
    if k in ("batsmannonstriker", "nonstriker"):
        return "nonstriker"
    if k in ("batsman", "batsmen", "batter"):
        return "batter"
    if k == "bowler":
        return "bowler"
    if k == "umpire":
        return "umpire"
    if k == "wicketkeeper":
        return "wicketkeeper"
    if k in ("players", "fielder"):
        return "other"
    return None


def coarse(f):
    return "batter" if f in ("striker", "nonstriker", "batter") else f


def stem(n):
    s = re.sub(r"\.(jpg|jpeg|png)$", "", n, flags=re.I)
    s = re.sub(r"\.rf\.[0-9a-f]+$", "", s)
    return re.sub(r"_(jpg|jpeg|png)$", "", s, flags=re.I)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--players", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--pad", type=float, default=0.1)
    ap.add_argument("--max-side", type=int, default=160)
    a = ap.parse_args()
    rows, frames = [], []
    for src, split in SPLIT_OF.items():
        root = a.players / src
        names = yaml.safe_load((root / "data.yaml").read_text())["names"]
        seen_test_stems = set()
        for sd in ("train", "valid", "test"):
            for ip in sorted((root / sd / "images").glob("*")):
                lp = root / sd / "labels" / (ip.stem + ".txt")
                if not lp.exists():
                    continue
                g = f"{src}::{stem(ip.name)}"
                # in held-out sources keep one copy per original (drop Roboflow augmentations)
                if split != "train":
                    if g in seen_test_stems:
                        continue
                    seen_test_stems.add(g)
                img = Image.open(ip).convert("RGB")
                W, H = img.size
                boxes = []
                for k, line in enumerate(lp.read_text().splitlines()):
                    p = line.split()
                    if len(p) < 5:
                        continue
                    f = fine(src, names[int(p[0])])
                    if f is None:
                        continue
                    cx, cy, w, h = map(float, p[1:5])
                    boxes.append({"label": f, "xywhn": [cx, cy, w, h]})
                    x0, y0 = max(0, (cx - w / 2 * (1 + a.pad)) * W), max(0, (cy - h / 2 * (1 + a.pad)) * H)
                    x1, y1 = min(W, (cx + w / 2 * (1 + a.pad)) * W), min(H, (cy + h / 2 * (1 + a.pad)) * H)
                    if x1 - x0 < 6 or y1 - y0 < 10:
                        continue
                    c = img.crop((int(x0), int(y0), int(x1), int(y1)))
                    c.thumbnail((a.max_side, a.max_side))
                    lab = coarse(f)
                    dst = a.out / split / lab / f"{src}__{ip.stem}__{k}.jpg"
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    c.save(dst, quality=92)
                    rows.append([str(dst.relative_to(a.out)), split, lab, f, src, g])
                if split in ("val", "test"):
                    frames.append({"split": split, **{"image": str(ip), "source": src, "size": [W, H], "boxes": boxes}})
    with open(a.out / "manifest.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "split", "label", "fine_label", "source", "group"])
        w.writerows(rows)
    (a.out / "test_frames.json").write_text(json.dumps(frames), encoding="utf-8")
    from collections import Counter
    c = Counter((r[1], r[2]) for r in rows)
    for s in ("train", "val", "test"):
        print(s, {k: v for (ss, k), v in sorted(c.items()) if ss == s})


if __name__ == "__main__":
    main()
