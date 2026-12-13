"""
Evaluate player-role classification on held-out SOURCES (unseen matches) and
the geometric striker / non-striker rule.

1. Crop-level role accuracy (batter / bowler / umpire / wicketkeeper / other)
   on the test sources, with bootstrap 95% CIs.
2. Striker rule on test frames that contain a labelled striker AND non-striker:
   (a) given ground-truth roles  -> isolates the geometric rule
   (b) given predicted roles     -> the full role stage
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from ultralytics import YOLO


def boot(x, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def striker_by_rule(bats, keepers, W, H):
    """bats/keepers: lists of xywhn boxes. Same rule as pipeline.assign_roles."""
    def ctr(b):
        return np.array([b[0] * W, (b[1] + b[3] / 2) * H])
    if keepers:
        k = ctr(keepers[0])
        d = [np.linalg.norm(ctr(b) - k) / max(b[3] * H, 1) for b in bats]
        return int(np.argmin(d))
    return int(np.argmin([b[3] for b in bats]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = Path(a.crops)
    m = pd.read_csv(root / "manifest.csv")
    model = YOLO(a.model)
    names = [model.names[i] for i in range(len(model.names))]
    res = {}
    for split in ("val", "test"):
        t = m[m.split == split]
        preds = []
        paths = [str(root / p) for p in t.path]
        for i in range(0, len(paths), 128):
            for r in model(paths[i:i + 128], imgsz=128, verbose=False):
                preds.append(names[int(r.probs.top1)])
        y = t.label.values
        p = np.array(preds)
        labels = sorted(set(y))
        rep = classification_report(y, p, labels=labels, output_dict=True, zero_division=0)
        res[split] = {"n": int(len(y)), "accuracy": float((p == y).mean()),
                      "accuracy_ci95": boot(p == y),
                      "per_class": {c: {k: rep[c][k] for k in ("precision", "recall", "f1-score", "support")}
                                    for c in labels},
                      "confusion": {"labels": labels,
                                    "matrix": confusion_matrix(y, p, labels=labels).tolist()},
                      "sources": sorted(t.source.unique())}
        print(split, f"acc {res[split]['accuracy']:.3f} CI {res[split]['accuracy_ci95']}")
        print(classification_report(y, p, labels=labels, digits=3, zero_division=0))

    # striker rule
    frames = json.loads((root / "test_frames.json").read_text())
    ok_gt, ok_pred, n_pred_two = [], [], 0
    for f in frames:
        W, H = f["size"]
        bx = f["boxes"]
        s = [b for b in bx if b["label"] == "striker"]
        ns = [b for b in bx if b["label"] == "nonstriker"]
        if len(s) != 1 or len(ns) != 1:
            continue
        keep = [b["xywhn"] for b in bx if b["label"] == "wicketkeeper"]
        bats = [s[0]["xywhn"], ns[0]["xywhn"]]
        ok_gt.append(striker_by_rule(bats, keep, W, H) == 0)
        # predicted roles on the GT person boxes
        ip = Path(f["image"]) if Path(f["image"]).exists() else root.parent / f["image"]
        img = Image.open(ip).convert("RGB")
        crops, idx = [], []
        for j, b in enumerate(bx):
            cx, cy, w, h = b["xywhn"]
            crops.append(img.crop((int((cx - w / 2) * W), int((cy - h / 2) * H),
                                   int((cx + w / 2) * W), int((cy + h / 2) * H))))
            idx.append(j)
        pr = [names[int(r.probs.top1)] for r in model(crops, imgsz=128, verbose=False)]
        pb = [bx[j]["xywhn"] for j, r in zip(idx, pr) if r == "batter"]
        pk = [bx[j]["xywhn"] for j, r in zip(idx, pr) if r == "wicketkeeper"]
        if len(pb) == 2 and s[0]["xywhn"] in pb and ns[0]["xywhn"] in pb:
            n_pred_two += 1
            st = striker_by_rule(pb, pk, W, H)
            ok_pred.append(pb[st] == s[0]["xywhn"])
        else:
            ok_pred.append(False)
    res["striker_rule"] = {
        "frames_with_both_batters_labelled": len(ok_gt),
        "rule_accuracy_given_gt_roles": float(np.mean(ok_gt)) if ok_gt else None,
        "rule_accuracy_given_gt_roles_ci95": boot(ok_gt) if ok_gt else None,
        "end_to_end_accuracy_with_predicted_roles": float(np.mean(ok_pred)) if ok_pred else None,
        "end_to_end_ci95": boot(ok_pred) if ok_pred else None,
        "frames_where_both_batters_were_classified_batter": n_pred_two,
    }
    print(json.dumps(res["striker_rule"], indent=1))
    Path(a.out).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
