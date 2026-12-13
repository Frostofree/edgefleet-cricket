"""
Tune the temporal smoothing on a VALIDATION video (umpire-me-1, val split).
Replays the per-frame probabilities the pipeline produced with every parameter
combination and picks the one with the best frame-level macro-F1 against the
ground-truth frame labels. Writes configs/smoothing.json.
"""
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).parent))
from smoothing import replay  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main(ann_path, pattern, fps):
    man = pd.read_csv(ROOT / "configs/umpire_manifest_split.csv")
    gt = {}
    for o, l, s in zip(man.orig_file, man.label, man.split):
        m = re.match(pattern, o)
        if m:
            assert s == "val", "tuning video must be a validation video"
            gt[int(m.group(1))] = l
    ann = json.loads(Path(ann_path).read_text())
    ids = [int(p.stem) for p in sorted(Path(ann["summary"]["source"]).glob("*.jpg"))]
    classes = None
    probs = []
    for fr in ann["frames"]:
        p = fr["umpire_signal_probs"]
        if p and classes is None:
            classes = list(p)
        probs.append(np.array([p[c] for c in classes]) if p else None)
    keep = [i for i, fr in enumerate(ann["frames"]) if ids[fr["frame"]] in gt]
    y = [gt[ids[ann["frames"][i]["frame"]]] for i in keep]
    raw = [classes[int(np.argmax(probs[i]))] if probs[i] is not None else "none" for i in keep]
    res = {"raw_macro_f1": f1_score(y, raw, average="macro"), "grid": []}
    for win_s, thr, min_s in itertools.product((0.0, 0.17, 0.33, 0.5, 0.75), (0.3, 0.4, 0.5, 0.6),
                                               (0.0, 0.08, 0.17, 0.33)):
        live = replay(probs, classes, max(1, round(win_s * fps)), thr, max(1, round(min_s * fps)))
        pred = [live[i] for i in keep]
        res["grid"].append({"window_s": win_s, "thresh": thr, "min_s": min_s,
                            "macro_f1": f1_score(y, pred, average="macro"),
                            "acc": float(np.mean(np.array(pred) == np.array(y)))})
    best = max(res["grid"], key=lambda r: r["macro_f1"])
    old = next(r for r in res["grid"] if r["window_s"] == 0.75 and r["thresh"] == 0.6 and r["min_s"] == 0.33)
    print(f"val video frames {len(y)} | raw macro-F1 {res['raw_macro_f1']:.3f} | "
          f"old-ish setting {old['macro_f1']:.3f} | best {best}")
    cfg = {"sig_window_s": best["window_s"], "sig_thresh": best["thresh"], "sig_min_s": best["min_s"],
           "tuned_on": "umpire-me-1 (validation split)", "val_frame_macro_f1": best["macro_f1"],
           "val_raw_macro_f1": res["raw_macro_f1"]}
    (ROOT / "configs/smoothing.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (ROOT / "docs/metrics/smoothing_grid.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1], r"^umpire-me-1_mp4-(\d+)_jpg", 12.0)
