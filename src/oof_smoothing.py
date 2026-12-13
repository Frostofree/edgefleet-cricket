"""
Tune temporal smoothing on MANY videos using out-of-fold (OOF) predictions.

The v6 signal ensemble's OOF probabilities (5-fold StratifiedGroupKFold over
train+val, same folds/seed as src/train_umpire_signal_cv.py, same class
offsets) are ordered by frame id inside every source video that has frame
numbers (Project3020 videos, umpire-wide windows). Each video becomes a sequence
whose every frame was predicted by a model that never saw that video. The
smoothing (src/smoothing.py) is replayed over all sequences for a grid of
window / threshold / leg-bye-specific threshold, and chosen by pooled frame
macro-F1. The test split is not used.
"""
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).parent))
from smoothing import SignalSmoother  # noqa: E402
from temporal_features import build_windows, video_and_frame  # noqa: E402
from train_umpire_signal import feats, make_clf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC_FPS = 25.0 / 2  # Project3020 / umpire-wide frames are ~every 2nd frame of ~25 fps video


class PerClassSmoother(SignalSmoother):
    """SignalSmoother with an optional lower threshold for selected classes."""

    def __init__(self, classes, window, thresh, min_frames, class_thresh=None):
        super().__init__(classes, window, thresh, min_frames)
        self.class_thresh = class_thresh or {}

    def step(self, p):
        self.hist.append(np.zeros(len(self.classes)) if p is None else np.asarray(p))
        valid = [h for h in self.hist if h.sum() > 0]
        if not valid:
            return "none", 0.0, False
        mean = np.mean(valid, 0)
        best, bc = None, -1
        for k, c in enumerate(self.classes):
            if k == self.none_i:
                continue
            thr = self.class_thresh.get(c, self.thresh)
            margin = mean[k] - thr
            if margin >= 0 and margin > bc:
                best, bc = c, margin
        if best is None:
            for o in list(self.run):
                self.run[o] = 0
            return "none", float(mean.max()), False
        for o in list(self.run):
            if o != best:
                self.run[o] = 0
        self.run[best] += 1
        conf = self.run[best] >= self.min
        return (best if conf else "none"), float(mean[self.classes.index(best)]), conf


def main(manifest, pose_n, pose_m, bundle, out_json):
    import joblib
    m = pd.read_csv(manifest)
    y, sp, grp = m.label.values, m.split.values, m.group.values
    tv = np.where(sp != "test")[0]
    b = joblib.load(bundle)
    classes, bias = list(b["classes"]), np.asarray(b["bias"])
    members = [(mm["pose_source"], mm["features"]) for mm in b["members"]]
    data = {}
    for src, path in (("n", pose_n), ("m", pose_m)):
        z = np.load(path, allow_pickle=True)
        win = build_windows(m, z["kp"], z["sizes"], z["found"])
        for s_, kind in members:
            if s_ == src:
                k = kind if kind != "static" else False
                data[(src, kind)] = (feats(z["kp"], z["sizes"], win, k, False),
                                     feats(z["kp"], z["sizes"], win, k, True), z["found"])
    oof = np.zeros((len(tv), len(classes)))
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    for k, (itr, iva) in enumerate(cv.split(tv, y[tv], grp[tv])):
        tri, vai = tv[itr], tv[iva]
        Ps = []
        for v in members:
            X, Xf, found = data[v]
            t = tri[found[tri]]
            clf = make_clf().fit(np.concatenate([X[t], Xf[t]]), np.concatenate([y[t], y[t]]))
            Ps.append(0.5 * (clf.predict_proba(X[vai]) + clf.predict_proba(Xf[vai])))
        lp = np.log(np.mean(Ps, 0) + 1e-9) + bias
        e = np.exp(lp - lp.max(1, keepdims=True))
        oof[iva] = e / e.sum(1, keepdims=True)
        print(f"fold {k + 1}/5", flush=True)
    # sequences: one representative row per (video, frame) with a single labelled box
    rows = defaultdict(dict)
    for pos, i in enumerate(tv):
        v, f = video_and_frame(m.source[i], m.orig_file[i])
        if v is None:
            continue
        rows[(v, grp[i])].setdefault(f, []).append(pos)
    seqs = []
    for key, fr in rows.items():
        frames = sorted(f for f, ps in fr.items() if len(ps) >= 1)
        if len(frames) < 8:
            continue
        seqs.append([(oof[fr[f][0]], y[tv[fr[f][0]]]) for f in frames])
    print(f"{len(seqs)} sequences, {sum(len(s) for s in seqs)} frames")
    raw_pred = [classes[int(np.argmax(p))] for s in seqs for p, _ in s]
    truth = [t for s in seqs for _, t in s]
    res = {"sequences": len(seqs), "frames": len(truth),
           "raw_macro_f1": f1_score(truth, raw_pred, average="macro"), "grid": []}
    for win_s, thr, lb_thr in itertools.product((0.0, 0.25, 0.5, 0.75), (0.3, 0.4, 0.5, 0.6),
                                                 (None, 0.2, 0.3, 0.4)):
        pred = []
        for s in seqs:
            sm = PerClassSmoother(classes, max(1, round(win_s * SRC_FPS)), thr, 1,
                                  {"legbye": lb_thr} if lb_thr is not None else None)
            pred += [sm.step(p)[0] for p, _ in s]
        res["grid"].append({"window_s": win_s, "thresh": thr, "legbye_thresh": lb_thr,
                            "macro_f1": f1_score(truth, pred, average="macro"),
                            "legbye_recall": float(np.mean([p == "legbye" for p, t in zip(pred, truth) if t == "legbye"]))})
    best = max(res["grid"], key=lambda r: r["macro_f1"])
    cur = next(r for r in res["grid"] if r["window_s"] == 0.75 and r["thresh"] == 0.5 and r["legbye_thresh"] is None)
    res["best"], res["current_setting"] = best, cur
    print("raw", round(res["raw_macro_f1"], 4), "| current (0.75 s, 0.5)", round(cur["macro_f1"], 4),
          "| best", best)
    Path(out_json).write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:6])
