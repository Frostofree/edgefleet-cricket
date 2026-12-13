"""
Train the pose-based umpire-signal classifier.

Input : keypoints extracted by YOLOv8n-pose for every crop in the locked,
        group-split manifest (configs/umpire_manifest_split.csv).
Model : selected on the VALIDATION split only (macro-F1); the TEST split is
        scored once, at the end, and reported with bootstrap 95% CIs.
Output: weights/umpire_pose_clf.joblib + docs/metrics/umpire_pose.json
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from pose_features import feature_vector, hflip  # noqa: E402

CLASSES = ["wide", "legbye", "four", "six", "noball", "out", "none"]


def featurise(kp, sizes, flip=False):
    rows = []
    for k, (w, _) in zip(kp, sizes):
        rows.append(feature_vector(hflip(k, w) if flip else k))
    return np.nan_to_num(np.stack(rows), nan=0.0, posinf=0.0, neginf=0.0)


def bootstrap_ci(y, p, fn, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        vals.append(fn(y[i], p[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def per_class_recall_ci(y, p, cls, n=1000, seed=0):
    idx = np.where(y == cls)[0]
    if len(idx) == 0:
        return None
    rng = np.random.default_rng(seed)
    hits = (p[idx] == cls).astype(float)
    bs = [hits[rng.integers(0, len(idx), len(idx))].mean() for _ in range(n)]
    return {"n": int(len(idx)), "recall": float(hits.mean()),
            "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--pose", required=True, help="npz from extract step")
    ap.add_argument("--out-model", required=True)
    ap.add_argument("--out-metrics", required=True)
    ap.add_argument("--refit-trainval", action="store_true",
                    help="after selecting the model on val, refit it on train+val before the single test scoring")
    a = ap.parse_args()

    m = pd.read_csv(a.manifest)
    z = np.load(a.pose, allow_pickle=True)
    assert list(z["path"]) == list(m.path), "pose file does not match manifest order"
    kp, sizes, found = z["kp"], z["sizes"], z["found"]
    y = m.label.values
    sp = m.split.values

    X = featurise(kp, sizes)
    Xf = featurise(kp, sizes, flip=True)
    tr, va, te = sp == "train", sp == "val", sp == "test"
    # flip augmentation on train only; drop crops where no person was found from training
    trm = tr & found
    Xtr = np.concatenate([X[trm], Xf[trm]])
    ytr = np.concatenate([y[trm], y[trm]])

    cands = {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(
            max_iter=3000, C=1.0, class_weight="balanced")),
        "mlp": make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(128, 64), alpha=1e-3, max_iter=600, early_stopping=True,
            random_state=0)),
        "hgb": HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.06, max_leaf_nodes=31, l2_regularization=1.0,
            class_weight="balanced", random_state=0),
    }
    val_scores = {}
    for name, clf in cands.items():
        clf.fit(Xtr, ytr)
        val_scores[name] = float(f1_score(y[va], clf.predict(X[va]), average="macro"))
        print(f"val macro-F1 {name}: {val_scores[name]:.3f}")
    best = max(val_scores, key=val_scores.get)
    clf = cands[best]
    print(f"selected on val: {best}")
    if a.refit_trainval:
        tv = (tr | va) & found
        clf.fit(np.concatenate([X[tv], Xf[tv]]), np.concatenate([y[tv], y[tv]]))
        print("refit selected model on train+val")

    # single scoring of the locked test split
    pte = clf.predict(X[te])
    yte = y[te]
    labels = [c for c in CLASSES if c in set(y)]
    rep = classification_report(yte, pte, labels=labels, output_dict=True, zero_division=0)
    cm = confusion_matrix(yte, pte, labels=labels)
    acc = float((pte == yte).mean())
    res = {
        "model": best, "val_macro_f1": val_scores, "refit_trainval": bool(a.refit_trainval),
        "test": {
            "n": int(te.sum()),
            "accuracy": acc,
            "accuracy_ci95": bootstrap_ci(yte, pte, lambda a, b: (a == b).mean()),
            "macro_f1": float(f1_score(yte, pte, average="macro")),
            "macro_f1_ci95": bootstrap_ci(yte, pte, lambda a, b: f1_score(a, b, average="macro")),
            "per_class": {c: {**{k: rep[c][k] for k in ("precision", "recall", "f1-score")},
                              "recall_ci": per_class_recall_ci(yte, pte, c)} for c in labels},
            "confusion_matrix": {"labels": labels, "matrix": cm.tolist()},
            "person_found_rate": float(found[te].mean()),
        },
    }
    Path(a.out_metrics).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_metrics).write_text(json.dumps(res, indent=2), encoding="utf-8")
    joblib.dump({"clf": clf, "classes": labels, "kind": "pose"}, a.out_model)
    print(classification_report(yte, pte, labels=labels, digits=3, zero_division=0))
    print("test acc %.3f  CI %s" % (acc, res["test"]["accuracy_ci95"]))


if __name__ == "__main__":
    main()
