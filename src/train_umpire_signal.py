"""
Improved umpire-signal classifier (v2).

Variants compared on the VALIDATION split only:
  * keypoint source: YOLOv8n-pose vs YOLOv8m-pose
  * features: static (one frame) vs temporal (causal ~0.3 s window, motion stats)
Then, for the selected variant:
  * flip test-time augmentation (average of original + mirrored pose)
  * per-class log-probability offsets tuned on validation (coordinate ascent on
    macro-F1) -> corrects the model's conservatism on rare classes (leg bye)
  * refit on train+val, single scoring of the locked TEST split.
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score

sys.path.insert(0, str(Path(__file__).parent))
from pose_features import feature_vector, hflip  # noqa: E402
from temporal_features import build_windows, motion_only_features, window_features  # noqa: E402
from train_umpire_pose import bootstrap_ci, per_class_recall_ci  # noqa: E402


def feats(kp, sizes, windows, temporal, flip):
    rows = []
    for i, w in enumerate(windows):
        if temporal == "motion":
            rows.append(motion_only_features([kp[j] for j in w], [sizes[j][0] for j in w], flip=flip))
        elif temporal:
            rows.append(window_features([kp[j] for j in w], [sizes[j][0] for j in w], flip=flip))
        else:
            k = hflip(kp[i], sizes[i][0]) if flip else kp[i]
            rows.append(feature_vector(k))
    return np.nan_to_num(np.stack(rows), nan=0.0, posinf=0.0, neginf=0.0)


def make_clf():
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_leaf_nodes=31,
                                          l2_regularization=1.0, class_weight="balanced", random_state=0)


def tta_proba(clf, X, Xf):
    return 0.5 * (clf.predict_proba(X) + clf.predict_proba(Xf))


def tune_bias(P, y, classes, iters=3, grid=np.linspace(-2, 2, 21)):
    """Per-class additive offsets on log-probabilities maximising macro-F1 (val only)."""
    b = np.zeros(len(classes))
    L = np.log(P + 1e-9)
    best = f1_score(y, np.array(classes)[np.argmax(L + b, 1)], average="macro")
    for _ in range(iters):
        for k in range(len(classes)):
            for g in grid:
                bb = b.copy()
                bb[k] = g
                s = f1_score(y, np.array(classes)[np.argmax(L + bb, 1)], average="macro")
                if s > best + 1e-6:
                    best, b = s, bb
    return b, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--pose", nargs="+", required=True, help="name=path.npz ...")
    ap.add_argument("--out-model", required=True)
    ap.add_argument("--out-metrics", required=True)
    a = ap.parse_args()
    m = pd.read_csv(a.manifest)
    y, sp = m.label.values, m.split.values
    tr, va, te = sp == "train", sp == "val", sp == "test"
    results, cache = {}, {}
    for spec in a.pose:
        name, path = spec.split("=")
        z = np.load(path, allow_pickle=True)
        assert list(z["path"]) == list(m.path)
        kp, sizes, found = z["kp"], z["sizes"], z["found"]
        windows = build_windows(m, kp, sizes, found)
        for temporal in (False, "motion", True):
            X = feats(kp, sizes, windows, temporal, False)
            Xf = feats(kp, sizes, windows, temporal, True)
            trm = tr & found
            clf = make_clf().fit(np.concatenate([X[trm], Xf[trm]]), np.concatenate([y[trm], y[trm]]))
            classes = list(clf.classes_)
            Pv = clf.predict_proba(X[va])
            Pv_tta = tta_proba(clf, X[va], Xf[va])
            key = f"{name}|{ {False: 'static', 'motion': 'motion', True: 'temporal'}[temporal] }"
            results[key] = {
                "val_macro_f1": float(f1_score(y[va], np.array(classes)[Pv.argmax(1)], average="macro")),
                "val_macro_f1_tta": float(f1_score(y[va], np.array(classes)[Pv_tta.argmax(1)], average="macro")),
            }
            cache[key] = (X, Xf, found, classes, Pv_tta, windows)
            print(key, results[key])
    best = max(results, key=lambda k: results[k]["val_macro_f1_tta"])
    X, Xf, found, classes, Pv_tta, windows = cache[best]
    bias, val_after = tune_bias(Pv_tta, y[va], classes)
    print("selected", best, "| bias", dict(zip(classes, bias.round(2))), "| val macro-F1 after bias", round(val_after, 4))
    # refit on train+val, score test once
    tv = (tr | va) & found
    clf = make_clf().fit(np.concatenate([X[tv], Xf[tv]]), np.concatenate([y[tv], y[tv]]))
    Pt = np.log(tta_proba(clf, X[te], Xf[te]) + 1e-9) + bias
    pte = np.array(classes)[Pt.argmax(1)]
    yte = y[te]
    rep = classification_report(yte, pte, labels=classes, output_dict=True, zero_division=0)
    out = {
        "variants_val": results, "selected": best, "class_bias": dict(zip(classes, bias.tolist())),
        "val_macro_f1_after_bias": val_after, "refit_trainval": True,
        "note": "test split had been scored before (v1); all v2 choices were made on validation only",
        "test": {
            "n": int(te.sum()), "accuracy": float((pte == yte).mean()),
            "accuracy_ci95": bootstrap_ci(yte, pte, lambda p, q: (p == q).mean()),
            "macro_f1": float(f1_score(yte, pte, average="macro")),
            "macro_f1_ci95": bootstrap_ci(yte, pte, lambda p, q: f1_score(p, q, average="macro")),
            "per_class": {c: {**{k: rep[c][k] for k in ("precision", "recall", "f1-score")},
                              "recall_ci": per_class_recall_ci(yte, pte, c)} for c in classes},
            "confusion_matrix": {"labels": classes, "matrix": confusion_matrix(yte, pte, labels=classes).tolist()},
        },
    }
    Path(a.out_metrics).write_text(json.dumps(out, indent=2), encoding="utf-8")
    joblib.dump({"clf": clf, "classes": classes, "bias": bias, "features": best.split("|")[1],
                 "pose_source": best.split("|")[0], "kind": "pose_v2"}, a.out_model)
    print(classification_report(yte, pte, labels=classes, digits=3, zero_division=0))
    print("test acc %.3f CI %s macroF1 %.3f" % (out["test"]["accuracy"], out["test"]["accuracy_ci95"],
                                                  out["test"]["macro_f1"]))


if __name__ == "__main__":
    main()
