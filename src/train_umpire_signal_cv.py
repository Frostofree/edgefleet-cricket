"""
Umpire-signal classifier v3: model choices by GROUPED cross-validation.

Why: the single validation split holds only a few videos per class (leg bye:
essentially one back-lit silhouette video), so choices tuned on it did not
transfer to test (v2: val macro-F1 0.61 -> 0.70, test 0.619 -> 0.607).
Here every choice (feature variant, n/m keypoint ensemble, per-class offsets)
is scored on out-of-fold predictions from 5-fold GroupKFold over train+val,
with groups = source videos / duplicate clusters. The test split is scored once.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).parent))
from temporal_features import build_windows  # noqa: E402
from train_umpire_pose import bootstrap_ci, per_class_recall_ci  # noqa: E402
from train_umpire_signal import feats, make_clf, tune_bias  # noqa: E402

VARIANTS = [("n", "static"), ("m", "static"), ("m", "motion")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--pose-n", required=True)
    ap.add_argument("--pose-m", required=True)
    ap.add_argument("--out-model", required=True)
    ap.add_argument("--out-metrics", required=True)
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()
    m = pd.read_csv(a.manifest)
    y, sp, grp = m.label.values, m.split.values, m.group.values
    tv = np.where(sp != "test")[0]
    te = np.where(sp == "test")[0]
    data = {}
    for src, path in (("n", a.pose_n), ("m", a.pose_m)):
        z = np.load(path, allow_pickle=True)
        assert list(z["path"]) == list(m.path)
        win = build_windows(m, z["kp"], z["sizes"], z["found"])
        for kind in ("static", "motion"):
            if (src, kind) in VARIANTS:
                data[(src, kind)] = (feats(z["kp"], z["sizes"], win, kind if kind != "static" else False, False),
                                     feats(z["kp"], z["sizes"], win, kind if kind != "static" else False, True),
                                     z["found"])
    classes = sorted(set(y))
    cv = StratifiedGroupKFold(n_splits=a.folds, shuffle=True, random_state=0)
    oof = {v: np.zeros((len(tv), len(classes))) for v in VARIANTS}
    for k, (itr, iva) in enumerate(cv.split(tv, y[tv], grp[tv])):
        tri, vai = tv[itr], tv[iva]
        for v in VARIANTS:
            X, Xf, found = data[v]
            t = tri[found[tri]]
            clf = make_clf().fit(np.concatenate([X[t], Xf[t]]), np.concatenate([y[t], y[t]]))
            assert list(clf.classes_) == classes
            oof[v][iva] = 0.5 * (clf.predict_proba(X[vai]) + clf.predict_proba(Xf[vai]))
        print(f"fold {k + 1}/{a.folds} done", flush=True)
    yt = y[tv]
    scores = {}
    for r in range(1, len(VARIANTS) + 1):
        for combo in itertools.combinations(VARIANTS, r):
            P = np.mean([oof[v] for v in combo], 0)
            name = "+".join(f"{s}|{k}" for s, k in combo)
            scores[name] = {"oof_macro_f1": float(f1_score(yt, np.array(classes)[P.argmax(1)], average="macro")),
                            "oof_legbye_recall": float((np.array(classes)[P.argmax(1)][yt == "legbye"] == "legbye").mean()),
                            "oof_four_recall": float((np.array(classes)[P.argmax(1)][yt == "four"] == "four").mean())}
            print(name, scores[name])
    best = max(scores, key=lambda k: scores[k]["oof_macro_f1"])
    combo = [tuple(c.split("|")) for c in best.split("+")]
    P = np.mean([oof[v] for v in combo], 0)
    bias, oof_after = tune_bias(P, yt, classes)
    pb = np.array(classes)[(np.log(P + 1e-9) + bias).argmax(1)]
    print("selected", best, "| bias", dict(zip(classes, bias.round(2))), "| OOF macro-F1",
          round(scores[best]["oof_macro_f1"], 4), "->", round(oof_after, 4),
          "| OOF legbye recall", round(float((pb[yt == 'legbye'] == 'legbye').mean()), 3),
          "four", round(float((pb[yt == 'four'] == 'four').mean()), 3))
    # refit selected members on all of train+val, score test once
    models, Pt = [], []
    for v in combo:
        X, Xf, found = data[v]
        t = tv[found[tv]]
        clf = make_clf().fit(np.concatenate([X[t], Xf[t]]), np.concatenate([y[t], y[t]]))
        models.append({"pose_source": v[0], "features": v[1], "clf": clf})
        Pt.append(0.5 * (clf.predict_proba(X[te]) + clf.predict_proba(Xf[te])))
    Pt = np.log(np.mean(Pt, 0) + 1e-9) + bias
    pte = np.array(classes)[Pt.argmax(1)]
    yte = y[te]
    rep = classification_report(yte, pte, labels=classes, output_dict=True, zero_division=0)
    out = {"cv": f"StratifiedGroupKFold({a.folds}) over train+val, groups=video/duplicate cluster",
           "oof_scores": scores, "selected": best, "class_bias": dict(zip(classes, bias.tolist())),
           "oof_macro_f1_after_bias": oof_after,
           "note": "test split was scored before (v1, v2); every v3 choice was made on out-of-fold predictions",
           "test": {"n": int(len(te)), "accuracy": float((pte == yte).mean()),
                    "accuracy_ci95": bootstrap_ci(yte, pte, lambda p, q: (p == q).mean()),
                    "macro_f1": float(f1_score(yte, pte, average="macro")),
                    "macro_f1_ci95": bootstrap_ci(yte, pte, lambda p, q: f1_score(p, q, average="macro")),
                    "per_class": {c: {**{k: rep[c][k] for k in ("precision", "recall", "f1-score")},
                                      "recall_ci": per_class_recall_ci(yte, pte, c)} for c in classes},
                    "confusion_matrix": {"labels": classes,
                                         "matrix": confusion_matrix(yte, pte, labels=classes).tolist()}}}
    Path(a.out_metrics).write_text(json.dumps(out, indent=2), encoding="utf-8")
    joblib.dump({"kind": "pose_v3_ensemble", "classes": classes, "bias": bias, "members": models}, a.out_model)
    print(classification_report(yte, pte, labels=classes, digits=3, zero_division=0))
    print("test acc %.3f CI %s macroF1 %.3f" % (out["test"]["accuracy"], out["test"]["accuracy_ci95"],
                                                  out["test"]["macro_f1"]))


if __name__ == "__main__":
    main()
