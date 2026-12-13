"""
Compare umpire-signal models: pose-only vs appearance-only vs late fusion.
Selection uses the VALIDATION split; the locked TEST split is scored once.
Also runs the caption-shortcut probe: appearance accuracy on test crops whose
bottom 30% is blanked (where burned-in captions such as "Leg bye" sit).
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import f1_score
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent))
from train_umpire_pose import featurise  # noqa: E402


def app_probs(model, paths, classes, mask_bottom=0.0, batch=64):
    out = []
    for i in range(0, len(paths), batch):
        ims = []
        for p in paths[i:i + batch]:
            im = np.array(Image.open(p).convert("RGB"))[:, :, ::-1].copy()
            if mask_bottom:
                h = im.shape[0]
                im[int(h * (1 - mask_bottom)):] = 0
            ims.append(im)
        for r in model(ims, imgsz=192, verbose=False):
            pr = r.probs.data.cpu().numpy()
            names = [model.names[k] for k in range(len(model.names))]
            out.append([pr[names.index(c)] for c in classes])
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--pose", required=True)
    ap.add_argument("--pose-model", required=True)
    ap.add_argument("--app-model", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    m = pd.read_csv(a.manifest)
    z = np.load(a.pose, allow_pickle=True)
    pm = joblib.load(a.pose_model)["clf"]
    classes = list(pm.classes_)
    X = featurise(z["kp"], z["sizes"])
    P_pose = pm.predict_proba(X)
    app = YOLO(a.app_model)
    res = {}
    for split in ("val", "test"):
        idx = np.where(m.split.values == split)[0]
        y = m.label.values[idx]
        paths = [a.root + "/" + p for p in m.path.values[idx]]
        Pa = app_probs(app, paths, classes)
        Pp = P_pose[idx]
        r = {}
        for w in (0.0, 0.25, 0.5, 0.75, 1.0):  # weight on pose
            pred = np.array(classes)[np.argmax(w * Pp + (1 - w) * Pa, 1)]
            r[f"w_pose={w}"] = {"acc": float((pred == y).mean()),
                                "macro_f1": float(f1_score(y, pred, average="macro"))}
        if split == "test":
            Pm = app_probs(app, paths, classes, mask_bottom=0.3)
            pred = np.array(classes)[Pm.argmax(1)]
            r["appearance_caption_masked"] = {"acc": float((pred == y).mean()),
                                              "macro_f1": float(f1_score(y, pred, average="macro"))}
            lb = y == "legbye"
            r["legbye_recall"] = {
                "pose": float((np.array(classes)[Pp.argmax(1)][lb] == "legbye").mean()),
                "appearance": float((np.array(classes)[Pa.argmax(1)][lb] == "legbye").mean()),
                "appearance_masked": float((np.array(classes)[Pm.argmax(1)][lb] == "legbye").mean())}
        res[split] = r
        print(split, json.dumps(r, indent=1))
    best_w = max(res["val"], key=lambda k: res["val"][k]["macro_f1"])
    res["selected_on_val"] = best_w
    res["test_at_selected"] = res["test"][best_w]
    Path(a.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("selected on val:", best_w, "-> test", res["test"][best_w])


if __name__ == "__main__":
    main()
