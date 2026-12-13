"""
Frame-level role evaluation that mirrors the pipeline's assignment step.

For every val/test frame, all ground-truth person boxes are classified together
and roles are assigned greedily under the pipeline's caps (<=2 batters,
<=1 keeper, <=2 umpires, <=1 bowler). Compared with per-crop argmax.
Selection of any change uses the VAL frames; test is reported alongside.
On test frames that label both batters, the striker rule is applied to the
assigned batters (end-to-end striker accuracy).
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent))
from eval_roles import boot, striker_by_rule  # noqa: E402

CAPS = {"batter": 2, "wicketkeeper": 1, "umpire": 2, "bowler": 1, "other": 99}
COARSE = {"striker": "batter", "nonstriker": "batter"}


def assign(probs, names):
    order = sorted(((probs[i, j], i, j) for i in range(len(probs)) for j in range(len(names))), reverse=True)
    used, out = defaultdict(int), [None] * len(probs)
    for p, i, j in order:
        if out[i] is None and used[names[j]] < CAPS[names[j]]:
            out[i] = names[j]
            used[names[j]] += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--imgsz", type=int, default=128)
    ap.add_argument("--out")
    a = ap.parse_args()
    frames = json.loads(Path(a.frames).read_text())
    model = YOLO(a.model)
    names = [model.names[i] for i in range(len(model.names))]
    res = {}
    for split in ("val", "test"):
        hit_arg, hit_cap, s_ok = [], [], []
        for f in (x for x in frames if x.get("split", "test") == split):
            W, H = f["size"]
            bx = f["boxes"]
            if not bx:
                continue
            img = Image.open(f["image"]).convert("RGB")
            crops = [img.crop((int((b["xywhn"][0] - b["xywhn"][2] / 2) * W), int((b["xywhn"][1] - b["xywhn"][3] / 2) * H),
                               int((b["xywhn"][0] + b["xywhn"][2] / 2) * W), int((b["xywhn"][1] + b["xywhn"][3] / 2) * H)))
                     for b in bx]
            P = np.stack([r.probs.data.cpu().numpy() for r in model(crops, imgsz=a.imgsz, verbose=False)])
            gt = [COARSE.get(b["label"], b["label"]) for b in bx]
            arg = [names[k] for k in P.argmax(1)]
            cap = assign(P, names)
            hit_arg += [g == p for g, p in zip(gt, arg)]
            hit_cap += [g == p for g, p in zip(gt, cap)]
            s = [b for b in bx if b["label"] == "striker"]
            ns = [b for b in bx if b["label"] == "nonstriker"]
            if len(s) == 1 and len(ns) == 1:
                bats = [b["xywhn"] for b, r in zip(bx, cap) if r == "batter"]
                keeps = [b["xywhn"] for b, r in zip(bx, cap) if r == "wicketkeeper"]
                if len(bats) == 2 and s[0]["xywhn"] in bats and ns[0]["xywhn"] in bats:
                    s_ok.append(bats[striker_by_rule(bats, keeps, W, H)] == s[0]["xywhn"])
                else:
                    s_ok.append(False)
        res[split] = {"boxes": len(hit_arg), "acc_argmax": float(np.mean(hit_arg)), "acc_argmax_ci95": boot(hit_arg),
                      "acc_frame_assignment": float(np.mean(hit_cap)), "acc_frame_assignment_ci95": boot(hit_cap)}
        if s_ok:
            res[split]["striker_end_to_end"] = float(np.mean(s_ok))
            res[split]["striker_end_to_end_ci95"] = boot(s_ok)
            res[split]["striker_frames"] = len(s_ok)
        print(split, json.dumps(res[split]))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
