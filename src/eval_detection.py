"""
Person detection + end-to-end role evaluation on the held-out role test sources
(cricketdataset + Cardiff: unseen matches), using the pipeline's real detector.

For every test frame: YOLOv8s-pose person boxes (same settings as the pipeline)
are matched one-to-one to the labelled people by IoU >= 0.5 (greedy, highest IoU
first). Reported:
  * recall per role and overall (labelled people that were detected)
  * precision as a LOWER BOUND: these datasets do not label every person
    (spectators, some fielders), so some unmatched detections are real people
  * end-to-end role accuracy: detector boxes -> role classifier -> the pipeline's
    frame-level assignment (caps), scored on matched boxes against the labels
Nothing here is used to choose anything; it is a report.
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
from eval_roles import boot  # noqa: E402
from eval_roles_frames import COARSE, assign  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--det", default=str(ROOT / "weights/yolov8s-pose.pt"))
    ap.add_argument("--role", default=str(ROOT / "weights/role_cls.pt"))
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--out", default=str(ROOT / "docs/metrics/detection.json"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz-cap", type=int, default=960)
    ap.add_argument("--nms-iou", type=float, default=0.7)
    ap.add_argument("--match-iou", type=float, default=0.5)
    ap.add_argument("--role-source", default="classifier", choices=["classifier", "detector", "average"],
                    help="with a role-trained detector: where per-box role probabilities come from")
    a = ap.parse_args()
    det, role = YOLO(a.det), YOLO(a.role)
    names = [role.names[i] for i in range(len(role.names))]
    frames = [f for f in json.loads(Path(a.frames).read_text()) if f.get("split", "test") == a.split]
    hit = defaultdict(list)
    n_det = n_match = 0
    role_ok, small_hit = [], []
    for f in frames:
        W, H = f["size"]
        img = Image.open(f["image"]).convert("RGB")
        sz = min(a.imgsz_cap, int(np.ceil(max(W, H) / 32) * 32))
        role_det = len(det.names) > 1 and det.names[0] != "person"
        r = det(np.array(img)[:, :, ::-1], classes=None if role_det else [0], conf=a.conf, imgsz=sz,
                iou=a.nms_iou, agnostic_nms=role_det, verbose=False)[0]
        D = r.boxes.xyxy.cpu().numpy()
        G = [((b["xywhn"][0] - b["xywhn"][2] / 2) * W, (b["xywhn"][1] - b["xywhn"][3] / 2) * H,
              (b["xywhn"][0] + b["xywhn"][2] / 2) * W, (b["xywhn"][1] + b["xywhn"][3] / 2) * H) for b in f["boxes"]]
        gl = [COARSE.get(b["label"], b["label"]) for b in f["boxes"]]
        pairs = sorted(((iou(d, g), i, j) for i, d in enumerate(D) for j, g in enumerate(G)), reverse=True)
        md, mg, match = set(), set(), {}
        for v, i, j in pairs:
            if v < a.match_iou:
                break
            if i not in md and j not in mg:
                md.add(i)
                mg.add(j)
                match[i] = j
        n_det += len(D)
        n_match += len(match)
        for j, l in enumerate(gl):
            hit[l].append(j in mg)
            hit["all"].append(j in mg)
            if (G[j][3] - G[j][1]) < 80:
                small_hit.append(j in mg)
        if len(D):
            crops = [img.crop(tuple(int(v) for v in d)) for d in D]
            P = np.stack([x.probs.data.cpu().numpy() for x in role(crops, imgsz=128, verbose=False)])
            if role_det and a.role_source != "classifier":
                dn = [det.names[k] for k in range(len(det.names))]
                Pd = np.full((len(D), len(names)), 0.0)
                for i, (c, cf) in enumerate(zip(r.boxes.cls.int().tolist(), r.boxes.conf.tolist())):
                    Pd[i] = (1 - cf) / (len(names) - 1)
                    Pd[i, names.index(dn[c])] = cf
                P = Pd if a.role_source == "detector" else 0.5 * (P + Pd)
            pred = assign(P, names)
            role_ok += [pred[i] == gl[j] for i, j in match.items()]
    res = {
        "frames": len(frames), "labelled_people": len(hit["all"]), "detections": n_det,
        "recall_iou50": float(np.mean(hit["all"])), "recall_ci95": boot(hit["all"]),
        "recall_by_role": {k: {"n": len(v), "recall": float(np.mean(v))} for k, v in hit.items() if k != "all"},
        "recall_people_under_80px": {"n": len(small_hit), "recall": float(np.mean(small_hit)) if small_hit else None},
        "precision_lower_bound": n_match / max(n_det, 1),
        "end_to_end_role_accuracy_on_matched": float(np.mean(role_ok)), "end_to_end_role_ci95": boot(role_ok),
        "matched": len(role_ok),
        "note": "precision is a lower bound: not every person in these frames is labelled",
    }
    Path(a.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
