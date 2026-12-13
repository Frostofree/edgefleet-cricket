"""
Video-level evaluation of the full pipeline on the held-out test sequences.

Ground truth: every frame of `imgE` / `umpire7` that was annotated in the source
dataset carries a signal label (from configs/umpire_manifest_split.csv; these
groups are in the locked TEST split). The pipeline's per-frame output
(annotations.json -> umpire_signal_probs, smoothed `live_signal`) is compared to it.

Reports, per sequence:
  * frame-level accuracy of the raw per-frame argmax and of the smoothed live signal
  * per-class recall over annotated frames
  * segment-level event recall: for each ground-truth run of a non-'none' signal,
    did the pipeline fire an event of that class overlapping the run (+-0.5 s)?
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NAME2CLS = {"WIDE": "wide", "LEG BYE": "legbye", "BOUNDARY - FOUR": "four", "BOUNDARY - SIX": "six",
            "NO BALL": "noball", "OUT": "out", "no signal": "none", None: "none"}
SEQS = {"heldout_signals_imgE": (r"^imgE_(\d+)_jpg", 12.0),
        "heldout_legbye_umpire7": (r"^umpire7_mp4-(\d+)_jpg", 10.0)}


def gt_for(pattern, man):
    gt = {}
    for o, l in zip(man.orig_file, man.label):
        m = re.match(pattern, o)
        if m:
            gt.setdefault(int(m.group(1)), Counter())[l] += 1
    return {k: v.most_common(1)[0][0] for k, v in gt.items()}


def runs(seq):
    out, cur = [], None
    for f, l in seq:
        if cur and cur[0] == l and f - cur[2] <= 3:
            cur[2] = f
        else:
            if cur:
                out.append(tuple(cur))
            cur = [l, f, f]
    if cur:
        out.append(tuple(cur))
    return out


def main():
    man = pd.read_csv(ROOT / "configs/umpire_manifest_split.csv")
    res = {}
    for name, (pat, fps) in SEQS.items():
        ann_p = ROOT / "outputs" / name / "annotations.json"
        if not ann_p.exists():
            continue
        ann = json.loads(ann_p.read_text())
        frames_dir = sorted(Path(ann["summary"]["source"]).glob("*.jpg"))
        ids = [int(p.stem) for p in frames_dir]  # pipeline frame index i -> source frame id
        gt = gt_for(pat, man)
        rows = []
        for fr in ann["frames"]:
            sid = ids[fr["frame"]]
            if sid not in gt:
                continue
            p = fr["umpire_signal_probs"]
            raw = max(p, key=p.get) if p else "none"
            rows.append({"src_frame": sid, "truth": gt[sid], "raw": raw,
                         "live": NAME2CLS.get(fr["live_signal"], "none")})
        df = pd.DataFrame(rows)
        r = {"annotated_frames": len(df),
             "frame_acc_raw": float((df.truth == df.raw).mean()),
             "frame_acc_smoothed": float((df.truth == df.live).mean()),
             "per_class_recall_smoothed": {c: float((g.live == c).mean()) for c, g in df.groupby("truth")},
             "gt_counts": df.truth.value_counts().to_dict()}
        # segment-level: ground-truth runs (in source frame ids) vs fired events (pipeline frame idx)
        ev = [(NAME2CLS[e["label"]], ids[e["start_frame"]], ids[min(e["end_frame"], len(ids) - 1)])
              for e in ann["summary"]["events"]]
        seg = defaultdict(lambda: [0, 0])
        tol = 0.5 * fps * 2  # source ids are ~2 apart per pipeline frame
        for lab, s, e in runs(sorted(zip(df.src_frame, df.truth))):
            if lab == "none":
                continue
            seg[lab][1] += 1
            if any(el == lab and es <= e + tol and ee >= s - tol for el, es, ee in ev):
                seg[lab][0] += 1
        r["segment_recall"] = {k: f"{a}/{b}" for k, (a, b) in seg.items()}
        r["false_events"] = sum(1 for el, es, ee in ev
                                if not any(g == el and abs(sf - es) <= tol * 3
                                           for sf, g in zip(df.src_frame, df.truth)))
        r["delivery_outcome"] = ann["summary"]["delivery_outcome"]
        res[name] = r
        print(name, json.dumps({k: v for k, v in r.items() if k != "delivery_outcome"}, indent=1))
    (ROOT / "docs/metrics/sequences.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
