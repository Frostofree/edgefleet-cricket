#!/usr/bin/env python3
"""
End-to-end cricket activity tagging.

  video / frame folder
     -> person detection + ByteTrack (YOLOv8s-pose; it finds umpires that plain
        YOLOv8s missed in 6/10 sampled held-out frames, see REPORT)
     -> per-track role classification (fine-tuned YOLOv8n-cls) with temporal
        smoothing, one-per-frame constraints, and a geometric striker rule
     -> umpire-signal recognition on umpire tracks (YOLOv8n-pose keypoints ->
        trained classifier), smoothed over a sliding window
     -> event / delivery-outcome decision (Wide, Leg Bye, Boundary 4/6, + extras)
     -> annotated MP4, per-frame CSV + JSON

Usage:
  python src/pipeline.py --source clip.mp4 --out outputs/clip
  python src/pipeline.py --source frames_dir/ --fps 10 --out outputs/seq
"""
import argparse
import csv
import json
import subprocess
import sys
from collections import defaultdict, deque
from pathlib import Path

import cv2
import joblib
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent))
from pose_features import feature_vector, hflip  # noqa: E402
from smoothing import SignalSmoother  # noqa: E402
from temporal_features import STEP_S, WIN, motion_only_features, window_features  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
W = ROOT / "weights"

# ---------------------------------------------------------------- display --
ROLE_COLORS = {  # BGR
    "Striker": (0, 140, 255), "Non-Striker": (0, 215, 255), "Umpire": (255, 255, 255),
    "Wicketkeeper": (60, 200, 60), "Bowler": (200, 120, 255), "Other Person": (160, 160, 160),
}
EVENT_NAMES = {"wide": "WIDE", "legbye": "LEG BYE", "four": "BOUNDARY - FOUR",
               "six": "BOUNDARY - SIX", "noball": "NO BALL", "out": "OUT"}
EVENT_COLORS = {"wide": (255, 180, 0), "legbye": (180, 0, 255), "four": (0, 200, 0),
                "six": (0, 120, 0), "noball": (0, 165, 255), "out": (0, 0, 230)}
PRIMARY = {"wide", "legbye", "four", "six"}  # the brief's three scenarios (boundary = 4/6)


_SMOOTH = json.loads((ROOT / "configs" / "smoothing.json").read_text()) \
    if (ROOT / "configs" / "smoothing.json").exists() else {}


class Pipeline:
    def __init__(self, det_w=W / "yolov8s-pose.pt", role_w=W / "role_cls.pt",
                 pose_w=None, sig_w=W / "umpire_signal_v6.joblib",
                 imgsz=960, conf=0.25, role_source="classifier", sig_window_s=_SMOOTH.get("sig_window_s", 0.75),
                 sig_thresh=_SMOOTH.get("sig_thresh", 0.55), sig_min_s=_SMOOTH.get("sig_min_s", 0.33)):
        self.det = YOLO(str(det_w))
        # a role-trained detector (names: batter, bowler, umpire, wicketkeeper, other) also gives roles
        self.role_det = self.det.names[0] != "person"
        self.role_source = role_source
        self.role = YOLO(str(role_w))
        s = joblib.load(sig_w)
        self.sig_classes = list(s["classes"])
        self.sig_bias = np.asarray(s.get("bias", np.zeros(len(self.sig_classes))))
        # v3 bundles are an ensemble of {pose_source, features, clf}; older ones a single clf
        self.members = s["members"] if "members" in s else [
            {"pose_source": s.get("pose_source", "n"), "features": s.get("features", "static"), "clf": s["clf"]}]
        self.pose = {src: YOLO(str(W / f"yolov8{src}-pose.pt"))
                     for src in sorted({mm["pose_source"] for mm in self.members})}
        self.kp_hist = defaultdict(lambda: deque(maxlen=64))  # (track id, source) -> (t, kp, crop width)
        self.imgsz, self.conf = imgsz, conf
        self.role_names = [self.role.names[i] for i in range(len(self.role.names))]
        self.role_ema = {}                      # track id -> smoothed role probs
        self.sig_window_s, self.sig_thresh, self.sig_min_s = sig_window_s, sig_thresh, sig_min_s
        self.smoother = None  # built in run() once the frame rate is known
        self.events = []                        # finalised events
        self.active = None                      # currently displayed event

    # ------------------------------------------------------------ roles --
    def classify_roles(self, frame, boxes):
        crops = []
        for x0, y0, x1, y1 in boxes.astype(int):
            pw, ph = int(0.05 * (x1 - x0)), int(0.05 * (y1 - y0))
            c = frame[max(0, y0 - ph):y1 + ph, max(0, x0 - pw):x1 + pw]
            crops.append(c if c.size else np.zeros((8, 8, 3), np.uint8))
        if not crops:
            return np.zeros((0, len(self.role_names)))
        res = self.role(crops, imgsz=128, verbose=False)
        return np.stack([r.probs.data.cpu().numpy() for r in res])

    def assign_roles(self, ids, boxes, probs):
        """Smooth per track, then enforce: <=2 batters, <=1 keeper, <=2 umpires,
        <=1 bowler. Striker = batter nearest the keeper (else the smaller/farther one)."""
        names = self.role_names
        sm = []
        for tid, p in zip(ids, probs):
            prev = self.role_ema.get(tid)
            q = p if prev is None else 0.85 * prev + 0.15 * p  # track-level smoothing
            self.role_ema[tid] = q
            sm.append(q)
        sm = np.array(sm) if sm else np.zeros((0, len(names)))
        caps = {"batter": 2, "wicketkeeper": 1, "umpire": 2, "bowler": 1, "other": 99}
        used = defaultdict(int)
        out = ["other"] * len(ids)
        conf = [0.0] * len(ids)
        order = sorted(((sm[i, j], i, j) for i in range(len(ids)) for j in range(len(names))), reverse=True)
        done = set()
        for p, i, j in order:
            if i in done:
                continue
            r = names[j]
            if used[r] < caps.get(r, 99):
                used[r] += 1
                out[i], conf[i] = r, float(p)
                done.add(i)
        # striker rule
        bat = [i for i, r in enumerate(out) if r == "batter"]
        keep = [i for i, r in enumerate(out) if r == "wicketkeeper"]
        ctr = lambda i: np.array([(boxes[i, 0] + boxes[i, 2]) / 2, boxes[i, 3]])  # noqa: E731
        hgt = lambda i: boxes[i, 3] - boxes[i, 1]  # noqa: E731
        final = []
        if len(bat) == 2:
            if keep:
                # plain image distance: both batters on the same scale. (v1 divided each
                # batter's distance by his own height, which favoured the batter closest
                # to the camera and swapped striker/non-striker in side-on views.)
                d = [np.linalg.norm(ctr(b) - ctr(keep[0])) for b in bat]
                s = bat[int(np.argmin(d))]
            else:
                s = bat[int(np.argmin([hgt(b) for b in bat]))]
            striker = {s}
        elif len(bat) == 1:
            striker = set(bat)  # a lone visible batter is almost always the one facing
        else:
            striker = set()
        for i, r in enumerate(out):
            if r == "batter":
                final.append("Striker" if i in striker else "Non-Striker")
            else:
                final.append({"umpire": "Umpire", "wicketkeeper": "Wicketkeeper",
                              "bowler": "Bowler", "other": "Other Person"}[r])
        return final, conf

    # ----------------------------------------------------------- signals --
    def _member_proba(self, mm, tid, t):
        hist = list(self.kp_hist[(tid, mm["pose_source"])])
        if mm["features"] == "static":
            seq, ws = [hist[-1][1]], [hist[-1][2]]
        else:
            seq, ws = [], []
            for k in range(WIN - 1, -1, -1):
                target = t - k * STEP_S
                past = [h for h in hist if h[0] <= target + 1e-6] or hist[:1]
                h = min(past, key=lambda h: abs(h[0] - target))
                seq.append(h[1])
                ws.append(h[2])
        fn = {"static": lambda q, w, f: feature_vector(hflip(q[-1], w[-1]) if f else q[-1]),
              "motion": motion_only_features, "temporal": window_features}[mm["features"]]
        X = np.nan_to_num(np.stack([fn(seq, ws, False), fn(seq, ws, True)]))
        return mm["clf"].predict_proba(X).mean(0)          # flip test-time augmentation

    def _signal_proba(self, tid, t):
        p = np.mean([self._member_proba(mm, tid, t) for mm in self.members], 0)
        lp = np.log(p + 1e-9) + self.sig_bias               # CV-tuned class offsets
        e = np.exp(lp - lp.max())
        return e / e.sum()

    def umpire_signal(self, frame, boxes, roles, ids=None, t=0.0):
        """Returns (probability vector over sig_classes, index of umpire used) or (None, None)."""
        best, best_i = None, None
        for i, r in enumerate(roles):
            if r != "Umpire":
                continue
            x0, y0, x1, y1 = boxes[i].astype(int)
            pw, ph = int(0.15 * (x1 - x0)), int(0.08 * (y1 - y0))
            crop = frame[max(0, y0 - ph):y1 + ph, max(0, x0 - pw):x1 + pw]
            if crop.size == 0 or crop.shape[0] < 48:
                continue
            tid = ids[i] if ids is not None else i
            ok = True
            for src, pm in self.pose.items():
                res = pm(crop, imgsz=320, verbose=False)[0]
                if res.keypoints is None or not len(res.boxes):
                    ok = False
                    break
                j = int(res.boxes.conf.argmax())
                kp = np.concatenate([res.keypoints.xy[j].cpu().numpy(),
                                     res.keypoints.conf[j].cpu().numpy()[:, None]], 1)
                if kp[[5, 6], 2].min() < 0.3:  # need shoulders (hips may be off-screen)
                    ok = False
                    break
                self.kp_hist[(tid, src)].append((t, kp, crop.shape[1]))
            if not ok:
                continue
            p = self._signal_proba(tid, t)
            score = 1 - p[self.sig_classes.index("none")]
            if best is None or score > best[0]:
                best, best_i = (score, p), i
        return (best[1], best_i) if best else (None, None)

    def update_events(self, fidx, p):
        """Time-based smoothing (src/smoothing.py, parameters tuned on a validation
        video); an event is open while a signal stays confirmed."""
        cls, c, confirmed = self.smoother.step(p)
        if confirmed:
            if self.active and self.active["label"] == cls and fidx - self.active["end"] <= 15:
                self.active["end"] = fidx
                self.active["confidence"] = max(self.active["confidence"], c)
            else:
                self.active = {"label": cls, "name": EVENT_NAMES[cls], "start": fidx, "end": fidx,
                               "confidence": c}
                self.events.append(self.active)
        return cls, c

    def decide_outcome(self, fps):
        """Clip-level outcome: merge same-label events separated by < 1 s, then score
        each label by sum(duration_s * peak_conf). Short isolated blips lose to a
        sustained, repeated signal. Ties favour the brief's primary scenarios."""
        if not self.events:
            return None
        merged = []
        for e in sorted(self.events, key=lambda e: e["start"]):
            if merged and merged[-1]["label"] == e["label"] and e["start"] - merged[-1]["end"] <= fps:
                merged[-1]["end"] = e["end"]
                merged[-1]["confidence"] = max(merged[-1]["confidence"], e["confidence"])
            else:
                merged.append(dict(e))
        score = defaultdict(float)
        for e in merged:
            score[e["label"]] += (e["end"] - e["start"] + 1) / fps * e["confidence"] * (1.2 if e["label"] in PRIMARY else 1.0)
        best = max(score, key=score.get)
        evs = [e for e in merged if e["label"] == best]
        total = sum(score.values())
        return {"label": best, "name": EVENT_NAMES[best], "start": evs[0]["start"], "end": evs[-1]["end"],
                "confidence": max(e["confidence"] for e in evs),
                "share_of_signal_evidence": score[best] / total if total else 0.0,
                "scores": dict(score)}

    # ----------------------------------------------------------- drawing --
    @staticmethod
    def draw(frame, boxes, ids, roles, rconf, dconf, live, outcome, fidx, fps, running=None):
        h, w = frame.shape[:2]
        s = max(w / 1280, 0.6)
        for b, tid, r, rc, dc in zip(boxes.astype(int), ids, roles, rconf, dconf):
            col = ROLE_COLORS[r]
            cv2.rectangle(frame, (b[0], b[1]), (b[2], b[3]), col, max(2, int(2 * s)))
            txt = f"#{tid} {r} {rc:.2f}"
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * s, 1)
            cv2.rectangle(frame, (b[0], b[1] - th - 6), (b[0] + tw + 4, b[1]), col, -1)
            cv2.putText(frame, txt, (b[0] + 2, b[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * s,
                        (0, 0, 0), 1, cv2.LINE_AA)
        # top banner: live signal reading
        bh = int(44 * s)
        ov = frame.copy()
        cv2.rectangle(ov, (0, 0), (w, bh), (20, 20, 20), -1)
        frame[:] = cv2.addWeighted(ov, 0.65, frame, 0.35, 0)
        live_txt = "Umpire signal: " + (f"{live[0]} ({live[1]:.2f})" if live and live[0] else "-")
        cv2.putText(frame, live_txt, (10, int(29 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * s,
                    (230, 230, 230), max(1, int(1.5 * s)), cv2.LINE_AA)
        cv2.putText(frame, f"frame {fidx}  t={fidx / fps:5.2f}s", (w - int(230 * s), int(29 * s)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55 * s, (180, 180, 180), 1, cv2.LINE_AA)
        rtxt = ("Delivery outcome: " + running["name"] + f" ({running['confidence']:.2f})") if running \
            else "Delivery outcome: -"
        rcol = EVENT_COLORS[running["label"]] if running else (200, 200, 200)
        cv2.putText(frame, rtxt, (int(w * 0.42), int(29 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * s,
                    rcol, max(1, int(2 * s)), cv2.LINE_AA)
        # event box
        if outcome:
            col = EVENT_COLORS[outcome["label"]]
            txt = f"{outcome['name']}  conf {outcome['confidence']:.2f}"
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, 1.1 * s, 2)
            x0, y0 = 10, bh + int(12 * s)
            cv2.rectangle(frame, (x0, y0), (x0 + tw + int(24 * s), y0 + th + int(24 * s)), col, -1)
            cv2.putText(frame, txt, (x0 + int(12 * s), y0 + th + int(12 * s)), cv2.FONT_HERSHEY_DUPLEX,
                        1.1 * s, (255, 255, 255), 2, cv2.LINE_AA)
        # legend
        y = h - int(10 * s)
        x = 10
        for r, col in ROLE_COLORS.items():
            cv2.rectangle(frame, (x, y - int(14 * s)), (x + int(14 * s), y), col, -1)
            cv2.putText(frame, r, (x + int(18 * s), y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * s,
                        (255, 255, 255), 1, cv2.LINE_AA)
            x += int((40 + 9 * len(r)) * s)
        return frame

    # --------------------------------------------------------------- run --
    def run(self, source, out_dir, fps=None, stride=1, max_frames=None):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        src = Path(source)
        if src.is_dir():
            files = sorted([p for p in src.iterdir() if p.suffix.lower() in (".jpg", ".png", ".jpeg")])
            frames_iter = ((i, cv2.imread(str(p))) for i, p in enumerate(files))
            fps = fps or 10
        else:
            cap = cv2.VideoCapture(str(src))
            fps = fps or cap.get(cv2.CAP_PROP_FPS) or 25

            def gen():
                i = 0
                while True:
                    ok, f = cap.read()
                    if not ok:
                        break
                    yield i, f
                    i += 1
            frames_iter = gen()
        out_fps = fps / stride
        self.smoother = SignalSmoother(self.sig_classes, window=max(1, round(self.sig_window_s * out_fps)),
                                       thresh=self.sig_thresh, min_frames=max(1, round(self.sig_min_s * out_fps)),
                                       class_thresh=_SMOOTH.get("class_thresh"))
        tmp = out_dir / "_raw.mp4"
        writer, rows, per_frame = None, [], []
        n = 0
        for fidx, frame in frames_iter:
            if fidx % stride:
                continue
            if max_frames and n >= max_frames:
                break
            n += 1
            # never upscale small frames: it costs recall on 640-px sources (REPORT 4.4)
            sz = min(self.imgsz, int(np.ceil(max(frame.shape[:2]) / 32) * 32))
            r = self.det.track(frame, persist=True, tracker="bytetrack.yaml",
                               classes=None if self.role_det else [0], agnostic_nms=self.role_det,
                               conf=self.conf, imgsz=sz, verbose=False)[0]
            if r.boxes.id is not None:
                boxes = r.boxes.xyxy.cpu().numpy()
                ids = r.boxes.id.int().cpu().tolist()
                dconf = r.boxes.conf.cpu().numpy().tolist()
            else:
                boxes, ids, dconf = np.zeros((0, 4)), [], []
            probs = self.classify_roles(frame, boxes)
            if self.role_det and self.role_source != "classifier" and len(boxes):
                Pd = np.zeros_like(probs)
                for i, (c, cf) in enumerate(zip(r.boxes.cls.int().tolist(), r.boxes.conf.tolist())):
                    Pd[i] = (1 - cf) / (Pd.shape[1] - 1)
                    Pd[i, self.role_names.index(self.det.names[c])] = cf
                probs = Pd if self.role_source == "detector" else 0.5 * (probs + Pd)
            roles, rconf = self.assign_roles(ids, boxes, probs) if ids else ([], [])
            p, ui = self.umpire_signal(frame, boxes, roles, ids, fidx / fps)
            cls, c = self.update_events(fidx, p)
            live = (EVENT_NAMES.get(cls, "no signal") if cls else None, c)
            if cls == "none":
                live = ("no signal", c)
            shown = self.active if self.active and fidx - self.active["end"] <= int(1.0 * fps) else None
            disp = shown
            vis = self.draw(frame.copy(), boxes, ids, roles, rconf, dconf, live, disp, fidx, fps,
                            running=self.decide_outcome(fps))
            if writer is None:
                writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), out_fps,
                                         (vis.shape[1], vis.shape[0]))
            writer.write(vis)
            for b, tid, ro, rc, dc in zip(boxes, ids, roles, rconf, dconf):
                rows.append([fidx, round(fidx / fps, 3), tid, ro, round(rc, 4), round(dc, 4),
                             *[round(float(v), 1) for v in b]])
            per_frame.append({
                "frame": fidx, "time_s": round(fidx / fps, 3),
                "persons": [{"track_id": tid, "role": ro, "role_conf": round(rc, 4),
                             "det_conf": round(dc, 4), "bbox_xyxy": [round(float(v), 1) for v in b]}
                            for b, tid, ro, rc, dc in zip(boxes, ids, roles, rconf, dconf)],
                "umpire_signal_probs": ({k: round(float(v), 4) for k, v in zip(self.sig_classes, p)}
                                        if p is not None else None),
                "live_signal": live[0], "live_conf": round(live[1], 4),
                "active_event": shown["name"] if shown else None,
            })
        writer.release()
        final = out_dir / f"{out_dir.name}.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264",
                        "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", str(final)], check=True)
        tmp.unlink()
        with open(out_dir / "detections.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame", "time_s", "track_id", "role", "role_conf", "det_conf",
                        "x1", "y1", "x2", "y2"])
            w.writerows(rows)
        outcome = self.decide_outcome(fps)
        summary = {
            "source": str(source), "fps": fps, "frames_processed": n,
            "delivery_outcome": ({"label": outcome["name"], "confidence": round(outcome["confidence"], 4),
                                  "share_of_signal_evidence": round(outcome["share_of_signal_evidence"], 3),
                                  "frames": [outcome["start"], outcome["end"]],
                                  "label_scores": {EVENT_NAMES[k]: round(v, 3) for k, v in outcome["scores"].items()}}
                                 if outcome else
                                 {"label": "NO SIGNAL DETECTED", "confidence": None}),
            "events": [{"label": e["name"], "confidence": round(e["confidence"], 4),
                        "start_frame": e["start"], "end_frame": e["end"],
                        "start_s": round(e["start"] / fps, 2), "end_s": round(e["end"] / fps, 2)}
                       for e in self.events],
        }
        (out_dir / "annotations.json").write_text(json.dumps({"summary": summary, "frames": per_frame}),
                                                  encoding="utf-8")
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--det", help="detector weights (default: weights/yolov8s-pose.pt)")
    ap.add_argument("--role-source", default="classifier", choices=["classifier", "detector", "average"])
    ap.add_argument("--sig-thresh", type=float)
    ap.add_argument("--sig-window-s", type=float)
    ap.add_argument("--sig-min-s", type=float)
    a = ap.parse_args()
    kw = {k: v for k, v in (("sig_thresh", a.sig_thresh), ("sig_window_s", a.sig_window_s),
                            ("sig_min_s", a.sig_min_s)) if v is not None}
    if a.det:
        kw["det_w"] = a.det
    s = Pipeline(imgsz=a.imgsz, role_source=a.role_source, **kw).run(a.source, a.out, a.fps, a.stride, a.max_frames)
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
