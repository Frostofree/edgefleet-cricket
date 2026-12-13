"""
Temporal (motion) features for umpire signals.

A boundary-four is a *sweep* of the arm across the body: no single frame
captures it. Here each sample is a causal window of the same umpire's pose at
offsets of OFFSETS source frames (~0.07 s apart at 25-30 fps), ending at the
current frame. Features = the current frame's static pose features, plus
window mean/std of the static features, plus wrist/elbow motion statistics.

Training windows are built from consecutive frames of the same source video
(only frames with exactly one labelled umpire, so identity is unambiguous, and
never across leakage groups). At inference the pipeline keeps a per-track
keypoint history and samples it at the same time offsets.
"""
import re

import numpy as np

from pose_features import (L_EL, L_SH, L_WR, R_EL, R_SH, R_WR, feature_vector,
                           hflip, normalise)

STEP_S = 1 / 14          # spacing between window samples (s)
WIN = 5                  # samples per window (~0.3 s)


def motion_stats(norm_seq):
    """norm_seq: (T,17,3) normalised keypoints (oldest first)."""
    xy = norm_seq[:, :, :2]
    out = []
    for j in (L_WR, R_WR, L_EL, R_EL):
        d = np.diff(xy[:, j], axis=0) if len(xy) > 1 else np.zeros((1, 2))
        out += [np.abs(d[:, 0]).mean(), np.abs(d[:, 1]).mean(),          # mean speed x / y
                np.ptp(xy[:, j, 0]), np.ptp(xy[:, j, 1]),                  # range x / y
                float((np.diff(np.sign(d[:, 0])) != 0).sum()) if len(d) > 1 else 0.0]  # x reversals
    # wrist height relative to shoulder over the window (chest-height sweep for four)
    for w, s in ((L_WR, L_SH), (R_WR, R_SH)):
        rel = xy[:, s, 1] - xy[:, w, 1]
        out += [rel.mean(), rel.std()]
    return np.array(out, np.float32)


def motion_only_features(kp_seq, sizes=None, flip=False):
    """Lean variant: current-frame static features + wrist/elbow motion stats only."""
    seq = [hflip(k, w) if flip else k for k, w in zip(kp_seq, sizes if sizes is not None else [1] * len(kp_seq))]
    norm = np.stack([np.nan_to_num(normalise(k)) for k in seq])
    return np.concatenate([np.nan_to_num(feature_vector(seq[-1])), motion_stats(norm)]).astype(np.float32)


def window_features(kp_seq, sizes=None, flip=False):
    """kp_seq: list/array of (17,3) pixel keypoints, oldest first, last = current."""
    seq = [hflip(k, w) if flip else k for k, w in zip(kp_seq, sizes if sizes is not None else [1] * len(kp_seq))]
    stat = np.stack([np.nan_to_num(feature_vector(k)) for k in seq])
    norm = np.stack([np.nan_to_num(normalise(k)) for k in seq])
    return np.concatenate([stat[-1], stat.mean(0), stat.std(0), motion_stats(norm)]).astype(np.float32)


# ------------------------------------------------------------ training data --
FRAME_PATTERNS = [
    re.compile(r"^(umpire-me-\d+|umpire\d+)_mp\d-(\d+)"),
    re.compile(r"^(img[A-Z])_(\d+)"),
    re.compile(r"^(output_original)_frame_(\d+)"),
    re.compile(r"^(frame)_(\d+)$"),
]
OFFSETS = [-8, -6, -4, -2, 0]   # source-frame offsets (~0.07 s each at 25-30 fps)


def video_and_frame(source, orig):
    s = re.sub(r"\.rf\.[0-9a-f]+\.(jpg|jpeg|png)$", "", str(orig), flags=re.I)
    s = re.sub(r"_(jpg|jpeg|png)$", "", s, flags=re.I)
    for p in FRAME_PATTERNS:
        m = p.match(s)
        if m:
            return f"{source}::{m.group(1)}", int(m.group(2))
    return None, None


def build_windows_linked(manifest, kp, sizes, found, max_ratio=1.35):
    """Returns, for each manifest row, the row indices of its causal window.
    Same video and same leakage group only. Frames may hold several boxes
    (umpire + other people): the same person is linked across frames by the
    most similar crop size (|log w-ratio| + |log h-ratio|), accepted only when
    both ratios are within `max_ratio`. Roboflow augmented copies of a frame
    are collapsed to one representative per (frame, box index)."""
    import collections
    df = manifest.copy()
    vf = [video_and_frame(s, o) for s, o in zip(df.source, df.orig_file)]
    vids = [v for v, _ in vf]
    fids = [f for _, f in vf]
    box = df.path.str.extract(r"__(\d+)\.jpg$")[0].fillna("0").astype(int).values
    by_frame = collections.defaultdict(dict)   # (video, group, fid) -> {box_idx: row}
    for i, (v, f, g) in enumerate(zip(vids, fids, df.group)):
        if v is None or not found[i]:
            continue
        by_frame[(v, g, f)].setdefault(box[i], i)
    frames_of = collections.defaultdict(list)
    for (v, g, f) in by_frame:
        frames_of[(v, g)].append(f)
    windows = []
    for i, (v, f, g) in enumerate(zip(vids, fids, df.group)):
        if v is None or not found[i]:
            windows.append([i])
            continue
        w_i, h_i = sizes[i]
        avail = frames_of[(v, g)]
        win = []
        for off in OFFSETS:
            if off == 0:
                win.append(i)
                continue
            cands = [ff for ff in avail if ff <= f and abs(ff - (f + off)) <= 1]
            pick = None
            if cands:
                ff = min(cands, key=lambda x: abs(x - (f + off)))
                best, bd = None, 1e9
                for j in by_frame[(v, g, ff)].values():
                    rw, rh = sizes[j][0] / max(w_i, 1), sizes[j][1] / max(h_i, 1)
                    if max(rw, 1 / rw) > max_ratio or max(rh, 1 / rh) > max_ratio:
                        continue
                    d = abs(np.log(rw)) + abs(np.log(rh))
                    if d < bd:
                        best, bd = j, d
                pick = best
            win.append(pick)
        filled, last = [], i
        for j in reversed(win):
            last = j if j is not None else last
            filled.append(last)
        windows.append(list(reversed(filled)))
    return windows


def build_windows(manifest, kp, sizes, found, link_multi=False):
    """Default (used for the final v4 model): single-umpire frames only.
    link_multi=True: also link multi-person frames by crop size (v5; rejected by
    grouped CV, OOF macro-F1 0.741 vs 0.751)."""
    if link_multi:
        return build_windows_linked(manifest, kp, sizes, found)
    df = manifest.copy()
    vf = [video_and_frame(s, o) for s, o in zip(df.source, df.orig_file)]
    df["video"] = [v for v, _ in vf]
    df["fid"] = [f for _, f in vf]
    boxes_per_frame = df.groupby(["video", "fid", "orig_file"]).size().reset_index(name="n")
    single = set(zip(boxes_per_frame.video, boxes_per_frame.fid, boxes_per_frame.orig_file,
                     boxes_per_frame.n))
    rep = {}
    for i, (v, f, o, g) in enumerate(zip(df.video, df.fid, df.orig_file, df.group)):
        if v is None or not found[i]:
            continue
        if (v, f, o, 1) not in single:
            continue
        rep.setdefault((v, g, f), i)
    windows = []
    for i, (v, f, g) in enumerate(zip(df.video, df.fid, df.group)):
        if v is None or (v, g, f) not in rep:
            windows.append([i])
            continue
        w = []
        for off in OFFSETS:
            cands = [(abs(df_f - (f + off)), j) for (vv, gg, df_f), j in rep.items()
                     if vv == v and gg == g and abs(df_f - (f + off)) <= 1 and df_f <= f] if off else [(0, i)]
            w.append(min(cands)[1] if cands else None)
        filled, last = [], i
        for j in reversed(w):
            last = j if j is not None else last
            filled.append(last)
        windows.append(list(reversed(filled)))
    return windows
