#!/usr/bin/env python3
"""
dataset_audit.py — leakage-proof splits, label audit and test-set locking.

Works on any manifest.csv with columns:  path, label  (+ optional: split,
source, orig_file, group). `path` is relative to --root and may be an image
or a video clip (videos are hashed on their middle frame).

  group  = the unit that must never be split across train/val/test.
           For delivery clips: the MATCH id. For Roboflow crops it is derived
           automatically (all augmented copies + all boxes of one source image).

Subcommands
-----------
audit   : near-duplicate detection (pHash), cross-split leakage check,
          class balance, test-set statistical power, crop size and pose
          coverage, per-class contact sheets for visual label checking.
          Writes AUDIT/report.md + report.json + label_review.csv.
resplit : group-aware stratified re-split (duplicate clusters and groups
          never straddle splits). Writes manifest_split.csv.
lock    : freeze the test set: sha256 of every test file -> test_lock.json.
verify  : fail loudly if any locked test file changed, vanished, or now
          also appears (as a near-duplicate) in train/val.

Typical flow
------------
python dataset_audit.py audit   --root data/umpire_signals --manifest data/umpire_signals/manifest.csv
python dataset_audit.py resplit --root data/umpire_signals --manifest data/umpire_signals/manifest.csv --test-sources snow
python dataset_audit.py audit   --root data/umpire_signals --manifest data/umpire_signals/manifest_split.csv
python dataset_audit.py lock    --root data/umpire_signals --manifest data/umpire_signals/manifest_split.csv
# ... before every evaluation:
python dataset_audit.py verify  --root data/umpire_signals --manifest data/umpire_signals/manifest_split.csv
"""
import argparse
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VID_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
SPLITS = ("train", "val", "test")


# ------------------------------------------------------------ loading ----
def load_manifest(root: Path, manifest: Path) -> pd.DataFrame:
    df = pd.read_csv(manifest)
    for c in ("path", "label"):
        if c not in df.columns:
            sys.exit(f"manifest needs column '{c}'")
    if "source" not in df.columns:
        df["source"] = "unknown"
    if "orig_file" not in df.columns:
        df["orig_file"] = df["path"].map(lambda p: Path(p).name)
    if "group" not in df.columns or df["group"].isna().all():
        df["group"] = [derive_group(s, o) for s, o in zip(df.source, df.orig_file)]
    df["group"] = df["group"].astype(str)
    missing = [p for p in df.path if not (root / p).exists()]
    if missing:
        print(f"[ERROR] {len(missing)} files in manifest do not exist, e.g. {missing[:3]}")
        df = df[~df.path.isin(missing)].reset_index(drop=True)
    return df


def derive_group(source, orig_file):
    """Roboflow names augmented copies 'x_jpg.rf.<hash>.jpg' -> group on 'x'."""
    stem = Path(str(orig_file)).stem
    stem = re.sub(r"_(jpg|jpeg|png|bmp|webp)\.rf\.[0-9a-fA-F]+$", "", stem)
    stem = re.sub(r"\.rf\.[0-9a-fA-F]+$", "", stem)
    return f"{source}::{stem}"


def read_image(p: Path):
    if p.suffix.lower() in VID_EXT:
        import cv2
        cap = cv2.VideoCapture(str(p))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        cap.set(cv2.CAP_PROP_POS_FRAMES, n // 2)
        ok, fr = cap.read()
        cap.release()
        if not ok:
            return None
        return Image.fromarray(fr[:, :, ::-1])
    try:
        return Image.open(p).convert("RGB")
    except Exception:
        return None


# ------------------------------------------------------- near-dupes ----
def phash64(img: Image.Image) -> int:
    """DCT perceptual hash (same idea as imagehash.phash), no extra deps."""
    from scipy.fft import dct
    a = np.asarray(img.convert("L").resize((32, 32), Image.BILINEAR), np.float32)
    d = dct(dct(a, axis=0, norm="ortho"), axis=1, norm="ortho")[:8, :8]
    bits = (d > np.median(d[1:].ravel() if d.size > 1 else d)).ravel()
    return int("".join("1" if b else "0" for b in bits), 2)


def hash_all(root, df):
    hs, sizes = [], []
    for p in df.path:
        im = read_image(root / p)
        if im is None:
            hs.append(-1); sizes.append((0, 0)); continue
        hs.append(phash64(im)); sizes.append(im.size)
    df = df.copy()
    df["phash"] = hs
    df["w"] = [s[0] for s in sizes]
    df["h"] = [s[1] for s in sizes]
    return df


def popcount64(x: np.ndarray) -> np.ndarray:
    return np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(1)


def near_dup_pairs(hashes, thr, chunk=2048):
    h = np.array([x if x >= 0 else 0 for x in hashes], dtype=np.uint64)
    valid = np.array([x >= 0 for x in hashes])
    pairs = []
    n = len(h)
    for i0 in range(0, n, chunk):
        a = h[i0:i0 + chunk]
        for j0 in range(i0, n, chunk):
            b = h[j0:j0 + chunk]
            x = (a[:, None] ^ b[None, :]).ravel()
            d = popcount64(x).reshape(len(a), len(b))
            ii, jj = np.nonzero(d <= thr)
            for i, j in zip(ii + i0, jj + j0):
                if i < j and valid[i] and valid[j]:
                    pairs.append((int(i), int(j), int(d[i - i0, j - j0])))
    return pairs


class DSU:
    def __init__(self, n): self.p = list(range(n))
    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x
    def union(self, a, b): self.p[self.find(a)] = self.find(b)


def clusters(df, pairs):
    """Merge explicit groups and near-dup pairs into leakage clusters."""
    dsu = DSU(len(df))
    first = {}
    for i, g in enumerate(df.group):
        if g in first: dsu.union(i, first[g])
        else: first[g] = i
    for i, j, _ in pairs:
        dsu.union(i, j)
    return np.array([dsu.find(i) for i in range(len(df))])


# ---------------------------------------------------------- resplit ----
def stratified_group_split(df, ratios, seed, test_sources=(), test_groups=()):
    rng = random.Random(seed)
    labels = sorted(df.label.unique())
    cl = df["cluster"].values
    forced_test = set(cl[df.source.isin(test_sources).values]) | \
                  set(cl[df.group.isin(test_groups).values])
    target = {s: {l: ratios[k] * (df.label == l).sum() for l in labels}
              for k, s in enumerate(SPLITS)}
    have = {s: Counter() for s in SPLITS}
    assign = {}
    for c in forced_test:
        assign[c] = "test"
        have["test"].update(df.label[cl == c])
    rest = [c for c in pd.unique(cl) if c not in assign]
    rng.shuffle(rest)
    rest.sort(key=lambda c: -(cl == c).sum())  # big clusters first
    for c in rest:
        cnt = Counter(df.label[cl == c])
        def deficit(s):
            return sum(max(target[s][l] - have[s][l], 0) * n for l, n in cnt.items()) \
                   / (sum(target[s].values()) + 1e-9)
        s = max(SPLITS, key=deficit)
        if deficit(s) <= 0:
            s = "train"
        assign[c] = s
        have[s].update(cnt)
    out = df.copy()
    out["split"] = [assign[c] for c in cl]
    return out


# ------------------------------------------------------------ audit ----
def wilson_halfwidth(p, n, z=1.96):
    if n == 0:
        return float("nan")
    den = 1 + z * z / n
    return z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den


def contact_sheet(root, df, out_png, thumb=112, cols=12, max_n=96):
    sub = df.sample(min(len(df), max_n), random_state=0) if len(df) > max_n else df
    rows = math.ceil(len(sub) / cols)
    sheet = Image.new("RGB", (cols * thumb, max(rows, 1) * thumb), (30, 30, 30))
    for k, p in enumerate(sub.path):
        im = read_image(root / p)
        if im is None:
            continue
        im.thumbnail((thumb, thumb))
        sheet.paste(im, ((k % cols) * thumb, (k // cols) * thumb))
    sheet.save(out_png, quality=85)


def audit(args):
    root = Path(args.root)
    out = Path(args.out or root / "AUDIT")
    out.mkdir(parents=True, exist_ok=True)
    df = hash_all(root, load_manifest(root, Path(args.manifest)))
    pairs = near_dup_pairs(df.phash.tolist(), args.dup_thr)
    df["cluster"] = clusters(df, pairs)
    has_split = "split" in df.columns and df.split.notna().all()
    R = {"n_items": len(df), "unreadable": int((df.phash < 0).sum())}
    md = [f"# Dataset audit — {Path(args.manifest).name}", ""]
    status = "PASS"

    # 1. leakage
    if has_split:
        per_cl = df.groupby("cluster").split.nunique()
        bad = per_cl[per_cl > 1].index
        leak = df[df.cluster.isin(bad)]
        R["leaking_clusters"] = int(len(bad))
        R["leaking_items"] = int(len(leak))
        leak.sort_values("cluster")[["cluster", "path", "split", "label", "source", "group"]] \
            .to_csv(out / "leakage.csv", index=False)
        if len(bad):
            status = "FAIL"
        md += ["## 1. Leakage across splits",
               f"**{len(bad)} clusters / {len(leak)} items appear in more than one split** "
               f"(same group or pHash distance ≤ {args.dup_thr}). See leakage.csv."
               if len(bad) else "No group or near-duplicate crosses a split boundary. ✅", ""]

    # 2. duplicates + label conflicts
    lab_conf = [(i, j, d) for i, j, d in pairs if df.label[i] != df.label[j]]
    R["near_dup_pairs"] = len(pairs)
    R["near_dup_label_conflicts"] = len(lab_conf)
    pd.DataFrame([{"a": df.path[i], "label_a": df.label[i], "b": df.path[j],
                   "label_b": df.label[j], "hamming": d} for i, j, d in lab_conf]) \
        .to_csv(out / "label_conflicts.csv", index=False)
    cross_src = sum(df.source[i] != df.source[j] for i, j, _ in pairs)
    md += ["## 2. Near-duplicates",
           f"- {len(pairs)} near-duplicate pairs, {cross_src} of them across different sources "
           f"(datasets scraped from the same YouTube matches).",
           f"- **{len(lab_conf)} pairs look the same but carry different labels** "
           f"-> label_conflicts.csv (fix these first).", ""]
    if lab_conf:
        status = "FAIL" if status == "FAIL" else "WARN"

    # 3. class balance
    tab = pd.crosstab(df.label, df.split if has_split else pd.Series(["all"] * len(df)))
    R["class_counts"] = tab.to_dict()
    counts = df.label.value_counts()
    R["imbalance_ratio"] = float(counts.max() / max(counts.min(), 1))
    md += ["## 3. Class balance", tab.to_markdown(), "",
           f"Imbalance ratio (max/min): **{R['imbalance_ratio']:.1f}** — "
           + ("use class weights / balanced sampling." if R["imbalance_ratio"] > 3 else "ok."), ""]
    md += ["Per source:", pd.crosstab(df.label, df.source).to_markdown(), ""]

    # 4. test power
    if has_split:
        md += ["## 4. Is the test set big enough?",
               "95% CI half-width on per-class recall if true recall ≈ 0.8:", "",
               "| class | n_test | ± |", "|---|---|---|"]
        R["test_power"] = {}
        for l in sorted(df.label.unique()):
            n = int(((df.split == "test") & (df.label == l)).sum())
            hw = wilson_halfwidth(0.8, n)
            R["test_power"][l] = {"n": n, "halfwidth": hw}
            flag = " ⚠️ too few" if n < 20 else ""
            md.append(f"| {l} | {n} | {hw:.2f}{flag} |")
            if n < 10:
                status = "FAIL" if status == "FAIL" else "WARN"
        md += ["", "With fewer than 20 test items a class's recall is only known to ±0.17 or worse; "
               "report CIs, not bare numbers.", ""]

    # 5. sizes
    small = df[(df.w < args.min_side) | (df.h < args.min_side)]
    R["small_items"] = int(len(small))
    md += ["## 5. Crop / frame size",
           df.groupby("label")[["w", "h"]].median().astype(int).to_markdown(), "",
           f"{len(small)} items smaller than {args.min_side}px on a side "
           f"(pose models fail on these) -> small_items.csv", ""]
    small[["path", "label", "w", "h"]].to_csv(out / "small_items.csv", index=False)

    # 6. pose coverage
    kp_file = root / "keypoints.npz"
    if kp_file.exists():
        z = np.load(kp_file, allow_pickle=True)
        kp = pd.DataFrame({"path": z["path"], "found": z["found"],
                           "lowerbody": (z["kp"][:, [11, 12, 13, 14], 2] > 0.3).all(1)})
        m = df.merge(kp, on="path", how="left")
        cov = m.groupby("label")[["found", "lowerbody"]].mean().round(2)
        R["pose_coverage"] = cov.to_dict()
        md += ["## 6. Pose coverage",
               "Share of crops where a person was found, and where hips+knees are visible "
               "(needed for the leg-bye rule):", cov.to_markdown(), ""]

    # 7. visual review
    sheets = out / "sheets"; sheets.mkdir(exist_ok=True)
    for (l, s), g in df.groupby(["label", df.split if has_split else df.label]):
        contact_sheet(root, g, sheets / f"{l}__{s}.jpg")
    rev = df[["path", "label", "source"] + (["split"] if has_split else [])].copy()
    rev["verified_label"] = ""; rev["note"] = ""
    order = (rev.split == "test") if has_split else pd.Series(False, index=rev.index)
    rev.iloc[np.argsort(~order.values, kind="stable")] \
        .to_csv(out / "label_review.csv", index=False)
    md += ["## 7. Manual label check",
           "Look at every contact sheet in sheets/. Then fill `verified_label` in "
           "label_review.csv for **every test row** (test rows are listed first). "
           "Report label noise = share of test rows you changed.", ""]

    R["status"] = status
    md.insert(1, f"**Status: {status}**\n")
    (out / "report.md").write_text("\n".join(md), encoding="utf-8")
    (out / "report.json").write_text(json.dumps(R, indent=2, default=str), encoding="utf-8")
    df.drop(columns=["cluster"]).to_csv(out / "manifest_hashed.csv", index=False)
    print(f"Status: {status}")
    print(f"-> {out/'report.md'}")
    return 0 if status != "FAIL" else 2


def resplit(args):
    root = Path(args.root)
    df = hash_all(root, load_manifest(root, Path(args.manifest)))
    df["cluster"] = clusters(df, near_dup_pairs(df.phash.tolist(), args.dup_thr))
    r = [float(x) for x in args.ratios.split(",")]
    df = stratified_group_split(df, [x / sum(r) for x in r], args.seed,
                                args.test_sources, args.test_groups)
    dst = Path(args.manifest).with_name("manifest_split.csv")
    df.drop(columns=["cluster", "phash", "w", "h"]).to_csv(dst, index=False)
    print(pd.crosstab(df.label, df.split).to_string())
    print(f"-> {dst}  (files are NOT moved; trainers should read the manifest)")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def lock(args):
    root = Path(args.root)
    df = load_manifest(root, Path(args.manifest))
    t = df[df.split == "test"]
    L = {"manifest": str(args.manifest), "n": len(t),
         "files": {p: {"sha256": sha256(root / p), "label": l} for p, l in zip(t.path, t.label)}}
    dst = Path(args.manifest).with_name("test_lock.json")
    dst.write_text(json.dumps(L, indent=1), encoding="utf-8")
    print(f"locked {len(t)} test items -> {dst}. Commit this file to git.")


def verify(args):
    root = Path(args.root)
    lock_path = Path(args.lock) if getattr(args, "lock", None) else Path(args.manifest).with_name("test_lock.json")
    lk = json.loads(lock_path.read_text(encoding="utf-8"))
    df = hash_all(root, load_manifest(root, Path(args.manifest)))
    errs = []
    cur_test = set(df.path[df.split == "test"])
    for p, v in lk["files"].items():
        if not (root / p).exists(): errs.append(f"missing: {p}")
        elif sha256(root / p) != v["sha256"]: errs.append(f"modified: {p}")
        if p not in cur_test: errs.append(f"no longer in test split: {p}")
        lab = df.label[df.path == p]
        if len(lab) and lab.iloc[0] != v["label"]: errs.append(f"label changed: {p}")
    extra = cur_test - set(lk["files"])
    errs += [f"new item in test (not locked): {p}" for p in extra]
    pairs = near_dup_pairs(df.phash.tolist(), args.dup_thr)
    is_test = (df.split == "test").values
    for i, j, d in pairs:
        if is_test[i] != is_test[j]:
            errs.append(f"test/train near-dup (d={d}): {df.path[i]} <-> {df.path[j]}")
    if errs:
        print(f"VERIFY FAILED ({len(errs)} problems):"); print("\n".join(errs[:50])); sys.exit(2)
    print(f"VERIFY OK: {lk['n']} locked test items unchanged, no train/val near-duplicates.")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("audit", "resplit", "lock", "verify"):
        s = sub.add_parser(name)
        s.add_argument("--root", required=True)
        s.add_argument("--manifest", required=True)
        s.add_argument("--dup-thr", type=int, default=6, help="pHash Hamming distance for near-dups")
        if name == "verify":
            s.add_argument("--lock", help="test_lock.json (default: next to the manifest)")
        if name == "audit":
            s.add_argument("--out"); s.add_argument("--min-side", type=int, default=64)
        if name == "resplit":
            s.add_argument("--ratios", default="70,15,15")
            s.add_argument("--seed", type=int, default=0)
            s.add_argument("--test-sources", nargs="*", default=[],
                           help="whole sources forced into test (cross-source generalisation)")
            s.add_argument("--test-groups", nargs="*", default=[],
                           help="groups (e.g. match ids) forced into test")
    a = ap.parse_args()
    sys.exit({"audit": audit, "resplit": resplit, "lock": lock, "verify": verify}[a.cmd](a) or 0)


if __name__ == "__main__":
    main()
