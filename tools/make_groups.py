#!/usr/bin/env python3
"""
Assign a leakage `group` to every crop in an umpire-signal manifest.

Frames from the same video clip are near-duplicates; if one lands in train and a
neighbour in test, test accuracy is inflated. Group rules, derived by inspecting
file names per source (see docs/data.md):

  rf_project3020_cricket_umpire : 'umpire-me-3_mp4-0149'  -> video 'umpire-me-3'
                                  'umpire2_mp4-0031'      -> video 'umpire2'
                                  'imgD_121' / 'imgE_57'  -> whole sequence (one instructional video each,
                                                             verified by eye: same umpire, same caption)
  rf_umpire_wide_2k5            : 'frame_1234'           -> window of FRAME_WIN frame ids
  SNOW-style names ('sixes_12', 'no_ball_3', ...) appear in kaggle_umpire_signal
  AND rf_umpire_gestures_6brud (both are re-uploads of SNOW) -> group by
  '<class>_<n>' across BOTH sources so the same image cannot straddle splits.
  everything else               : one group per original image (all Roboflow
                                  augmented copies and all boxes share it)
"""
import argparse
import re
import pandas as pd

FRAME_WIN = 150   # ~6 s at 25 fps: covers one umpire signal and its replay
IMG_WIN = 25


def stem(o):
    s = re.sub(r"\.(jpg|jpeg|png)$", "", str(o), flags=re.I)
    s = re.sub(r"\.rf\.[0-9a-f]+$", "", s)
    return re.sub(r"_(jpg|jpeg|png)$", "", s, flags=re.I)


SNOW = re.compile(r"^(no_ball|out|sixes|wide|no_action)_(\d+)$", re.I)


def group_of(source, orig):
    s = stem(orig)
    if source == "rf_project3020_cricket_umpire":
        m = re.match(r"^(umpire-me-\d+|umpire\d+)_mp\d", s)
        if m:
            return f"p3020::vid::{m.group(1)}"
        m = re.match(r"^output_original_frame_(\d+)", s)
        if m:
            return f"p3020::output_original::{int(m.group(1)) // FRAME_WIN}"
        m = re.match(r"^(img[A-Z])_(\d+)$", s)
        if m:
            return f"p3020::{m.group(1)}"  # imgD / imgE are each one source video
    if source == "rf_umpire_wide_2k5":
        m = re.match(r"^frame_(\d+)$", s)
        if m:
            return f"uwide::frames::{int(m.group(1)) // FRAME_WIN}"
    m = re.match(r"^(Leg_Bye|Wide_Ball|No_Ball)-(\d+)-?$", s)
    if m and source == "rf_umpire_gestures_zgrrr":
        return f"zgrrr::{m.group(1).lower()}::{m.group(2)}"
    m = SNOW.match(s)
    if m and source in ("kaggle_umpire_signal", "rf_umpire_gestures_6brud"):
        return f"snow::{m.group(1).lower()}_{int(m.group(2))}"
    return f"{source}::{s}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("--out")
    a = ap.parse_args()
    df = pd.read_csv(a.manifest)
    df["path"] = df.path.str.replace("\\", "/", regex=False)
    df["group"] = [group_of(s, o) for s, o in zip(df.source, df.orig_file)]
    out = a.out or a.manifest
    df.to_csv(out, index=False)
    g = df.groupby("source").group.nunique()
    print("groups per source:\n" + g.to_string())
    print(f"total groups {df.group.nunique()} for {len(df)} crops -> {out}")
