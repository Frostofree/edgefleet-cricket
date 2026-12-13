#!/usr/bin/env python3
"""
fetch_datasets.py — download every usable public cricket source in one go,
and write DATA_SOURCES.md (the dataset acknowledgement the brief requires).

Runs on Windows / Linux / macOS. Needs:
  pip install roboflow kaggle gdown requests
  set ROBOFLOW_API_KEY=...   (free account: app.roboflow.com -> Settings -> API)
  Kaggle: put kaggle.json in %USERPROFILE%\\.kaggle\\ (or ~/.kaggle/)

Usage:
  python fetch_datasets.py --out data/raw                # everything
  python fetch_datasets.py --out data/raw --only umpire  # one group
  python fetch_datasets.py --out data/raw --list         # just show the registry

Sources without credentials are skipped with a message; re-run any time,
finished downloads are not re-fetched.
"""
import argparse
import json
import os
import subprocess
import sys
import zipfile
from datetime import date
from pathlib import Path

# ---------------------------------------------------------------- registry --
# group: umpire (signal classifier), players (role detector), delivery (outcome labels)
R = [
    # ---- umpire signals (Roboflow, CC BY 4.0 unless noted) ----
    dict(id="rf_umpire_gestures_zgrrr", group="umpire", kind="roboflow",
         ref="umpire/umpire_gestures-zgrrr", classes="DRS, LegBye, NoBall, WideBall",
         note="145 imgs; key LegBye source"),
    dict(id="rf_umpire_gestures_6brud", group="umpire", kind="roboflow",
         ref="umpire/umpire_gestures-6brud", classes="No_Action, No_Ball, Out, Six, ...",
         note="same author as zgrrr -> expect overlap, audit will dedupe"),
    dict(id="rf_prabu_umpire_action", group="umpire", kind="roboflow",
         ref="prabu/cricket-umpire-action-detection", classes="No_Action, No_Ball, Out, Six, Wide",
         note="79 imgs"),
    dict(id="rf_cricket_events", group="umpire", kind="roboflow",
         ref="cricket-glheg/cricket_events", classes="bold, four, out, previous, six, wicket, wide",
         note="check by eye: may be scoreboard graphics, not umpires"),
    dict(id="rf_out_frera", group="umpire", kind="roboflow",
         ref="indivisual-cqn5s/out-frera", classes="out, umpire out, umpire six, umpire_no_action"),
    dict(id="rf_umpire_actions_six", group="umpire", kind="roboflow",
         ref="indivisual-cqn5s/umpire_actions_six", classes="six"),
    dict(id="rf_hand_sign", group="umpire", kind="roboflow",
         ref="umpire/hand-sign-recogniton", classes="No_Action, No_Ball, Out, Six"),
    # slugs not confirmed yet -> open the search URL, copy "workspace/project" into ref
    dict(id="rf_project3020_cricket_umpire", group="umpire", kind="roboflow", ref="project3020/cricket-umpire",
         classes="4, 6, bye, dead-ball, idle, leg-bye, no ball, out, wide, ... (KEYPOINTS)",
         note="1.17k imgs, keypoint task - best LegBye/Four source. Find slug: "
              "https://universe.roboflow.com/search?q=class%3Aleg-bye"),
    dict(id="rf_umpire_wide_2k5", group="umpire", kind="roboflow", ref="dil-project/umpire-wide",
         classes="four, no_action, out, six, umpire, wide", note="2.5k imgs. Find slug: "
              "https://universe.roboflow.com/search?q=class%3Aumpire"),
    # ---- umpire signals (other hosts) ----
    dict(id="kaggle_umpire_signal", group="umpire", kind="kaggle",
         ref="sudarshan24byte/cricket-umpire-signal-dataset", classes="noball, out, six, wide",
         note="folder-per-class images with train/validate/test"),
    dict(id="snow", group="umpire", kind="gdrive_folder",
         ref="https://drive.google.com/drive/folders/1ljDIz69mJqDzBlUxABP0c34NgdynzWPX",
         classes="no_ball, out, sixes, wide, no_action (+ umpire/non_umpire)",
         note="Ravi et al. 2018 (SNOW), cite the paper"),
    dict(id="ieee_umpire_hand_sign", group="umpire", kind="manual",
         ref="https://ieee-dataport.org/node/9766", classes="1500 umpire hand-sign images",
         note="needs free IEEE account; download zip into this folder by hand"),
    dict(id="cuavd", group="umpire", kind="manual", ref="https://www.ije.ir/article_182364.html",
         classes="9 classes incl. LegBye, Four, Six, WideBall (VIDEO, 1179 clips)",
         note="email authors"),
    dict(id="snwolf", group="umpire", kind="manual",
         ref="https://thesai.org/Publications/ViewPaper?Volume=13&Issue=6&Code=IJACSA&SerialNo=44",
         classes="SIX, NO BALL, WIDE, OUT, LEG BYE, FOUR", note="email authors"),
    # ---- player roles ----
    dict(id="rf_striker_nonstriker", group="players", kind="roboflow",
         ref="cricketdataset/cricket-dataset-p4fjj",
         classes="batsman-striker, batsman-non-striker, bowler, umpire, wicket-keeper, stumps, pitch"),
    dict(id="rf_richa_players", group="players", kind="roboflow",
         ref="richa/cricket_player_detection-uvr6z", classes="Batsman, Bowler, Umpire, Wicketkeeper",
         note="667 imgs"),
    dict(id="rf_cardiff_batsman", group="players", kind="roboflow",
         ref="cardiff-university-moxse/batsman",
         classes="Batsman, Non-striker, Bowler, Umpire, Wicket-keeper, Ball, Stumps, ..."),
    dict(id="rf_ronith_cricket_work", group="players", kind="roboflow",
         ref="ronith/cricket-work", classes="batsman, non striker, umpire, wicket keeper, fielder, ..."),
    dict(id="rf_neel_players", group="players", kind="roboflow",
         ref="neel-ckwq4/cricket-players-mugu4", classes="Batsman, Bowler, Umpire, Wicket Keeper, players"),
    dict(id="rf_admin_players", group="players", kind="roboflow",
         ref="admin-xy1st/cricket_players_detection",
         classes="Batsman, Bowler, Umpire, players, wicketkeeper"),
    # ---- delivery outcome ----
    dict(id="cricsheet_all_json", group="delivery", kind="url",
         ref="https://cricsheet.org/downloads/all_json.zip",
         classes="ball-by-ball: runs, extras {wides, legbyes, byes, noballs}, wickets",
         note="label source for delivery clips (ODbL). Align to broadcast video by over.ball"),
    dict(id="cricketec", group="delivery", kind="git", ref="https://github.com/dusky04/yes-yes",
         classes="clips: six, four, wicket, catch (+10 strokes)",
         note="clips are on Google Drive - link in the repo README"),
    dict(id="lcric", group="delivery", kind="git",
         ref="https://github.com/asap-submission/lcric-downloader",
         classes="per-delivery runs / wide / wicket, ~1000 h", note="YouTube-based, slow; partial is fine"),
]


# ---------------------------------------------------------------- fetchers --
def done(d: Path):
    return (d / ".done").exists()


def mark(d: Path, info):
    (d / ".done").write_text(json.dumps(info))


def fetch_roboflow(s, d):
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        return "skip: ROBOFLOW_API_KEY not set"
    from roboflow import Roboflow
    ws, proj = s["ref"].split("/")
    p = Roboflow(api_key=key).workspace(ws).project(proj)
    vs = p.versions()
    if not vs:
        return "skip: project has no generated versions"
    v = max(vs, key=lambda v: int(str(v.version).split("/")[-1]))
    v.download("yolov8", location=str(d), overwrite=True)
    return f"ok: version {v.version}, task {getattr(p, 'type', '?')}"


def fetch_kaggle(s, d):
    try:
        subprocess.run(["kaggle", "datasets", "download", "-d", s["ref"], "-p", str(d), "--unzip"],
                       check=True)
        return "ok"
    except FileNotFoundError:
        return "skip: kaggle CLI not installed"
    except subprocess.CalledProcessError as e:
        return f"skip: kaggle failed ({e}); is kaggle.json set up?"


def fetch_gdrive_folder(s, d):
    import gdown
    gdown.download_folder(s["ref"], output=str(d), quiet=False, remaining_ok=True)
    return "ok"


def fetch_url(s, d):
    import requests
    fn = d / s["ref"].rsplit("/", 1)[-1]
    with requests.get(s["ref"], stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(fn, "wb") as f:
            for c in r.iter_content(1 << 20):
                f.write(c)
    if fn.suffix == ".zip":
        zipfile.ZipFile(fn).extractall(d)
    return "ok"


def fetch_git(s, d):
    subprocess.run(["git", "clone", "--depth", "1", s["ref"], str(d / "repo")], check=True)
    return "ok: cloned - follow the README inside for the data itself"


FETCH = dict(roboflow=fetch_roboflow, kaggle=fetch_kaggle, gdrive_folder=fetch_gdrive_folder,
             url=fetch_url, git=fetch_git)


def write_sources_md(out: Path, status):
    lines = ["# Data sources", "",
             f"Downloaded with `fetch_datasets.py` on {date.today()}. "
             "Roboflow Universe datasets are CC BY 4.0 unless the project page says otherwise.", "",
             "| id | group | source | classes used | status | notes |", "|---|---|---|---|---|---|"]
    for s in R:
        src = s["ref"] or "(slug TBD)"
        if s["kind"] == "roboflow" and s["ref"]:
            src = f"https://universe.roboflow.com/{s['ref']}"
        lines.append(f"| {s['id']} | {s['group']} | {src} | {s['classes']} | "
                     f"{status.get(s['id'], 'not run')} | {s.get('note', '')} |")
    (out / "DATA_SOURCES.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/raw"))
    ap.add_argument("--only", choices=["umpire", "players", "delivery"])
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()

    sel = [s for s in R if (not a.only or s["group"] == a.only) and (not a.ids or s["id"] in a.ids)]
    if a.list:
        for s in sel:
            print(f"{s['group']:<9}{s['kind']:<14}{s['id']:<32}{s['ref']}")
        return
    a.out.mkdir(parents=True, exist_ok=True)
    status_file = a.out / "fetch_status.json"
    status = json.loads(status_file.read_text()) if status_file.exists() else {}

    for s in sel:
        d = a.out / s["group"] / s["id"]
        d.mkdir(parents=True, exist_ok=True)
        if done(d):
            print(f"[=] {s['id']}: already done"); continue
        if s["kind"] == "manual" or not s["ref"]:
            msg = f"manual: {s.get('note', '')} -> put files in {d}"
            print(f"[!] {s['id']}: {msg}")
            status[s["id"]] = "manual"; continue
        print(f"[>] {s['id']} ({s['kind']}) {s['ref']}")
        try:
            msg = FETCH[s["kind"]](s, d)
        except Exception as e:
            msg = f"error: {type(e).__name__}: {e}"
        print(f"    {msg}")
        status[s["id"]] = msg.split(":")[0]
        if msg.startswith("ok"):
            mark(d, {"ref": s["ref"], "msg": msg, "date": str(date.today())})

    status_file.write_text(json.dumps(status, indent=1))
    write_sources_md(a.out, status)
    ok = sum(v == "ok" for v in status.values())
    print(f"\n{ok}/{len(sel)} fetched. Summary + acknowledgements -> {a.out/'DATA_SOURCES.md'}")


if __name__ == "__main__":
    sys.exit(main())
