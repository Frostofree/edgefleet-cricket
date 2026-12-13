# Overnight status (written by Claude, 13 Dec, ~02:00 IST)

Deadline: **today, Sun 13 Dec 2026, 23:59**. Submission = public GitHub repo + videos + report.

## Done
- [x] Data: 6 umpire-signal sources + 6 player-role sources downloaded, merged, audited.
      Leakage found and fixed (155 clusters / 3,928 crops crossed splits as downloaded),
      14 label conflicts fixed by eye, test split locked (SHA-256). -> `docs/DATA.md`
- [x] Umpire-signal model v4 (n+m pose ensemble, grouped-CV tuned): test acc 0.66 [0.63, 0.69];
      wide F1 0.94, six 0.95, out 0.78, leg bye 0.58 (precision 1.00, recall 0.41), four 0.17.
- [x] Smoothing tuned on a validation video: held-out instructional video now detects
      7/8 signal segments incl. LEG BYE and FOUR (were 0).
- [x] Pixel (appearance) baseline trained and rejected on validation; caption-shortcut probe done.
- [x] Role classifier (YOLOv8n-cls) on unseen datasets: 0.60 test acc; striker rule 35/35 given roles.
- [x] Full pipeline `src/pipeline.py`: detection + ByteTrack IDs + roles + confidences +
      umpire-signal events + delivery outcome; MP4 overlays + per-frame CSV/JSON.
- [x] 3 processed demos in `outputs/` (wide match clip; two held-out test sequences),
      scored frame-by-frame against ground truth (`docs/metrics/sequences.json`).
- [x] README, technical report (`docs/REPORT.md`), metrics JSON, sample annotations.

## Gaps against the PDF (honest)
1. **Leg-bye demo**: leg bye is now detected in the held-out instructional video
   (`outputs/heldout_signals_imgE`, ~13 s, conf 0.34) but missed in `umpire7`
   (1/3 held-out segments). No *match* clip with a leg bye yet.
2. **Boundary match clip**: the boundary scenario currently comes from the held-out
   instructional sequence (six detected; four missed). Four more Commons match clips
   with fours/sixes exist but Chrome blocked the extra automatic downloads (see below).
3. **GitHub repo**: not created. Publishing a public repo is your call (see below).

## Things only you can do (each takes a minute)
1. **Allow downloads from commons.wikimedia.org in Chrome** (click the blocked-download
   icon in the address bar -> "Always allow"), then tell me, and I will fetch and process:
   `four_hatfield_v2_pull`, `four_bohemians_65_hook`, `four_hatfield_v6_drive`,
   `six_aythorpe_v4` (all CC BY-SA 4.0, Acabashi) + 2 more wide clips.
2. **Create the public GitHub repo** and push this folder:
   ```
   cd edgefleet-cricket
   git init && git add . && git commit -m "Cricket activity tagging"
   git branch -M main
   git remote add origin https://github.com/<you>/edgefleet-cricket.git
   git push -u origin main
   ```
   (weights total ~56 MB, under GitHub's 100 MB per-file limit; no LFS needed.)
3. **Revoke the Roboflow API key** you pasted in chat (Roboflow -> Settings -> API Keys).
4. In Roboflow, check *Projects* for an accidental fork of "Cricket Umpire Action
   Detection" and delete it if present (I cancelled the dialog, but please confirm).

## Where things are
- This repo: `Downloads\cricket_data\edgefleet-cricket-v2\` (use this one; the older
  `edgefleet-cricket\` folder is superseded and can be deleted)
- Raw downloads: `Downloads\cricket_data\raw\`; merged crops: `Downloads\cricket_data\umpire_signals\`
- Processed videos: `outputs\*\*.mp4`
