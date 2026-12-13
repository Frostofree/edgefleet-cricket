"""
Pose features for umpire-signal classification.

COCO-17 keypoints (from YOLOv8-pose) on an umpire crop are turned into a
translation/scale-invariant feature vector: coordinates relative to the hip
centre, divided by torso length, plus a few hand-crafted geometric cues that
match the signals in the Laws of Cricket:

  wide    : both arms horizontal (wrists level with shoulders, far apart)
  six     : both arms straight up (wrists well above head)
  out     : one arm up, index finger (wrist above head, other arm down)
  four    : one arm swept across the body at shoulder height
  legbye  : one knee raised, hand touching it
  noball  : one arm horizontal (the other down)

Pixels are never used, so burned-in captions ("Leg bye", "Boundary 6") cannot
be exploited by this branch.
"""
import numpy as np

NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 0, 5, 6, 7, 8, 9, 10
L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN = 11, 12, 13, 14, 15, 16
N_KP = 17


def normalise(kp: np.ndarray):
    """kp: (17,3) x,y,conf in pixels. Returns (17,3) centred on the shoulder midpoint
    and scaled by torso length when the hips are visible, else by 1.6 x shoulder
    width. Shoulder anchoring keeps waist-up broadcast close-ups (hips hidden
    behind the score bar) usable; v1 anchored on the hips and failed on them."""
    xy, c = kp[:, :2].astype(np.float32), kp[:, 2:3].astype(np.float32)
    sh = xy[[L_SH, R_SH]].mean(0)
    hips_ok = min(kp[L_HIP, 2], kp[R_HIP, 2]) >= 0.3
    if hips_ok:
        scale = np.linalg.norm(sh - xy[[L_HIP, R_HIP]].mean(0))
    else:
        scale = 1.6 * np.linalg.norm(xy[L_SH] - xy[R_SH])
    if not np.isfinite(scale) or scale < 1e-3:
        scale = max(np.ptp(xy[:, 1]), 1.0) / 3
    n = np.concatenate([(xy - sh) / scale, c], 1)
    # hidden joints carry no position information: zero them (conf column keeps the flag)
    n[c[:, 0] < 0.2, :2] = 0.0
    return n


def _angle(a, b):
    v = b - a
    return np.arctan2(-v[1], v[0])  # image y grows downward -> flip


def geometric(n: np.ndarray):
    """n: normalised (17,3). Hand-crafted cues, all torso-relative."""
    xy = n[:, :2]
    f = []
    for sh, el, wr in ((L_SH, L_EL, L_WR), (R_SH, R_EL, R_WR)):
        f += [np.sin(_angle(xy[sh], xy[wr])), np.cos(_angle(xy[sh], xy[wr])),  # arm direction
              xy[sh, 1] - xy[wr, 1],                                         # wrist above shoulder
              abs(xy[wr, 0] - xy[sh, 0]),                                    # horizontal reach
              np.linalg.norm(xy[wr] - xy[sh])]                               # extension
    f += [abs(xy[L_WR, 0] - xy[R_WR, 0]),                    # wrist spread (wide)
          xy[NOSE, 1] - min(xy[L_WR, 1], xy[R_WR, 1]),       # highest wrist above nose (six/out)
          xy[L_KN, 1] - xy[R_KN, 1],                          # knee height difference (leg bye)
          min(np.linalg.norm(xy[w] - xy[k]) for w in (L_WR, R_WR) for k in (L_KN, R_KN)),  # hand-knee
          min(xy[L_KN, 1], xy[R_KN, 1])]                      # raised knee height vs hip
    return np.array(f, np.float32)


def feature_vector(kp: np.ndarray):
    """Full feature: normalised coords + confidences + geometric cues. Mirror-
    invariant pieces are provided by also training on horizontally flipped poses."""
    n = normalise(kp)
    return np.concatenate([n[:, :2].ravel(), n[:, 2], geometric(n)]).astype(np.float32)


FLIP_IDX = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


def hflip(kp: np.ndarray, width: float):
    k = kp.copy()
    k[:, 0] = width - k[:, 0]
    return k[FLIP_IDX]


def extract(model, images, imgsz=320, batch=32):
    """Run YOLOv8-pose on a list of image paths/arrays; keep the largest-confidence
    person. Returns (N,17,3) keypoints in pixels, (N,) found flag, (N,2) sizes."""
    out, found, sizes = [], [], []
    for i in range(0, len(images), batch):
        res = model(images[i:i + batch], imgsz=imgsz, verbose=False)
        for r in res:
            h, w = r.orig_shape
            sizes.append((w, h))
            if r.keypoints is not None and len(r.boxes):
                j = int(r.boxes.conf.argmax())
                k = np.concatenate([r.keypoints.xy[j].cpu().numpy(),
                                    r.keypoints.conf[j].cpu().numpy()[:, None]], 1)
                out.append(k); found.append(True)
            else:
                out.append(np.zeros((N_KP, 3), np.float32)); found.append(False)
    return np.stack(out), np.array(found), np.array(sizes, np.float32)
