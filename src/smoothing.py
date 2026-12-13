"""
Temporal smoothing of per-frame umpire-signal probabilities (shared by the
pipeline and the tuner, so the tuned behaviour is exactly what runs).

State per clip: a sliding window of the last `window` frames' probability vectors.
Each frame: windowed mean -> best non-'none' class k with score c.
The class's run counter grows while c >= thresh, else resets.
A signal is *confirmed* once the run reaches `min_frames`; the live label is the
confirmed class, else 'none'.
"""
from collections import defaultdict, deque

import numpy as np


class SignalSmoother:
    def __init__(self, classes, window=9, thresh=0.55, min_frames=4, class_thresh=None):
        self.class_thresh = dict(class_thresh or {})
        self.classes = list(classes)
        self.none_i = self.classes.index("none")
        self.hist = deque(maxlen=max(1, int(window)))
        self.thresh, self.min = thresh, max(1, int(min_frames))
        self.run = defaultdict(int)

    def step(self, p):
        """p: probability vector or None (no umpire visible). Returns (cls, score, confirmed)."""
        self.hist.append(np.zeros(len(self.classes)) if p is None else np.asarray(p))
        valid = [h for h in self.hist if h.sum() > 0]
        if not valid:
            for k in list(self.run):
                self.run[k] = 0
            return "none", 0.0, False
        mean = np.mean(valid, 0)
        best, margin_best = None, -1.0
        for k, c in enumerate(self.classes):
            if k == self.none_i:
                continue
            margin = mean[k] - self.class_thresh.get(c, self.thresh)
            if margin >= 0 and margin > margin_best:
                best, margin_best = c, margin
        if best is None:
            for o in list(self.run):
                self.run[o] = 0
            masked = mean.copy()
            masked[self.none_i] = -1
            return "none", float(masked.max()), False
        for o in list(self.run):
            if o != best:
                self.run[o] = 0
        self.run[best] += 1
        confirmed = self.run[best] >= self.min
        return (best if confirmed else "none"), float(mean[self.classes.index(best)]), confirmed


def replay(probs, classes, window, thresh, min_frames, class_thresh=None):
    """Offline replay over a list of per-frame probability vectors (or None)."""
    s = SignalSmoother(classes, window, thresh, min_frames, class_thresh)
    return [s.step(p)[0] for p in probs]
