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
    def __init__(self, classes, window=9, thresh=0.55, min_frames=4):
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
        masked = mean.copy()
        masked[self.none_i] = -1
        k = int(np.argmax(masked))
        cls, c = self.classes[k], float(mean[k])
        for other in list(self.run):
            if other != cls:
                self.run[other] = 0
        self.run[cls] = self.run[cls] + 1 if c >= self.thresh else 0
        confirmed = self.run[cls] >= self.min
        return (cls if confirmed else "none"), c, confirmed


def replay(probs, classes, window, thresh, min_frames):
    """Offline replay over a list of per-frame probability vectors (or None)."""
    s = SignalSmoother(classes, window, thresh, min_frames)
    return [s.step(p)[0] for p in probs]
