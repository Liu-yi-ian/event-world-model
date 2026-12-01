"""Log-intensity threshold crossings on actual simulator render intervals.

Times are linearly interpolated threshold crossings, not sub-step physics claims.
One optical centre is used for RGB/depth/events; calibration is saved by adapter.
"""
import numpy as np


class EventSensor:

    def __init__(self, positive=0.2, negative=0.2):
        self.positive, self.negative = positive, negative
        self.reference = self.previous = None
        self.previous_time = None

    def push(self, rgb, time):
        gray = rgb.astype(np.float32) @ np.array([.299, .587, .114], np.float32)
        log = np.log(np.maximum(gray / 255., 1e-3))
        if self.reference is None:
            self.reference = log.copy()
            self.previous, self.previous_time = log, time
            return np.empty((0, 4), np.float64)
        rows = []
        for polarity, threshold in ((1, self.positive), (-1, self.negative)):
            counts = np.floor(np.maximum(polarity * (log - self.reference), 0) /
                              threshold).astype(int)
            for level in range(1, int(counts.max(initial=0)) + 1):
                y, x = np.where(counts >= level)
                crossing = self.reference[y, x] + polarity * threshold * level
                denom = log[y, x] - self.previous[y, x]
                fraction = np.clip(
                    (crossing - self.previous[y, x]) / np.where(abs(denom) > 1e-8, denom, 1), 0, 1)
                t = np.clip(
                    self.previous_time + fraction.astype(np.float64) * (time - self.previous_time),
                    self.previous_time, time)
                # Right-open windows: an endpoint crossing belongs to the next window.
                rows.append(np.column_stack((x, y, t, np.full(len(x), polarity))))
            self.reference += polarity * threshold * counts
        self.previous, self.previous_time = log, time
        if not rows:
            return np.empty((0, 4), np.float64)
        events = np.concatenate(rows)
        return events[np.argsort(events[:, 2], kind='stable')]


def event_grid(events, start, end, width=128, height=96, gh=12, gw=16):
    """Sufficient local features: polarity counts/time means and subcell xy.

    Context-dependent attention is recomputed in G, including on RGB-D replay.
    No future events are admitted, even if the caller supplies an extended array.
    """
    selected = events[(events[:, 2] >= start) & (events[:, 2] < end)]
    out = np.zeros((8, gh * gw), np.float32)
    if len(selected):
        x, y, t, p = selected.T
        gx, gy = x * gw / width, y * gh / height
        idx = np.clip(gy.astype(int), 0, gh - 1) * gw + np.clip(gx.astype(int), 0, gw - 1)
        for positive, offset in ((True, 0), (False, 2)):
            keep = (p > 0) == positive
            counts = np.bincount(idx[keep], minlength=gh * gw)
            out[offset] = np.log1p(counts)
            sums = np.bincount(idx[keep], weights=(t[keep] - start) / max(end - start, 1e-9),
                               minlength=gh * gw)
            out[offset + 1] = sums / np.maximum(counts, 1)
        counts = np.bincount(idx, minlength=gh * gw)
        out[4] = np.bincount(idx, weights=gx % 1 - .5, minlength=gh * gw) / np.maximum(counts, 1)
        out[5] = np.bincount(idx, weights=gy % 1 - .5, minlength=gh * gw) / np.maximum(counts, 1)
        out[6] = counts > 0
        out[7] = np.log1p(counts)
    return out.reshape(8, gh, gw)


def event_image(events, width=128, height=96):
    image = np.full((height, width, 3), 18, np.uint8)
    if len(events):
        x, y = events[:, 0].astype(int), events[:, 1].astype(int)
        keep = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        image[y[keep], x[keep]] = np.where((events[keep, 3] > 0)[:, None], [255, 90, 70],
                                           [50, 160, 255])
    return image
