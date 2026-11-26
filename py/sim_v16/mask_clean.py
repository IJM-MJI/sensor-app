"""Post-filter for ReferenceRegions masks (the package file itself is left untouched).

At higher working resolution printed_ink also picks up thin straight pieces of the chip edge inside a
ROI box. Keep the largest ink component; drop any other component that touches the ROI box border or
is a thin line (short side <= 3 px or fill of its bounding box < 0.25).
"""
import cv2
import numpy as np


def clean(tracker, verbose=False):
    removed = {}
    for name in ('flame', 'drop'):
        mask = tracker.masks[name]
        x0, y0, x1, y1 = tracker.boxes[name]
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        if count <= 2:
            continue
        largest = stats[1:, cv2.CC_STAT_AREA].argmax() + 1
        keep = np.zeros(count, bool)
        keep[largest] = True
        for i in range(1, count):
            if i == largest:
                continue
            left, top, w, h, area = stats[i]
            touches = left <= x0 or top <= y0 or left + w >= x1 or top + h >= y1
            thin = min(w, h) <= 3 or area / float(w * h) < 0.25
            keep[i] = not (touches or thin)
        new = keep[labels].astype(np.uint8)
        removed[name] = int(mask.sum() - new.sum())
        tracker.masks[name] = new
    if verbose:
        print('removed px', removed)
    return removed
