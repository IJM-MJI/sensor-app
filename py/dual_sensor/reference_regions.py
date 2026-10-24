"""Diagnostic extraction with manually specified reference regions.

Masks are segmented once on the dry reference, then transformed together using
the card texture. Colour-dependent resegmentation cannot change their support.
This is deliberately separate from the automatic locator and deployed model.
"""
import cv2
import numpy as np

from .segment import resize


def printed_ink(lab, box):
    """The printed pixels inside a box of an 8-bit LAB image.

    Shared with `auto_regions`, which builds a rectangle around what this finds
    and then hands it back here to be segmented. The two were the same dozen
    lines written twice, with a comment promising they would be kept in step -
    which is the kind of promise that quietly stops being true.
    """
    x0, y0, x1, y1 = box
    b = lab[y0:y1, x0:x1, 2].astype(np.uint8)
    threshold, _ = cv2.threshold(b, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    local = (b > max(132, threshold)).astype(np.uint8)
    # A nearly dry droplet can be less yellow than its card. If warmth selects
    # most of the box, use the darker printed symbol instead.
    if local.mean() > .55:
        lightness = lab[y0:y1, x0:x1, 0].astype(np.uint8)
        local = (lightness < np.median(lightness) - 3).astype(np.uint8)
    return cv2.morphologyEx(local, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


class ReferenceRegions:
    def __init__(self, frame, rectangles):
        small = resize(frame)
        self.shape = small.shape[:2]
        height, width = self.shape
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(float)
        self.masks = {}
        self.boxes = {}
        for name in ('flame', 'drop'):
            x0, y0, x1, y1 = np.rint(np.array(rectangles[name]) *
                                    [width, height, width, height]).astype(int)
            if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
                raise ValueError('reference rectangle outside image')
            self.boxes[name] = (x0, y0, x1, y1)
            local = printed_ink(lab, (x0, y0, x1, y1))
            count, labels, stats, _ = cv2.connectedComponentsWithStats(local, 8)
            if count < 2:
                raise LookupError(f'no reference ink in {name}')
            largest = stats[1:, cv2.CC_STAT_AREA].max()
            dominant = stats[1:, cv2.CC_STAT_AREA].argmax() + 1
            left, top, box_width, box_height, _ = stats[dominant]
            touched = sum([left == 0, top == 0,
                           left + box_width == local.shape[1],
                           top + box_height == local.shape[0]])
            if touched >= 2:
                raise LookupError(f'{name} reference component touches multiple ROI edges; review mask')
            keep = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= max(12, .05 * largest)
                    and stats[i, cv2.CC_STAT_WIDTH] < .95 * local.shape[1]
                    and stats[i, cv2.CC_STAT_HEIGHT] < .95 * local.shape[0]]
            local = np.isin(labels, keep).astype(np.uint8)
            local = cv2.erode(local, np.ones((3, 3), np.uint8))
            mask = np.zeros(self.shape, np.uint8)
            mask[y0:y1, x0:x1] = local
            if mask.sum() < 20:
                raise LookupError(f'insufficient reference ink in {name}')
            self.masks[name] = mask
        boxes = list(self.boxes.values())
        x0 = max(0, min(b[0] for b in boxes) - 8)
        y0 = max(0, min(b[1] for b in boxes) - 8)
        x1 = min(width, max(b[2] for b in boxes) + 8)
        y1 = min(height, max(b[3] for b in boxes) + 8)
        self.bounds = (x0, y0, x1, y1)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        self.template = gray
        # Nearby card pixels fixed on the reference, excluding printed ink.
        support = np.zeros(self.shape, np.uint8)
        support[y0:y1, x0:x1] = 1
        ink = cv2.dilate(self.masks['flame'] | self.masks['drop'], np.ones((9, 9), np.uint8))
        chroma = np.hypot(lab[:, :, 1] - 128, lab[:, :, 2] - 128)
        self.background = ((support > 0) & (ink == 0) & (chroma < 12)).astype(np.uint8)
        if self.background.sum() < 50:
            raise LookupError('insufficient reference card background')

    def measure(self, frame):
        small = resize(frame)
        if small.shape[:2] != self.shape:
            return None, {'reason': 'image_size_changed'}
        height, width = self.shape
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        x0, y0, x1, y1 = self.bounds
        patch = self.template[y0:y1, x0:x1]
        best = None
        # Initialize on the card itself: the static laboratory background can
        # otherwise dominate registration while the camera/chamber moves.
        for factor in np.linspace(.7, 1.3, 13):
            candidate = cv2.resize(patch, None, fx=factor, fy=factor)
            if candidate.shape[0] >= height or candidate.shape[1] >= width:
                continue
            _, confidence, _, position = cv2.minMaxLoc(cv2.matchTemplate(gray, candidate, cv2.TM_CCOEFF_NORMED))
            if best is None or confidence > best[0]:
                best = (confidence, factor, position, candidate.shape)
        confidence, factor, (px, py), (ph, pw) = best
        matrix = np.float32([[factor, 0, px - factor*x0], [0, factor, py - factor*y0]])
        registration_mask = np.zeros(self.shape, np.uint8)
        registration_mask[py:py+ph, px:px+pw] = 255
        try:
            score, matrix = cv2.findTransformECC(self.template, gray, matrix, cv2.MOTION_AFFINE,
                                                (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5), registration_mask, 5)
        except cv2.error:
            return None, {'reason': 'registration_failed'}
        scale = float(np.linalg.det(matrix[:, :2]))
        info = dict(score=float(score), warp=matrix.tolist(), area_scale=scale, match_score=float(confidence))
        if not np.isfinite(matrix).all() or not np.isfinite(score) or score < .85 or not .5 < scale < 2:
            return None, dict(**info, reason='tracking_unreliable')
        shifted = {name: cv2.warpAffine(mask, matrix, (width, height), flags=cv2.INTER_NEAREST).astype(bool)
                   for name, mask in dict(self.masks, background=self.background).items()}
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(float)
        background = lab[shifted['background']].mean(axis=0)
        reading = {}
        for name in ('flame', 'drop'):
            mask = shifted[name]
            if mask.sum() < .90 * scale * self.masks[name].sum():
                return None, dict(**info, reason='mask_clipped')
            values = lab[mask].mean(axis=0) - background
            reading.update({f'{name}_{c}': float(v) for c, v in zip(('L', 'a', 'b'), values)})
            reading[f'{name}_area'] = int(mask.sum())
        return reading, dict(**info, reason='ok')

    def overlay(self, frame, info):
        out = resize(frame).copy()
        matrix = np.float32(info.get('warp', [[1, 0, 0], [0, 1, 0]]))
        for name, color in [('flame', (0, 0, 255)), ('drop', (255, 0, 0))]:
            mask = cv2.warpAffine(self.masks[name], matrix, (out.shape[1], out.shape[0]))
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, contours, -1, color, 1)
        cv2.putText(out, f"{info['reason']} score={info.get('score', 0):.2f}", (5, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 255), 1)
        return out
