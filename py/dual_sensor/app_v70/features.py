"""Feature extraction for the joint heads and the gates.

The joint features and the compact-droplet re-read share one droplet profile,
`drop_profile`.
"""
import cv2
import numpy as np

from ..color_profile import describe_pixels
from ..h2_card_background import card_background
from ..h2_local_response import aligned_views
from ..reference_regions import printed_ink
from ..segment import resize
from ..simultaneous_reader import pair_features

RH_BANDS = ['<45', '~50', '~60', '~70', '~80', '~90']


def drop_supports(tracker):
    """Droplet mask and its top / bottom / interior sub-regions."""
    mask = tracker.masks['drop'].astype(bool)
    yy = np.indices(mask.shape)[0]
    _, y0, _, y1 = tracker.boxes['drop']
    supports = dict(top=mask & (yy < (y0 + y1) / 2), bottom=mask & (yy >= (y0 + y1) / 2),
                    interior=cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool))
    return mask, supports


def drop_profile(view, mask, supports):
    p = {'whole_' + k: val for k, val in describe_pixels(view['balanced'][mask]).items()}
    raw = cv2.cvtColor(view['raw'], cv2.COLOR_BGR2LAB).astype(float)
    for i, c in enumerate(('L', 'a', 'b')):
        p['raw_' + c + '_mean'] = float(raw[mask, i].mean())
        p['raw_' + c + '_std'] = float(raw[mask, i].std())
    lab = cv2.cvtColor(view['balanced'], cv2.COLOR_BGR2LAB).astype(float)
    for region, support in supports.items():
        for i, c in enumerate(('L', 'a', 'b')):
            vals = lab[support, i]
            p[region + '_' + c + '_mean'] = float(vals.mean())
            for quantile in (10, 90):
                p[region + '_' + c + '_q' + str(quantile)] = float(np.percentile(vals, quantile))
    return p


def pair_descriptors(before, after, tracker):
    """(flame/H2 features on raw views, droplet change features) for one pair."""
    mask, supports = drop_supports(tracker)
    p0, p1 = drop_profile(before, mask, supports), drop_profile(after, mask, supports)
    rh = {'change_' + k: p1[k] - p0[k] for k in p0}
    h2 = {k.replace('balanced', 'raw'): v for k, v in
          pair_features(dict(balanced=before['raw']), dict(balanced=after['raw']), tracker).items()}
    return h2, rh


def joint_features(first, second, tracker):
    """Joint-head features of an already-cropped pair; `tracker` is consumed."""
    _, q0 = tracker.measure(first)
    _, q1 = tracker.measure(second)
    tracker.background, _ = card_background(first, tracker, 'connected_card')
    before = aligned_views(first, tracker, q0)
    after = aligned_views(second, tracker, q1)
    h2, rh = pair_descriptors(before, after, tracker)
    return h2, rh, q1


def compact_drop(initial, tracker):
    """Initial-photo-only compact droplet mask (v66); may replace tracker's drop mask."""
    image = resize(initial)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    yy, xx = np.nonzero(tracker.masks['flame'])
    fw = xx.max() - xx.min() + 1
    fh = yy.max() - yy.min() + 1
    cx = (xx.min() + xx.max()) / 2
    bottom = yy.max() + 1
    h, w = tracker.shape
    x0 = max(0, int(cx - .85 * fw))
    x1 = min(w, int(cx + .85 * fw))
    y0 = max(0, int(bottom + .04 * fh))
    y1 = min(h, int(bottom + 1.35 * fh))
    local = lab[y0:y1, x0:x1]
    candidates = []
    median = np.median(local, axis=(0, 1))
    contrast = ((local[:, :, 0] < median[0] - 3) & (local[:, :, 2] > median[2] + 2)).astype(np.uint8)
    for method, mask in [('ink_contrast', contrast), ('yellow', printed_ink(lab, (x0, y0, x1, y1))),
                         ('dark', (local[:, :, 0] < np.median(local[:, :, 0]) - 3).astype(np.uint8))]:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        count, labels, stats, centres = cv2.connectedComponentsWithStats(mask, 8)
        for i in range(1, count):
            left, top, bw, bh, area = stats[i]
            if area < max(20, .035 * fw * fh) or not .3 <= bw / bh <= 1.3:
                continue
            if not .25 * fh <= bh <= 1.15 * fh or not .22 * fw <= bw <= 1.2 * fw:
                continue
            if left == 0 or top == 0 or left + bw >= x1 - x0 or top + bh >= y1 - y0:
                continue
            mx, my = centres[i] + [x0, y0]
            if abs(mx - cx) > .5 * fw:
                continue
            score = abs(mx - cx) / fw + abs(my - (bottom + .6 * fh)) / fh
            candidates.append((score, method, (labels == i).astype(np.uint8), (x0, y0, x1, y1)))
    if not candidates:
        return dict(applied=False, reason='no compact droplet component')
    _, method, local, box = min(candidates, key=lambda c: c[0])
    x0, y0, x1, y1 = box
    ly, lx = np.nonzero(local)
    hull = cv2.convexHull(np.column_stack([lx, ly]).astype(np.int32))
    filled = np.zeros_like(local)
    cv2.fillConvexPoly(filled, hull, 1)
    mask = np.zeros(tracker.shape, np.uint8)
    mask[y0:y1, x0:x1] = cv2.erode(filled, np.ones((3, 3), np.uint8))
    if mask.sum() < 20:
        return dict(applied=False, reason='compact mask too small')
    old = tracker.masks['drop']
    iou = float(((mask > 0) & (old > 0)).sum() / max(((mask > 0) | (old > 0)).sum(), 1))
    # Preserve existing support when the two methods already locate the same ink.
    if iou >= .65:
        return dict(applied=False, reason='existing mask agrees', iou=iou)
    allowed = np.zeros(tracker.shape, np.uint8)
    allowed[y0:y1, x0:x1] = 1
    outside = float(((old > 0) & (allowed == 0)).sum() / max(old.sum(), 1))
    if outside < .2:
        return dict(applied=False, reason='existing mask within droplet layout', iou=iou, outside_fraction=outside)
    tracker.masks['drop'] = mask
    yy, xx = np.nonzero(mask)
    tracker.boxes['drop'] = (int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1))
    return dict(applied=True, method=method, iou=iou, outside_fraction=outside,
                old_pixels=int(old.sum()), new_pixels=int(mask.sum()))


class CompactDrop:
    """Per-initial-photo state of the v66 droplet recovery (layer 4)."""

    def __init__(self, first, tracker):
        self.first = first
        self.tracker = tracker
        self.mask_info = compact_drop(first, tracker)
        tracker.background, _ = card_background(first, tracker, 'connected_card')
        _, q = tracker.measure(first)
        self.before = aligned_views(first, tracker, q)

    def predict(self, second, joint):
        _, q = self.tracker.measure(second)
        if q.get('reason') != 'ok':
            raise ValueError(q.get('reason'))
        after = aligned_views(second, self.tracker, q)
        hf, rf = pair_descriptors(self.before, after, self.tracker)
        h = float(np.clip(joint['h2'].predict([[hf[k] for k in joint['h2_keys']]])[0], 0, 4))
        probabilities = joint['rh'].predict_proba([[rf[k] for k in joint['rh_keys']]])[0]
        band = int(joint['rh'].classes_[int(np.argmax(probabilities))])
        stage = int(np.floor(h + .5))
        return dict(h2_stage=stage, h2_setting_percent=h, rh_band=RH_BANDS[band],
                    wet_probability=float(1 - probabilities[list(joint['rh'].classes_).index(0)]),
                    tracking_score=q['score'], mask_info=self.mask_info)
