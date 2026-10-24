"""Find the sensor in a photograph.

Nothing can be read until the chip has been located, and a circle detector alone
does not locate it: the chamber body, its fittings and even a single printed
indicator all produce circles, and neither the strongest nor the largest of them
is the optical window.

What identifies the window is what it contains - the two printed symbols, a
flame and a smaller droplet, on a neutral card. So each circle is tested by
whether that pattern can actually be read inside it. The chip's rotation is then
not searched but derived, from the direction that points from the flame to the
droplet, which is "down" on the chip. A sideways-mounted chip needs no manual
hint.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .segment import INK_A_FLOOR, chip_coordinates, resize, segment, white_balance

#: A printed symbol covers at least this fraction of the window.
MIN_SYMBOL_FRACTION = 0.004
#: The droplet relative to the flame.
MIN_DROPLET_RATIO, MAX_DROPLET_RATIO = 0.05, 1.60
#: Both symbols together are a minority of the window; more than this means the
#: circle has been cropped onto the print instead of onto the window.
MAX_INK_FRACTION = 0.35


def circle_candidates(frame: np.ndarray) -> list[tuple[int, int, int]]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    side = min(gray.shape)
    found = cv2.HoughCircles(cv2.GaussianBlur(gray, (9, 9), 2), cv2.HOUGH_GRADIENT,
                             dp=1.2, minDist=round(side * 0.12), param1=80, param2=35,
                             minRadius=round(side * 0.07), maxRadius=round(side * 0.45))
    return [] if found is None else [tuple(int(v) for v in c[:3]) for c in found[0]]


def _rotate(nx: float, ny: float, turns: int) -> tuple[float, float]:
    """Same convention as segment.chip_coordinates."""
    for _ in range(turns % 4):
        nx, ny = ny, -nx
    return nx, ny


def _symbol_rotation(balanced: np.ndarray, inside: np.ndarray,
                     aperture) -> int | None:
    """Which quarter turn puts the smaller symbol below the larger one?"""
    a = balanced[:, :, 1].astype(np.float32) - 128
    b = balanced[:, :, 2].astype(np.float32) - 128
    chroma = np.hypot(a, b)
    eligible = inside & (b > 4) & (a > INK_A_FLOOR)
    if int(eligible.sum()) < 50:
        return None
    threshold = max(16.0, float(np.percentile(chroma[inside], 88)))
    mask = (eligible & (chroma > threshold)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, _, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    minimum = MIN_SYMBOL_FRACTION * int(inside.sum())
    blobs = sorted((i for i in range(1, count) if stats[i, 4] >= minimum),
                   key=lambda i: -stats[i, 4])[:2]
    if len(blobs) < 2:
        return None
    flame, droplet = blobs
    ratio = stats[droplet, 4] / stats[flame, 4]
    if not MIN_DROPLET_RATIO <= ratio <= MAX_DROPLET_RATIO:
        return None
    x, y, radius = aperture
    points = [((centroids[i, 0] - x) / radius, (centroids[i, 1] - y) / radius)
              for i in (flame, droplet)]
    # Pick the quarter turn that separates them most along +y, i.e. that places
    # the droplet below the flame.
    best, best_gap = None, 0.0
    for turns in range(4):
        (_, flame_y), (_, droplet_y) = (_rotate(*p, turns) for p in points)
        gap = droplet_y - flame_y
        if gap > best_gap:
            best, best_gap = turns, gap
    return best


def readable(lab: np.ndarray, aperture, quarter_turns: int) -> dict | None:
    """Try to read the sensor inside one window at one rotation."""
    x, y, radius = aperture
    height, width = lab.shape[:2]
    if radius < 12 or not (0 <= x < width and 0 <= y < height):
        return None
    yy, xx = np.ogrid[:height, :width]
    inside = (xx - x) ** 2 + (yy - y) ** 2 <= round(radius * 0.90) ** 2
    area = int(inside.sum())
    if area < 200:
        return None
    balanced = white_balance(lab, inside)
    nx, ny = chip_coordinates(lab.shape, aperture, quarter_turns)
    search = (xx - x) ** 2 + (yy - y) ** 2 <= round(radius * 0.98) ** 2
    flame, droplet = segment(balanced, inside, nx, ny, search)
    if not flame.any() or not droplet.any():
        return None
    # Two coloured blobs are insufficient evidence: fittings and reflections
    # also segment. Require a concave, roughly upright flame silhouette in the
    # proposed chip coordinates, rather than a solid elongated metal reflection.
    contours, _ = cv2.findContours(flame.astype(np.uint8), cv2.RETR_EXTERNAL,
                                  cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    hull_area = cv2.contourArea(cv2.convexHull(contour))
    _, _, fw, fh = cv2.boundingRect(contour)
    aspect = fh / max(fw, 1) if quarter_turns % 2 == 0 else fw / max(fh, 1)
    solidity = cv2.contourArea(contour) / max(hull_area, 1)
    if not (solidity < 0.80 and 0.6 < aspect < 1.7):
        return None
    ink = (int(flame.sum()) + int(droplet.sum())) / area
    if ink > MAX_INK_FRACTION:
        return None
    ny_full = np.broadcast_to(ny, (height, width))
    separation = float(ny_full[droplet].mean() - ny_full[flame].mean())
    if separation <= 0.05:
        return None
    reach = float(np.hypot(np.broadcast_to(nx, (height, width))[flame | droplet],
                           ny_full[flame | droplet]).max())
    if reach > 0.88:
        return None
    return {'aperture': tuple(int(v) for v in aperture), 'quarter_turns': int(quarter_turns),
            'flame_area': int(flame.sum()), 'droplet_area': int(droplet.sum()),
            'ink_fraction': round(ink, 4), 'separation': round(separation, 3),
            'flame_solidity': round(solidity, 4), 'flame_aspect': round(aspect, 4),
            'score': separation * min(ink, 0.12) * radius}


def locate(frame: np.ndarray, quarter_turns: int | None = None) -> dict:
    """Locate the optical window and the chip's rotation.

    The aperture is returned in working-image pixels: the longest side of the
    photograph is scaled to 480 before anything else. Raises LookupError when no
    readable sensor is present.
    """
    small = resize(frame)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    height, width = lab.shape[:2]
    yy, xx = np.ogrid[:height, :width]
    best = None
    for aperture in circle_candidates(small):
        if quarter_turns is not None:
            rotations = [quarter_turns]
        else:
            # Derive the rotation from the two printed symbols when both are
            # chromatic. At the dry baseline the droplet is almost colourless,
            # so there is only one chromatic blob; then fall back to trying all
            # four, which the segmenter can still resolve through the droplet's
            # dry, slightly darker appearance.
            x, y, radius = aperture
            inside = (xx - x) ** 2 + (yy - y) ** 2 <= round(radius * 0.90) ** 2
            derived = None
            if int(inside.sum()) >= 200:
                derived = _symbol_rotation(white_balance(lab, inside), inside, aperture)
            rotations = [derived] if derived is not None else [0, 1, 2, 3]
        for turns in rotations:
            result = readable(lab, aperture, turns)
            if result is not None and (best is None or result['score'] > best['score']):
                best = result
                best['rotation_source'] = 'symbols' if quarter_turns is None and len(rotations) == 1 else (
                    'given' if quarter_turns is not None else 'search')
    if best is None:
        raise LookupError('no sensor found: no circular window contained a '
                          'readable flame-and-droplet pair')
    return best
