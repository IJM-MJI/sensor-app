"""Locate the sensor chip in a frame and segment its two printed indicators.

The chip carries a flame symbol (responds to H2) above a droplet symbol
(responds to humidity). Both are printed in chromatic ink on a neutral card
inside a circular optical aperture.

Pipeline: aperture -> white balance -> chromatic-ink segmentation.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

#: Frames are analysed at this longest side. Fixed so that geometry thresholds
#: expressed in pixels mean the same thing for every camera.
WORKING_SIDE = 480

#: Lower bound on a* for ink pixels. The indicators print anywhere from
#: yellow-green (a* ~ -5) to green (a* ~ -25); -45 admits the whole observed
#: range while still excluding the chamber's green-tinted metal reflections.
INK_A_FLOOR = -45.0

#: Connected components smaller than this fraction of the aperture area are not
#: indicators. Expressed relative to the aperture, not to the frame, so that it
#: holds whether the chip fills the image or sits far away.
FLAME_AREA_FRACTION = 0.005
DROPLET_AREA_FRACTION = 0.0015


def resize(frame: np.ndarray, side: int = WORKING_SIDE) -> np.ndarray:
    height, width = frame.shape[:2]
    scale = min(1.0, side / max(height, width))
    if scale == 1:
        return frame
    return cv2.resize(frame, (round(width * scale), round(height * scale)),
                      interpolation=cv2.INTER_AREA)


def chip_coordinates(shape, aperture, quarter_turns: int = 0):
    """Aperture-relative coordinates, with the flame towards -y.

    Returns (nx, ny) broadcastable to `shape`, in units of the aperture radius.
    `quarter_turns` rotates the frame so a chip mounted sideways still has its
    flame above its droplet in these coordinates.
    """
    height, width = shape[:2]
    x, y, radius = aperture
    yy, xx = np.ogrid[:height, :width]
    nx = (xx - x) / radius
    ny = (yy - y) / radius
    for _ in range(quarter_turns % 4):
        nx, ny = ny, -np.asarray(nx)
    return nx, ny


def white_balance(lab: np.ndarray, aperture_mask: np.ndarray) -> np.ndarray:
    """Neutralise the illumination using the neutral pixels inside the aperture.

    The printed card and the chip substrate are the only reliable white
    reference in the scene: the chamber metal is not neutral and the indicators
    are chromatic by construction. Selecting bright, low-chroma pixels inside
    the aperture picks out the former and rejects the latter.

    Returns float64, so no precision is lost before the colour statistics.
    """
    out = lab.astype(np.float64)
    chroma = np.hypot(out[:, :, 1] - 128, out[:, :, 2] - 128)
    neutral = aperture_mask & (chroma < 8) & (out[:, :, 0] > 140)
    if int(neutral.sum()) < 50:
        return out
    a_cast = float(np.median(out[:, :, 1][neutral]) - 128)
    b_cast = float(np.median(out[:, :, 2][neutral]) - 128)
    white = float(np.percentile(out[:, :, 0][neutral], 90))
    gain = float(np.clip(210.0 / max(white, 1.0), 0.8, 1.5))
    out[:, :, 0] = np.clip(out[:, :, 0] * gain, 0, 255)
    out[:, :, 1] = np.clip(out[:, :, 1] - a_cast, 0, 255)
    out[:, :, 2] = np.clip(out[:, :, 2] - b_cast, 0, 255)
    return out


def segment(lab: np.ndarray, aperture_mask: np.ndarray, nx, ny,
            search_mask: np.ndarray | None = None):
    """Return boolean masks for the flame and droplet indicators.

    Flame  = the largest chromatic-ink component near the aperture centre.
    Droplet = ink, or a slightly darker dry blob, on the card below the flame;
    the main blob plus any satellite at least 5 % of its area.
    """
    height, width = aperture_mask.shape
    nx = np.broadcast_to(nx, (height, width))
    ny = np.broadcast_to(ny, (height, width))
    a = lab[:, :, 1].astype(np.float32) - 128.0
    b = lab[:, :, 2].astype(np.float32) - 128.0
    lightness = lab[:, :, 0].astype(np.float32)
    chroma = np.hypot(a, b)
    empty = np.zeros((height, width), dtype=bool)
    area = int(aperture_mask.sum())
    if area < 100:
        return empty, empty.copy()
    if search_mask is None:
        search_mask = aperture_mask

    threshold = max(16.0, float(np.percentile(chroma[aperture_mask], 88)))
    ink = (aperture_mask & (chroma > threshold) & (b > 4) & (a > INK_A_FLOOR)).astype(np.uint8)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    count, labelled, stats, centroids = cv2.connectedComponentsWithStats(ink, 8)

    def centre(index):
        return (min(max(int(round(centroids[index][1])), 0), height - 1),
                min(max(int(round(centroids[index][0])), 0), width - 1))

    minimum = max(30, FLAME_AREA_FRACTION * area)
    candidates = [i for i in range(1, count)
                  if stats[i][4] > minimum
                  and math.hypot(nx[centre(i)], ny[centre(i)]) < 0.85]
    if not candidates:
        return empty, empty.copy()
    flame = labelled == max(candidates, key=lambda i: stats[i][4])

    flame_nx, flame_ny = nx[flame], ny[flame]
    centre_x = float(flame_nx.mean())
    bottom = float(flame_ny.max())
    span_y = max(float(flame_ny.max() - flame_ny.min()), 0.15)
    span_x = max(float(flame_nx.max() - flame_nx.min()), 0.20)
    region = (search_mask & ~flame
              & (ny > bottom - 0.02 * span_y)
              & (ny < min(bottom + 1.7 * span_y, 0.95))
              & (np.abs(nx - centre_x) < 0.75 * span_x))

    droplet = empty.copy()
    if int(region.sum()) > 20:
        card = region & (chroma < 12) & (lightness > np.percentile(lightness[region], 55))
        if int(card.sum()) > 20:
            card_l = float(lightness[card].mean())
            card_b = float(b[card].mean())
            # Ink is warmer than the bare card. The margin is in CIE b* units,
            # because OpenCV's 8-bit a*/b* are the CIE values offset by 128; the
            # lightness terms below are in the 8-bit L, which is L* x 2.55, so
            # 13 and 42 there are L* 5.1 and 16.5.
            #
            # This margin is the known weak point of the droplet mask, and two
            # attempts to widen it were both measured and both made things worse,
            # so it stands. The ink desaturates as humidity rises - in
            # 1_90_H2O_only_3(response).mp4 the gap from the card falls from 11.4
            # at RH 20 to 2.8 at RH 90, below this margin - so part of the blob is
            # lost there and the colour comes off a fringe. Replacing the test
            # with a distance from the card in any direction took the humidity
            # band from 0.682 to 0.602 exact and hydrogen from 0.639 to 0.567;
            # setting the margin from the card's own b* spread instead of a
            # constant gave 0.623 and 0.592. Both admit card texture and shadow,
            # and the diluted droplet colour costs more than the recovered pixels
            # gain - hydrogen suffers too, because the droplet axis is what the
            # cross-talk correction subtracts from the flame.
            warm = b - card_b > 4
            # A dry droplet is barely coloured but is darker than the card. The
            # faint-warmth term keeps a neutral shadow or the chip edge from
            # bridging the main and satellite droplets into one blob.
            dry = (lightness < card_l - 13) & (lightness > card_l - 42) & (b - card_b >= 1)
            blobs = (region & (warm | dry) & (b > card_b - 2)).astype(np.uint8)
            blobs = cv2.morphologyEx(blobs, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            blobs = cv2.morphologyEx(blobs, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            n, dl, ds, dc = cv2.connectedComponentsWithStats(blobs, 8)

            def droplet_centre(index):
                return (min(max(int(round(dc[index][1])), 0), height - 1),
                        min(max(int(round(dc[index][0])), 0), width - 1))

            keep = [i for i in range(1, n)
                    if ds[i][4] > max(12, DROPLET_AREA_FRACTION * area)
                    and abs(nx[droplet_centre(i)] - centre_x) < 0.90 * span_x
                    and ds[i][2] < 2.0 * ds[i][3]
                    and ny[droplet_centre(i)] < 0.90]
            if keep:
                largest = ds[max(keep, key=lambda i: ds[i][4])][4]
                for i in keep:
                    if ds[i][4] >= 0.05 * largest:
                        droplet |= dl == i
    return flame, droplet
