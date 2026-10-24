"""Find the two indicator rectangles automatically, instead of drawing them.

The colour path needs one rectangle per symbol on the initial photograph, and
until now those were drawn by hand into `data/cropped_rois.json`, which is the
main thing standing between it and ordinary use. The axis path already locates
the chip on its own - the optical window at 99.2 %, the rotation from the symbol
pair - so the rectangles can come from there.

Three things had to be true, and only the third was obvious:

The flame can be found from its own ink. Segmenting both symbols the way the axis
path does fails on the initial photograph, because that photograph is dry and the
droplet is where colour thresholds are weakest - most recordings did not come
through. The flame is the chromatic symbol and does not have that problem.

The droplet has to be placed, not found. Its rectangle sits at a fixed offset
from the flame's, several times tighter than either symbol's offset from the
optical window, because the two symbols are printed together while the chip's
position in the holder varies. Placing it from the flame means the dry droplet is
never thresholded - and growing its rectangle to search for it made things worse,
because that breaks the local threshold `ReferenceRegions` depends on.

The rectangle has to be allowed to grow. Every remaining rejection was the same
complaint from `ReferenceRegions` - the ink reaches two edges, so the rectangle
is too tight rather than misplaced - and retrying with more margin fixes it. The
cap on that growth is load-bearing, not tidiness: with it removed, one recording
produced a rectangle that was accepted and sat well off its symbol, which is
worse than refusing to read the photograph. Widen `MARGINS` and that returns.

Agreement with the hand-drawn rectangles, what the substitution costs on the
training recordings, and what it gains on the held-out one are measured in
RH_COLOR_MODEL_REPORT.md, which is also where the reproduction commands and the
file hashes are. The figures are not repeated here: they were, in three places
at once, and a re-measurement would have had to find all three.

Only the initial photograph is located. Everything after that is unchanged:
`ReferenceRegions` builds its masks inside these rectangles exactly as it does
inside hand-drawn ones, and tracks them geometrically through the reaction
photograph. That is deliberate. Re-selecting coloured pixels on every frame is
what makes the axis path lose the droplet as the ink desaturates, and the fixed
mask is the colour path's advantage; this changes where the rectangle comes from,
not how the mask behaves afterwards.
"""
from __future__ import annotations

from typing import NamedTuple

import cv2
import numpy as np

from .locate import locate
from .reference_regions import ReferenceRegions, printed_ink
from .segment import resize

class Box(NamedTuple):
    """A rectangle's two corners, in whatever units the caller is working in."""
    x0: float
    y0: float
    x1: float
    y1: float


#: The flame rectangle measured from the located window's centre, in units of its
#: radius. A property of the printed chip, so it holds for this chip design and
#: must be re-measured for another.
WINDOW_LAYOUT = Box(x0=-0.334, y0=-0.474, x1=0.186, y1=0.106)
#: The droplet rectangle measured from the flame rectangle, in units of its size.
DROP_LAYOUT = Box(x0=-0.079, y0=1.073, x1=1.073, y1=1.966)

#: How far past the placed rectangle to look for the flame's ink. The placement
#: scatters by about 0.4 of a rectangle, so the ink can start outside the
#: rectangle it was placed in.
SEARCH_GROWTH = 0.8

#: Margins to try around the flame's ink, and growths to try on the droplet
#: rectangle, tightest first. The cap is load-bearing - see the module docstring.
MARGINS = (0.20, 0.30, 0.45)
DROP_GROWTH = (0.0, 0.15, 0.30)


def place(layout, aperture, shape) -> Box:
    """The window-relative layout as a rectangle in fractions of the image."""
    layout = Box(*layout)
    cx, cy, radius = (float(v) for v in aperture)
    height, width = shape
    return Box(*(float(np.clip(v, 0.001, 0.999)) for v in
                 ((cx + layout.x0 * radius) / width,
                  (cy + layout.y0 * radius) / height,
                  (cx + layout.x1 * radius) / width,
                  (cy + layout.y1 * radius) / height)))


def flame_ink_box(frame: np.ndarray, box, growth: float = SEARCH_GROWTH):
    """Bounding box of the flame's ink, searched for around a placed rectangle.

    The search box is wide enough to reach the droplet, so the component nearest
    the placed centre is taken rather than the largest one, and ink too far from
    where the flame belongs is refused instead of used.
    """
    small = resize(frame)
    height, width = small.shape[:2]
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    x0, y0, x1, y1 = np.array(box, float) * [width, height, width, height]
    gx, gy = (x1 - x0) * growth / 2, (y1 - y0) * growth / 2
    sx0, sy0 = int(max(0, round(x0 - gx))), int(max(0, round(y0 - gy)))
    sx1, sy1 = int(min(width, round(x1 + gx))), int(min(height, round(y1 + gy)))
    if sx1 - sx0 < 8 or sy1 - sy0 < 8:
        raise LookupError('the flame search box left the photograph')
    # The same test ReferenceRegions will apply: a rectangle built around ink
    # found by one rule is only useful if the other rule finds it too.
    local = printed_ink(lab, (sx0, sy0, sx1, sy1))
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(local, 8)
    if count < 2:
        raise LookupError('no printed ink in the flame search box')
    areas = stats[1:, cv2.CC_STAT_AREA]
    usable = [i + 1 for i, area in enumerate(areas) if area >= max(12, .05 * areas.max())]
    if not usable:
        raise LookupError('no printed ink of usable size in the flame search box')
    want = np.array([(x0 + x1) / 2 - sx0, (y0 + y1) / 2 - sy0])
    pick = min(usable, key=lambda i: float(np.hypot(*(centroids[i] - want))))
    if float(np.hypot(*(centroids[pick] - want))) > max(x1 - x0, y1 - y0):
        raise LookupError('the ink found was too far from where the flame belongs')
    ys, xs = np.nonzero(labels == pick)
    return (Box(sx0 + int(xs.min()), sy0 + int(ys.min()),
                sx0 + int(xs.max()) + 1, sy0 + int(ys.max()) + 1), (height, width))


def _pad(box: Box, margin: float, shape) -> Box:
    """`box` with a margin of its own size added, kept inside the image."""
    height, width = shape
    px = max(3, int(round(margin * (box.x1 - box.x0))))
    py = max(3, int(round(margin * (box.y1 - box.y0))))
    return Box(max(0, box.x0 - px), max(0, box.y0 - py),
               min(width, box.x1 + px), min(height, box.y1 + py))


def _grow(box: Box, growth: float) -> Box:
    """`box` enlarged about its centre by a fraction of its own size."""
    gx, gy = (box.x1 - box.x0) * growth / 2, (box.y1 - box.y0) * growth / 2
    return Box(box.x0 - gx, box.y0 - gy, box.x1 + gx, box.y1 + gy)


def _within(box: Box, layout: Box) -> Box:
    """A rectangle positioned inside `box`, in units of `box`'s own size."""
    layout = Box(*layout)
    w, h = float(box.x1 - box.x0), float(box.y1 - box.y0)
    return Box(box.x0 + layout.x0 * w, box.y0 + layout.y0 * h,
               box.x0 + layout.x1 * w, box.y0 + layout.y1 * h)


def _fractions(box: Box, shape) -> list[float]:
    height, width = shape
    return [float(np.clip(v, 0.001, 0.999)) for v in
            (box.x0 / width, box.y0 / height, box.x1 / width, box.y1 / height)]


def _rectangles(ink_box: Box, shape, drop_layout, margin: float,
                drop_growth: float) -> dict:
    flame = _pad(ink_box, margin, shape)
    if flame.x1 - flame.x0 < 6 or flame.y1 - flame.y0 < 6:
        raise LookupError('the refined flame rectangle came out degenerate')
    drop = _within(flame, drop_layout)
    if drop_growth:
        drop = _grow(drop, drop_growth)
    return {'flame': _fractions(flame, shape), 'drop': _fractions(drop, shape)}


def auto_rectangles(frame: np.ndarray, quarter_turns: int | None = None,
                    window_layout=WINDOW_LAYOUT, drop_layout=DROP_LAYOUT) -> dict:
    """Rectangles for `ReferenceRegions`, in fractions of the working image.

    Each candidate is checked by building the masks with it, and the first set
    that `ReferenceRegions` accepts is returned, so the rectangles handed back
    are known to work rather than merely plausible.

    Raises LookupError when the chip cannot be found, the flame's ink cannot be
    told from the card, or no rectangle within the capped margins is accepted.
    That is the honest outcome for a photograph that cannot be read: the caller
    should ask for a better initial photograph rather than guess.
    """
    found = locate(frame, quarter_turns)
    placed = place(window_layout, found['aperture'], resize(frame).shape[:2])
    ink_box, shape = flame_ink_box(frame, placed)
    refusal = 'no rectangle was accepted'
    for margin in MARGINS:
        for growth in DROP_GROWTH:
            try:
                rectangles = _rectangles(ink_box, shape, drop_layout, margin, growth)
                regions = ReferenceRegions(frame, rectangles)
            except (LookupError, ValueError) as error:
                refusal = str(error)
                continue
            # The droplet is printed below the flame; if that does not hold, the
            # pair was misread and a rectangle is on the wrong symbol.
            if rectangles['drop'][1] <= rectangles['flame'][1]:
                refusal = 'the droplet was not placed below the flame'
                continue
            return {'rectangles': rectangles, 'regions': regions,
                    'aperture': found['aperture'], 'margin': margin,
                    'drop_growth': growth,
                    'quarter_turns': found['quarter_turns'],
                    'rotation_source': found.get('rotation_source')}
    raise LookupError(refusal)
