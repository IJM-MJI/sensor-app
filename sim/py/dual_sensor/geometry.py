from __future__ import annotations

from typing import NamedTuple

import cv2
import numpy as np

from dual_sensor.colour import describe_h2_pixels, describe_pixels
from dual_sensor.reference_regions import ReferenceRegions, printed_ink
from dual_sensor.segment import INK_A_FLOOR, chip_coordinates, resize, segment, white_balance

MIN_SYMBOL_FRACTION = 0.004
MIN_DROPLET_RATIO, MAX_DROPLET_RATIO = 0.05, 1.60
MAX_INK_FRACTION = 0.35


def circle_candidates(frame: np.ndarray) -> list[tuple[int, int, int]]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    side = min(gray.shape)
    found = cv2.HoughCircles(
        cv2.GaussianBlur(gray, (9, 9), 2),
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=round(side * 0.12),
        param1=80,
        param2=35,
        minRadius=round(side * 0.07),
        maxRadius=round(side * 0.45),
    )
    return [] if found is None else [tuple(int(v) for v in c[:3]) for c in found[0]]


def _rotate(nx: float, ny: float, turns: int) -> tuple[float, float]:
    for _ in range(turns % 4):
        nx, ny = ny, -nx
    return nx, ny


def _symbol_rotation(balanced: np.ndarray, inside: np.ndarray, aperture) -> int | None:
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
    blobs = sorted((i for i in range(1, count) if stats[i, 4] >= minimum), key=lambda i: -stats[i, 4])[:2]
    if len(blobs) < 2:
        return None
    flame, droplet = blobs
    ratio = stats[droplet, 4] / stats[flame, 4]
    if not MIN_DROPLET_RATIO <= ratio <= MAX_DROPLET_RATIO:
        return None
    x, y, radius = aperture
    points = [((centroids[i, 0] - x) / radius, (centroids[i, 1] - y) / radius) for i in (flame, droplet)]
    best, best_gap = None, 0.0
    for turns in range(4):
        (_, flame_y), (_, droplet_y) = (_rotate(*p, turns) for p in points)
        gap = droplet_y - flame_y
        if gap > best_gap:
            best, best_gap = turns, gap
    return best


def readable(lab: np.ndarray, aperture, quarter_turns: int) -> dict | None:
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
    contours, _ = cv2.findContours(flame.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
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
    reach = float(np.hypot(np.broadcast_to(nx, (height, width))[flame | droplet], ny_full[flame | droplet]).max())
    if reach > 0.88:
        return None
    return {
        "aperture": tuple(int(v) for v in aperture),
        "quarter_turns": int(quarter_turns),
        "flame_area": int(flame.sum()),
        "droplet_area": int(droplet.sum()),
        "ink_fraction": round(ink, 4),
        "separation": round(separation, 3),
        "flame_solidity": round(solidity, 4),
        "flame_aspect": round(aspect, 4),
        "score": separation * min(ink, 0.12) * radius,
    }


def locate(frame: np.ndarray, quarter_turns: int | None = None) -> dict:
    small = resize(frame)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    height, width = lab.shape[:2]
    yy, xx = np.ogrid[:height, :width]
    best = None
    for aperture in circle_candidates(small):
        if quarter_turns is not None:
            rotations = [quarter_turns]
        else:
            x, y, radius = aperture
            inside = (xx - x) ** 2 + (yy - y) ** 2 <= round(radius * 0.90) ** 2
            derived = None
            if int(inside.sum()) >= 200:
                derived = _symbol_rotation(white_balance(lab, inside), inside, aperture)
            rotations = [derived] if derived is not None else [0, 1, 2, 3]
        for turns in rotations:
            result = readable(lab, aperture, turns)
            if result is not None and (best is None or result["score"] > best["score"]):
                best = result
                best["rotation_source"] = (
                    "symbols"
                    if quarter_turns is None and len(rotations) == 1
                    else ("given" if quarter_turns is not None else "search")
                )
    if best is None:
        raise LookupError("no sensor found: no circular window contained a readable flame-and-droplet pair")
    return best


class Box(NamedTuple):
    x0: float
    y0: float
    x1: float
    y1: float


WINDOW_LAYOUT = Box(x0=-0.334, y0=-0.474, x1=0.186, y1=0.106)
DROP_LAYOUT = Box(x0=-0.079, y0=1.073, x1=1.073, y1=1.966)

SEARCH_GROWTH = 0.8

MARGINS = (0.20, 0.30, 0.45)
DROP_GROWTH = (0.0, 0.15, 0.30)


def place(layout, aperture, shape) -> Box:
    layout = Box(*layout)
    cx, cy, radius = (float(v) for v in aperture)
    height, width = shape
    return Box(
        *(
            float(np.clip(v, 0.001, 0.999))
            for v in (
                (cx + layout.x0 * radius) / width,
                (cy + layout.y0 * radius) / height,
                (cx + layout.x1 * radius) / width,
                (cy + layout.y1 * radius) / height,
            )
        )
    )


def flame_ink_box(frame: np.ndarray, box, growth: float = SEARCH_GROWTH):
    small = resize(frame)
    height, width = small.shape[:2]
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    x0, y0, x1, y1 = np.array(box, float) * [width, height, width, height]
    gx, gy = (x1 - x0) * growth / 2, (y1 - y0) * growth / 2
    sx0, sy0 = int(max(0, round(x0 - gx))), int(max(0, round(y0 - gy)))
    sx1, sy1 = int(min(width, round(x1 + gx))), int(min(height, round(y1 + gy)))
    if sx1 - sx0 < 8 or sy1 - sy0 < 8:
        raise LookupError("the flame search box left the photograph")
    local = printed_ink(lab, (sx0, sy0, sx1, sy1))
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(local, 8)
    if count < 2:
        raise LookupError("no printed ink in the flame search box")
    areas = stats[1:, cv2.CC_STAT_AREA]
    usable = [i + 1 for i, area in enumerate(areas) if area >= max(12, 0.05 * areas.max())]
    if not usable:
        raise LookupError("no printed ink of usable size in the flame search box")
    want = np.array([(x0 + x1) / 2 - sx0, (y0 + y1) / 2 - sy0])
    pick = min(usable, key=lambda i: float(np.hypot(*(centroids[i] - want))))
    if float(np.hypot(*(centroids[pick] - want))) > max(x1 - x0, y1 - y0):
        raise LookupError("the ink found was too far from where the flame belongs")
    ys, xs = np.nonzero(labels == pick)
    return (
        Box(sx0 + int(xs.min()), sy0 + int(ys.min()), sx0 + int(xs.max()) + 1, sy0 + int(ys.max()) + 1),
        (height, width),
    )


def _pad(box: Box, margin: float, shape) -> Box:
    height, width = shape
    px = max(3, int(round(margin * (box.x1 - box.x0))))
    py = max(3, int(round(margin * (box.y1 - box.y0))))
    return Box(max(0, box.x0 - px), max(0, box.y0 - py), min(width, box.x1 + px), min(height, box.y1 + py))


def _grow(box: Box, growth: float) -> Box:
    gx, gy = (box.x1 - box.x0) * growth / 2, (box.y1 - box.y0) * growth / 2
    return Box(box.x0 - gx, box.y0 - gy, box.x1 + gx, box.y1 + gy)


def _within(box: Box, layout: Box) -> Box:
    layout = Box(*layout)
    w, h = float(box.x1 - box.x0), float(box.y1 - box.y0)
    return Box(box.x0 + layout.x0 * w, box.y0 + layout.y0 * h, box.x0 + layout.x1 * w, box.y0 + layout.y1 * h)


def _fractions(box: Box, shape) -> list[float]:
    height, width = shape
    return [float(np.clip(v, 0.001, 0.999)) for v in (box.x0 / width, box.y0 / height, box.x1 / width, box.y1 / height)]


def _rectangles(ink_box: Box, shape, drop_layout, margin: float, drop_growth: float) -> dict:
    flame = _pad(ink_box, margin, shape)
    if flame.x1 - flame.x0 < 6 or flame.y1 - flame.y0 < 6:
        raise LookupError("the refined flame rectangle came out degenerate")
    drop = _within(flame, drop_layout)
    if drop_growth:
        drop = _grow(drop, drop_growth)
    return {"flame": _fractions(flame, shape), "drop": _fractions(drop, shape)}


def auto_rectangles(
    frame: np.ndarray, quarter_turns: int | None = None, window_layout=WINDOW_LAYOUT, drop_layout=DROP_LAYOUT
) -> dict:
    found = locate(frame, quarter_turns)
    placed = place(window_layout, found["aperture"], resize(frame).shape[:2])
    ink_box, shape = flame_ink_box(frame, placed)
    refusal = "no rectangle was accepted"
    for margin in MARGINS:
        for growth in DROP_GROWTH:
            try:
                rectangles = _rectangles(ink_box, shape, drop_layout, margin, growth)
                regions = ReferenceRegions(frame, rectangles)
            except (LookupError, ValueError) as error:
                refusal = str(error)
                continue
            if rectangles["drop"][1] <= rectangles["flame"][1]:
                refusal = "the droplet was not placed below the flame"
                continue
            return {
                "rectangles": rectangles,
                "regions": regions,
                "aperture": found["aperture"],
                "margin": margin,
                "drop_growth": growth,
                "quarter_turns": found["quarter_turns"],
                "rotation_source": found.get("rotation_source"),
            }
    raise LookupError(refusal)


def annotated_circle(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = (((hsv[:, :, 0] < 12) | (hsv[:, :, 0] > 170)) & (hsv[:, :, 1] > 150) & (hsv[:, :, 2] > 100)).astype(
        "uint8"
    ) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    candidates = []
    for contour in contours:
        if len(contour) < 5 or cv2.contourArea(contour) <= image.shape[0] * image.shape[1] * 0.1:
            continue
        (cx, cy), (dx, dy), _ = cv2.fitEllipse(contour)
        if min(dx, dy) <= 0 or max(dx, dy) / min(dx, dy) > 1.1:
            continue
        if cv2.contourArea(contour) > np.count_nonzero(mask) * 3:
            candidates.append((cv2.contourArea(contour), (cx, cy, (dx + dy) / 4)))
    return max(candidates, default=(0, None), key=lambda item: item[0])[1]


def align_pair(initial, reaction):
    reference, current = annotated_circle(initial), annotated_circle(reaction)
    if reference is None or current is None:
        if initial.shape[:2] != reaction.shape[:2]:
            raise ValueError(
                "The photographs differ in size and no matching chamber circle was found. Retake both photographs with the same framing and size."
            )
        return reaction, dict(method="unchanged", applied=False)
    cx0, cy0, r0 = reference
    cx, cy, radius = current
    scale = r0 / radius
    matrix = np.array([[scale, 0, cx0 - scale * cx], [0, scale, cy0 - scale * cy]], dtype=np.float32)
    height, width = initial.shape[:2]
    aligned = cv2.warpAffine(
        reaction,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(230, 230, 230),
    )
    return aligned, dict(
        method="red_annotated_chamber_circle",
        applied=True,
        reference_circle=list(reference),
        reaction_circle=list(current),
        original_size=[reaction.shape[1], reaction.shape[0]],
        output_size=[width, height],
        matrix=matrix.tolist(),
    )


def pair_features(initial, reaction, tracker):
    flame = tracker.masks["flame"].astype(bool)
    drop = tracker.masks["drop"].astype(bool)
    xx = np.indices(flame.shape)[1]
    x0, _, x1, _ = tracker.boxes["flame"]
    third = (x1 - x0) / 3
    masks = dict(
        flame=flame,
        drop=drop,
        flame_left=flame & (xx < x0 + third),
        flame_centre=flame & (xx >= x0 + third) & (xx < x0 + 2 * third),
        flame_right=flame & (xx >= x0 + 2 * third),
    )
    output = {}
    lab0 = cv2.cvtColor(initial["balanced"], cv2.COLOR_BGR2LAB).astype(float)
    lab = cv2.cvtColor(reaction["balanced"], cv2.COLOR_BGR2LAB).astype(float)
    for region, support in masks.items():
        prefix = "balanced_" + region + "_"
        before = {**describe_pixels(initial["balanced"][support]), **describe_h2_pixels(initial["balanced"][support])}
        after = {**describe_pixels(reaction["balanced"][support]), **describe_h2_pixels(reaction["balanced"][support])}
        for name in ("L_mean", "a_mean", "b_mean", "L_std", "a_std", "b_std", "h2_green_minus_red"):
            output["delta_" + prefix + name] = after[name] - before[name]
        delta = lab[support] - lab0[support]
        for i, name in enumerate(("L", "a", "b")):
            for q in (10, 50, 90):
                output[prefix + f"pixel_delta_{name}_q{q}"] = float(np.percentile(delta[:, i], q))
        output[prefix + "darkened_fraction"] = float((delta[:, 0] < -5).mean())
        output[prefix + "greener_fraction"] = float((delta[:, 1] < -2).mean())
        output[prefix + "reddened_fraction"] = float((delta[:, 1] > 2).mean())
    a = output["delta_balanced_drop_a_mean"]
    b = output["delta_balanced_drop_b_mean"]
    light = output["delta_balanced_drop_L_mean"]
    output["balanced_drop_chromatic_distance"] = float(np.hypot(a, b))
    output["balanced_drop_lab_distance"] = float(np.sqrt(a * a + b * b + light * light))
    return output


def crop_pair(initial, reaction, rectangles):
    h, w = initial.shape[:2]
    if reaction.shape[:2] != (h, w):
        raise ValueError("initial and reaction photos must have identical dimensions")
    boxes = np.array(list(rectangles.values())) * [w, h, w, h]
    x0, y0 = boxes[:, :2].min(axis=0)
    x1, y1 = boxes[:, 2:].max(axis=0)
    pad = max(x1 - x0, (y1 - y0) / 2)
    a, b, c, d = max(0, int(x0 - pad)), max(0, int(y0 - pad)), min(w, int(x1 + pad)), min(h, int(y1 + pad))
    mapped = {
        name: ((np.array(box) * [w, h, w, h] - [a, b, a, b]) / [c - a, d - b, c - a, d - b]).tolist()
        for name, box in rectangles.items()
    }
    return initial[b:d, a:c], reaction[b:d, a:c], mapped
