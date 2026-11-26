import cv2
import numpy as np

from dual_sensor.segment import resize


def describe_pixels(bgr):
    pixels = np.asarray(bgr, dtype=np.uint8).reshape(-1, 1, 3)
    if len(pixels) < 20:
        raise ValueError("insufficient indicator pixels")
    lab = cv2.cvtColor(pixels, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
    hsv = cv2.cvtColor(pixels, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(float)
    hue, saturation, value = hsv[:, 0] * 2, hsv[:, 1] / 255, hsv[:, 2] / 255
    chromatic = (saturation >= 0.12) & (value >= 0.08)
    purple = chromatic & (hue >= 240) & (hue < 330)
    categories = dict(
        yellow=chromatic & (hue >= 40) & (hue < 80),
        orange=chromatic & (hue >= 15) & (hue < 40),
        red_pink=chromatic & ((hue < 15) | (hue >= 330)),
        purple=purple & (value >= 0.5),
        dark_purple=purple & (value < 0.5),
    )
    out = {name + "_fraction": float(mask.mean()) for name, mask in categories.items()}
    out["other_fraction"] = float((~np.logical_or.reduce(list(categories.values()))).mean())
    weight = saturation * chromatic
    denom = max(float(weight.sum()), 1e-9)
    out["hue_cos"] = float((np.cos(np.deg2rad(hue)) * weight).sum() / denom)
    out["hue_sin"] = float((np.sin(np.deg2rad(hue)) * weight).sum() / denom)
    for i in range(12):
        out[f"hue_bin_{i:02d}"] = float((chromatic & (hue >= i * 30) & (hue < (i + 1) * 30)).mean())
    out["saturation_mean"] = float(saturation.mean())
    out["value_mean"] = float(value.mean())
    for i, channel in enumerate(("L", "a", "b")):
        vals = lab[:, i] - (128 if i else 0)
        out[channel + "_mean"] = float(vals.mean())
        out[channel + "_std"] = float(vals.std())
        for q in (10, 50, 90):
            out[f"{channel}_q{q}"] = float(np.percentile(vals, q))
    return out


def describe_h2_pixels(bgr):
    pixels = np.asarray(bgr, dtype=np.uint8).reshape(-1, 1, 3)
    if len(pixels) < 20:
        raise ValueError("insufficient indicator pixels")
    hsv = cv2.cvtColor(pixels, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(float)
    hue = hsv[:, 0] * 2
    saturation = hsv[:, 1] / 255
    value = hsv[:, 2] / 255
    chromatic = (saturation >= 0.12) & (value >= 0.08)
    rgb = pixels.reshape(-1, 3).astype(float) / 255
    b, g, r = rgb.T
    return dict(
        h2_yellow_green_fraction=float((chromatic & (hue >= 60) & (hue < 100)).mean()),
        h2_green_fraction=float((chromatic & (hue >= 100) & (hue < 160)).mean()),
        h2_green_minus_red=float(((g - r) / (g + r + 1e-6)).mean()),
        h2_excess_green=float(((2 * g - r - b) / (r + g + b + 1e-6)).mean()),
    )


def extract_profile(frame, tracker, quality, *, max_lightness_gain=2.0, include_h2=False, include_h2_spatial=False):
    if not np.isfinite(max_lightness_gain) or max_lightness_gain < 0.5:
        raise ValueError("max_lightness_gain must be finite and at least 0.5")
    if quality.get("reason") != "ok":
        raise ValueError("valid tracked masks required")
    small = resize(frame)
    if small.shape[:2] != tracker.shape:
        raise ValueError("frame size changed")
    height, width = tracker.shape
    matrix = np.float32(quality["warp"])
    masks = {
        key: cv2.warpAffine(mask, matrix, (width, height), flags=cv2.INTER_NEAREST).astype(bool)
        for key, mask in dict(tracker.masks, background=tracker.background).items()
    }
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(float)
    if masks["background"].sum() < 50:
        raise ValueError("insufficient tracked background")
    background = np.median(lab[masks["background"]], axis=0)
    lab[:, :, 0] *= np.clip(210 / max(background[0], 1), 0.5, max_lightness_gain)
    lab[:, :, 1:] += 128 - background[1:]
    balanced = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    features = {}
    for region in ("drop", "flame"):
        features.update({region + "_" + key: val for key, val in describe_pixels(balanced[masks[region]]).items()})
        if include_h2:
            features.update(
                {region + "_" + key: val for key, val in describe_h2_pixels(balanced[masks[region]]).items()}
            )
    if include_h2_spatial:
        pass
        features.update(spatial_profile(balanced, tracker, matrix))
    return features


def colour_values(pixels):
    pixels = np.asarray(pixels, dtype=np.uint8).reshape(-1, 1, 3)
    if len(pixels) < 10:
        raise ValueError("insufficient spatial flame pixels")
    hsv = cv2.cvtColor(pixels, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(float)
    hue = (hsv[:, 0] * 2 - 60 + 180) % 360 - 180
    b, g, r = pixels.reshape(-1, 3).astype(float).T / 255
    return hue, (g - r) / (g + r + 1e-6)


def spatial_profile(balanced, tracker, matrix):
    h, w = tracker.shape
    initial = tracker.masks["flame"].astype(bool)
    yy, xx = np.where(initial)
    grid_y, grid_x = np.indices(initial.shape)
    xmid = (xx.min() + xx.max()) / 2
    ymid = (yy.min() + yy.max()) / 2
    supports = dict(
        full=initial,
        left=initial & (grid_x <= xmid),
        right=initial & (grid_x > xmid),
        top=initial & (grid_y <= ymid),
        bottom=initial & (grid_y > ymid),
    )
    result = {}
    for region, support in supports.items():
        mask = cv2.warpAffine(support.astype(np.uint8), matrix, (w, h), flags=cv2.INTER_NEAREST).astype(bool)
        hue, green = colour_values(balanced[mask])
        for name, values in [("hue_offset", hue), ("green", green)]:
            for q in (10, 50, 90) if region == "full" else (50,):
                result[f"flame_spatial_{region}_{name}_q{q}"] = float(np.percentile(values, q))
    return result
