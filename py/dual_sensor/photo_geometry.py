"""Align circular chamber annotations without changing colour or gas models."""
import cv2
import numpy as np


def annotated_circle(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = (((hsv[:, :, 0] < 12) | (hsv[:, :, 0] > 170))
            & (hsv[:, :, 1] > 150) & (hsv[:, :, 2] > 100)).astype('uint8') * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    candidates = []
    for contour in contours:
        if len(contour) < 5 or cv2.contourArea(contour) <= image.shape[0] * image.shape[1] * .1:
            continue
        (cx, cy), (dx, dy), _ = cv2.fitEllipse(contour)
        if min(dx, dy) <= 0 or max(dx, dy) / min(dx, dy) > 1.1:
            continue
        # Reject filled red patches: the reference must be an outline.
        if cv2.contourArea(contour) > np.count_nonzero(mask) * 3:
            candidates.append((cv2.contourArea(contour), (cx, cy, (dx + dy) / 4)))
    return max(candidates, default=(0, None), key=lambda item: item[0])[1]


def align_pair(initial, reaction):
    reference, current = annotated_circle(initial), annotated_circle(reaction)
    if reference is None or current is None:
        if initial.shape[:2] != reaction.shape[:2]:
            raise ValueError('The photographs differ in size and no matching chamber circle was found. Retake both photographs with the same framing and size.')
        return reaction, dict(method='unchanged',applied=False)
    cx0, cy0, r0 = reference
    cx, cy, radius = current
    scale = r0 / radius
    matrix = np.array([[scale, 0, cx0 - scale * cx],
                       [0, scale, cy0 - scale * cy]], dtype=np.float32)
    height, width = initial.shape[:2]
    aligned = cv2.warpAffine(reaction, matrix, (width, height), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=(230,230,230))
    return aligned, dict(method='red_annotated_chamber_circle',applied=True,
                         reference_circle=list(reference),reaction_circle=list(current),
                         original_size=[reaction.shape[1],reaction.shape[0]],
                         output_size=[width,height],matrix=matrix.tolist())
