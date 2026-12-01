"""Conservative image-based fallback for isolated blue horizontal-arrow signs.

The learned classifier and its probabilities remain unchanged. This helper
reports a geometric decision separately; it does not produce a probability.
"""

import numpy as np
from PIL import Image


def _largest_component(mask):
    """Return x/y coordinates of the largest four-connected foreground region."""
    seen = np.zeros(mask.shape, dtype=bool)
    largest = np.empty((0, 2), dtype=int)
    height, width = mask.shape
    for y, x in zip(*np.nonzero(mask)):
        if seen[y, x]:
            continue
        seen[y, x] = True
        stack, points = [(y, x)], []
        while stack:
            py, px = stack.pop()
            points.append((px, py))
            for ny, nx in ((py - 1, px), (py + 1, px),
                           (py, px - 1), (py, px + 1)):
                if (0 <= ny < height and 0 <= nx < width
                        and mask[ny, nx] and not seen[ny, nx]):
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        if len(points) > len(largest):
            largest = np.asarray(points)
    return largest


def _horizontal_arrow(rgb):
    """Identify a single arrow by its wide head and narrow, uniform shaft.

    Abstains for vertical, diagonal, branching, fragmented, and unclear symbols.
    Returns GTSRB class 33/34, or None. No confidence score is invented.
    """
    height, width = rgb.shape[:2]
    yy, xx = np.mgrid[:height, :width]
    # Ignore the sign's white circular rim and the surrounding background.
    inner = (((xx - (width - 1) / 2) / (width * .4)) ** 2
             + ((yy - (height - 1) / 2) / (height * .4)) ** 2 < 1)
    white = (rgb.min(axis=2) > .65) & (np.ptp(rgb, axis=2) < .23) & inner
    points = _largest_component(white)
    if (len(points) < .03 * height * width
            or len(points) > .35 * height * width
            or len(points) < .85 * int(white.sum())):
        return None

    _, vectors = np.linalg.eigh(np.cov(points.T))
    axis = vectors[:, -1]
    if axis[0] < 0:
        axis = -axis
    if abs(axis[1]) > .3 * abs(axis[0]):
        return None
    along = points @ axis
    across = points @ np.array([-axis[1], axis[0]])
    length, breadth = np.ptp(along), np.ptp(across)
    if breadth == 0 or not 1.4 < length / breadth < 3.8:
        return None

    sections = []
    for index in range(20):
        segment = across[(along >= along.min() + length * index / 20)
                         & (along <= along.min() + length * (index + 1) / 20)]
        sections.append(float(np.ptp(segment)) if len(segment) > 2 else 0.)
    sections = np.asarray(sections)
    head = sections.max()
    broad = np.flatnonzero(sections > .8 * head)
    if not len(broad):
        return None
    head_position = float(broad.mean()) / 19
    if head_position < .4:
        shaft = sections[12:19]
        tip = sections[0]
        class_id = "34"
    elif head_position > .6:
        shaft = sections[1:8]
        tip = sections[-1]
        class_id = "33"
    else:
        return None
    shaft_width = float(np.median(shaft))
    if (shaft_width <= 0 or head < 1.8 * shaft_width
            or np.std(shaft) > .3 * shaft_width or tip > .6 * head):
        return None
    return class_id


def prepare_blue_sign(image):
    """Find an isolated blue sign; return its crop and an optional arrow rule.

    Generic scenes and signs that do not pass the shape checks are left alone.
    All checks use image pixels, never filenames or expected answers.
    """
    preview = image.convert("RGB").copy()
    preview.thumbnail((240, 240), Image.Resampling.BILINEAR)
    rgb = np.asarray(preview, dtype=np.float32) / 255.
    red, green, blue = np.moveaxis(rgb, -1, 0)
    mask = (blue > 1.3 * red) & (blue > 1.05 * green) & (blue > .25)
    points = _largest_component(mask)
    if len(points) < .08 * mask.size:
        return None
    left, top = points.min(axis=0)
    right, bottom = points.max(axis=0) + 1
    width, height = right - left, bottom - top
    if (not .65 < width / height < 1.5
            or width * height < .2 * mask.size
            or len(points) < .4 * width * height):
        return None

    region = mask[top:bottom, left:right]
    margin = max(1, int(min(width, height) * .1))
    corners = [region[:margin, :margin], region[:margin, -margin:],
               region[-margin:, :margin], region[-margin:, -margin:]]
    if np.mean([corner.mean() for corner in corners]) > .25:
        return None

    arrow_class = _horizontal_arrow(rgb[top:bottom, left:right])
    scale_x, scale_y = image.width / preview.width, image.height / preview.height
    padding = .03 * max(width, height)
    box = (max(0, int((left - padding) * scale_x)),
           max(0, int((top - padding) * scale_y)),
           min(image.width, int(np.ceil((right + padding) * scale_x))),
           min(image.height, int(np.ceil((bottom + padding) * scale_y))))
    return {"image": image.crop(box), "box": box, "arrow_class": arrow_class}
