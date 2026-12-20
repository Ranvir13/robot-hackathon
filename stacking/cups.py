"""Find paper cups (seen from above) in a wrist-camera image.

Colour blob (vision.COLOURS HSV ranges) + rim circle (cv2.HoughCircles) fusion:
the colour says WHICH cup, the Hough circle (when one matches) gives a tighter
rim centre and radius. Pure OpenCV, no LLM.

    cups = detect_cups(jpeg_or_bgr, cal=calibrate.load(), rim_height_mm=95)
    # [{id: "red1", colour, px, py, radius_px, rim: bool, table_xy_mm: [x, y] | None}, ...]
"""

import math

import cv2
import numpy as np

import vision
from stacking import calibrate

MIN_AREA = 150          # px² at 320x240
MIN_CIRCULARITY = 0.55  # blob area / enclosing-circle area (cups seen from above ~0.8-1)


def to_bgr(image) -> np.ndarray:
    if isinstance(image, (bytes, bytearray)):
        img = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("could not decode JPEG")
        return img
    return image


def colour_mask(img: np.ndarray, colour: str) -> np.ndarray:
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in vision.COLOURS[colour]:
        mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
    k = np.ones((5, 5), np.uint8)
    return cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k), cv2.MORPH_OPEN, k)


def colour_blobs(img: np.ndarray, colours=None, ignore=None) -> list[dict]:
    """Colour blobs. ignore = (x0, y0, x1, y1) pixel box blanked first (e.g. the held cup)."""
    out = []
    for name in colours or vision.COLOURS:
        mask = colour_mask(img, name)
        if ignore:
            x0, y0, x1, y1 = (int(v) for v in ignore)
            mask[y0:y1 + 1, x0:x1 + 1] = 0
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < MIN_AREA:
                continue
            (cx, cy), r = cv2.minEnclosingCircle(cnt)
            m = cv2.moments(cnt)
            mx, my = m["m10"] / m["m00"], m["m01"] / m["m00"]
            out.append({"colour": name, "px": mx, "py": my, "radius_px": r,
                        "circularity": area / (math.pi * r * r), "area": area})
    return out


def rim_circles(img: np.ndarray) -> list[tuple[float, float, float]]:
    gray = cv2.medianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 5)
    c = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=15, param1=100, param2=28,
                         minRadius=8, maxRadius=min(gray.shape) // 2)
    return [] if c is None else [tuple(map(float, v)) for v in c[0]]


def _fuse(blob: dict, circles) -> dict:
    best = None
    for x, y, r in circles:
        d = math.hypot(x - blob["px"], y - blob["py"])
        if d < 0.2 * blob["radius_px"] and 0.8 < r / blob["radius_px"] < 1.25:
            if best is None or d < best[0]:
                best = (d, x, y, r)
    if best:
        _, x, y, r = best
        return {**blob, "px": x, "py": y, "radius_px": r, "rim": True}
    return {**blob, "rim": False}


def detect_cups(image, cal: dict | None = None, rim_height_mm: float = 0.0,
                colours=None) -> list[dict]:
    img = to_bgr(image)
    circles = rim_circles(img)
    cups = []
    for blob in colour_blobs(img, colours):
        cup = _fuse(blob, circles)
        if not cup["rim"] and cup["circularity"] < MIN_CIRCULARITY:
            continue
        cups.append(cup)
    cups.sort(key=lambda c: (c["colour"], round(c["py"] / 20), c["px"]))
    out, counts = [], {}
    for c in cups:
        counts[c["colour"]] = counts.get(c["colour"], 0) + 1
        xy = None
        if cal:
            xy = calibrate.parallax_correct(calibrate.pixel_to_table(c["px"], c["py"], cal),
                                            rim_height_mm, cal)
            xy = [round(xy[0], 1), round(xy[1], 1)]
        out.append({"id": f"{c['colour']}{counts[c['colour']]}", "colour": c["colour"],
                    "px": round(c["px"], 1), "py": round(c["py"], 1),
                    "radius_px": round(c["radius_px"], 1), "rim": c["rim"], "table_xy_mm": xy})
    return out


def nearest_blob(image, colour: str, near_px, ignore=None) -> dict | None:
    """Close-up view: the `colour` blob closest to `near_px` (no circularity filter:
    a cup close to the camera is often cut off by the image edge)."""
    blobs = colour_blobs(to_bgr(image), [colour], ignore)
    if not blobs:
        return None
    return min(blobs, key=lambda b: math.hypot(b["px"] - near_px[0], b["py"] - near_px[1]))


def colour_fill(image, colour: str, region) -> float:
    """Fraction of `region` (x0, y0, x1, y1 as 0..1 fractions) covered by `colour`."""
    img = to_bgr(image)
    h, w = img.shape[:2]
    x0, y0, x1, y1 = int(region[0] * w), int(region[1] * h), int(region[2] * w), int(region[3] * h)
    roi = colour_mask(img, colour)[y0:y1, x0:x1]
    return float((roi > 0).mean()) if roi.size else 0.0


def match_cups(expected: list[dict], seen: list[dict], max_px: float = 30.0) -> dict[str, dict]:
    """Greedy nearest-neighbour match (same colour, within max_px) of expected cups
    (with their old ids) to a fresh detection. Returns {old_id: new_detection}."""
    pairs = sorted(
        (math.hypot(e["px"] - s["px"], e["py"] - s["py"]), i, j)
        for i, e in enumerate(expected) for j, s in enumerate(seen)
        if e["colour"] == s["colour"]
    )
    used_e, used_s, out = set(), set(), {}
    for d, i, j in pairs:
        if d > max_px or i in used_e or j in used_s:
            continue
        used_e.add(i)
        used_s.add(j)
        out[expected[i]["id"]] = seen[j]
    return out


def annotate(image, cups: list[dict]) -> bytes:
    img = to_bgr(image).copy()
    for c in cups:
        col = vision.DRAW.get(c["colour"], (255, 255, 255))
        cv2.circle(img, (int(c["px"]), int(c["py"])), int(c["radius_px"]), col, 2)
        cv2.putText(img, c["id"], (int(c["px"]) - 12, int(c["py"]) + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    return cv2.imencode(".jpg", img)[1].tobytes()
