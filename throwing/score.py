"""Score a throw from the cup_view image: hit / miss-short / miss-long / miss-left /
miss-right (or no_cup / no_cube when something is not visible).

The cup is found by colour (largest blob, rim circle via minEnclosingCircle) or by
an ArUco tag (cfg["cup_aruco_id"]; cup centre = tag centre + aruco_offset_px).
The cube is the largest blob of cfg["cube_colour"]. Its offset from the cup centre
is projected on far_dir_px / left_dir_px (image directions of "farther" and
"robot's left" at the cup_view pose, set by a human).
"""

import math

import cv2
import numpy as np

import vision
from robot_skills import SPEED_LIMIT, SkillError
from throwing.throw_skill import NotApproved

RESULTS = ("hit", "miss-short", "miss-long", "miss-left", "miss-right", "no_cup", "no_cube")


def to_bgr(image) -> np.ndarray:
    if isinstance(image, (bytes, bytearray)):
        img = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("could not decode JPEG")
        return img
    return image


def blobs(img: np.ndarray, colour: str, min_area: float = 120) -> list[dict]:
    """Colour blobs, biggest first: centre (cx, cy), area, enclosing radius."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in vision.COLOURS[colour]:
        mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        m = cv2.moments(cnt)
        (ex, ey), r = cv2.minEnclosingCircle(cnt)
        out.append({"cx": m["m10"] / m["m00"], "cy": m["m01"] / m["m00"], "area": float(area),
                    "ex": float(ex), "ey": float(ey), "radius": float(r)})
    return sorted(out, key=lambda b: -b["area"])


def find_cup(img: np.ndarray, cfg: dict) -> dict | None:
    if cfg.get("cup_aruco_id") is not None:
        for m in vision.detect_aruco(img.copy()):
            if m["id"] == int(cfg["cup_aruco_id"]):
                ox, oy = cfg["aruco_offset_px"]
                return {"cx": m["cx"] + ox, "cy": m["cy"] + oy,
                        "radius": float(cfg["cup_radius_px"]), "by": "aruco"}
        return None
    found = blobs(img, cfg["cup_colour"], min_area=300)
    if not found:
        return None
    b = found[0]
    # rim seen from above: the enclosing circle centre is better than the
    # centroid when the cube hides part of the ring
    return {"cx": b["ex"], "cy": b["ey"], "radius": b["radius"], "by": "colour"}


def classify(cube_xy, cup: dict, cfg: dict) -> dict:
    d = np.array(cube_xy, float) - np.array([cup["cx"], cup["cy"]], float)
    far = np.array(cfg["far_dir_px"], float)
    left = np.array(cfg["left_dir_px"], float)
    far /= np.linalg.norm(far)
    left /= np.linalg.norm(left)
    along, lateral = float(d @ far), float(d @ left)
    r = max(cup["radius"], 1.0)
    dist = math.hypot(*d) / r
    if dist <= cfg["hit_radius_frac"]:
        result = "hit"
    elif abs(along) >= abs(lateral):
        result = "miss-long" if along > 0 else "miss-short"
    else:
        result = "miss-left" if lateral > 0 else "miss-right"
    return {"result": result, "along_radii": round(along / r, 2),
            "left_radii": round(lateral / r, 2), "dist_radii": round(dist, 2)}


def score_image(jpeg, cfg: dict) -> dict:
    img = to_bgr(jpeg)
    cup = find_cup(img, cfg)
    if cup is None:
        return {"result": "no_cup"}
    cubes = blobs(img, cfg["cube_colour"])
    cup_px = [round(cup["cx"], 1), round(cup["cy"], 1)]
    if not cubes:
        # not visible: maybe hidden deep in the cup, maybe out of view -> ask a human
        return {"result": "no_cube", "cup_px": cup_px}
    c = cubes[0]
    return {**classify((c["cx"], c["cy"]), cup, cfg), "cup_px": cup_px,
            "cube_px": [round(c["cx"], 1), round(c["cy"], 1)], "cup_by": cup["by"]}


async def score_shot(robot, cfg: dict, approve, *, speed: float = 0.3) -> dict:
    """Move to the taught cup_view pose (approved) and score the image."""
    name = cfg["cup_view_pose"]
    preview = await robot.preview_pose(name, min(speed, SPEED_LIMIT))
    if not await approve("move_to_pose", {"name": name, "speed": preview["speed"],
                                          "why": "look at the cup"}, preview):
        raise NotApproved("score_shot: move not approved by the operator")
    await robot.move_to_pose(name, preview["speed"], expected_revision=preview["revision"])
    jpeg = await robot.get_wrist_jpeg()
    try:
        return {**score_image(jpeg, cfg), "jpeg": jpeg}
    except ValueError as e:
        raise SkillError(str(e)) from e
