"""Code finds positions; the LLM decides what to do.

detect(jpeg, mode) -> (annotated_jpeg, detections)
  mode "aruco":  ArUco 4x4_50 markers -> id, centre px, corners
  mode "colour": HSV blobs for COLOURS -> name, centre px, area, bbox
  mode "none":   passthrough

Pixel centres are in the camera image (320x240 on the wrist cam). Turning them
into table coordinates needs a fixed survey pose + a homography (later).
"""

import cv2
import numpy as np

# HSV ranges (OpenCV H is 0..179). Tune under venue lighting.
COLOURS: dict[str, list[tuple[tuple[int, int, int], tuple[int, int, int]]]] = {
    "red": [((0, 120, 80), (8, 255, 255)), ((170, 120, 80), (179, 255, 255))],
    "orange": [((9, 140, 120), (22, 255, 255))],
    "yellow": [((23, 100, 120), (35, 255, 255))],
    "green": [((40, 80, 60), (85, 255, 255))],
    "blue": [((95, 120, 60), (130, 255, 255))],
}
DRAW = {"red": (0, 0, 255), "orange": (0, 140, 255), "yellow": (0, 230, 255),
        "green": (0, 200, 0), "blue": (255, 80, 0)}
MIN_AREA = 120  # px², at 320x240

_aruco = cv2.aruco.ArucoDetector(
    cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
    cv2.aruco.DetectorParameters(),
)


def _decode(jpeg: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("could not decode JPEG")
    return img


def detect_aruco(img: np.ndarray) -> list[dict]:
    corners, ids, _ = _aruco.detectMarkers(img)
    out = []
    if ids is not None:
        cv2.aruco.drawDetectedMarkers(img, corners, ids)
        for c, i in zip(corners, ids.flatten()):
            pts = c.reshape(4, 2)
            cx, cy = pts.mean(axis=0)
            out.append({"kind": "aruco", "id": int(i), "cx": float(cx), "cy": float(cy),
                        "corners": pts.round(1).tolist()})
    return out


def detect_colours(img: np.ndarray, colours=None) -> list[dict]:
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    out = []
    for name in colours or COLOURS:
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in COLOURS[name]:
            mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < MIN_AREA:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            m = cv2.moments(cnt)
            cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
            cv2.rectangle(img, (x, y), (x + w, y + h), DRAW[name], 2)
            cv2.putText(img, name, (x, max(10, y - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, DRAW[name], 1)
            out.append({"kind": "colour", "colour": name, "cx": round(cx, 1), "cy": round(cy, 1),
                        "area": int(area), "bbox": [x, y, w, h]})
    out.sort(key=lambda d: -d["area"])
    return out


def detect(jpeg: bytes, mode: str = "none") -> tuple[bytes, list[dict]]:
    if mode == "none":
        return jpeg, []
    img = _decode(jpeg)
    h, w = img.shape[:2]
    cv2.drawMarker(img, (w // 2, h // 2), (255, 255, 255), cv2.MARKER_CROSS, 12, 1)
    dets = detect_aruco(img) if mode == "aruco" else detect_colours(img)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes(), dets
