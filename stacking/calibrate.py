"""Survey-pose homography: wrist-camera pixels -> table XY (mm).

The arm sits at the taught `survey` pose (camera looking down at the table).
Four ArUco markers (DICT_4X4_50, ids 0-3) lie flat on the table. Their pixel
centres come from one survey image; their table XY comes from hand-guiding the
gripper tip onto each marker centre and reading tool_mm from the arm state.

    from stacking import calibrate
    cal = calibrate.load()                 # None if not calibrated yet
    x, y = calibrate.pixel_to_table(px, py, cal)

Human-run CLI (connects to the robot -- never run by agents/tests):
    uv run python -m stacking.calibrate             # guided flow
    uv run python -m stacking.calibrate --typed     # type marker XY instead of hand-guiding
"""

import asyncio
import json
from pathlib import Path

import cv2
import numpy as np

CAL_FILE = Path(__file__).parent / "calibration.json"
MARKER_IDS = (0, 1, 2, 3)


def compute_homography(pairs: list) -> tuple[np.ndarray, dict]:
    """pairs: [((px, py), (x_mm, y_mm)), ...] (>= 4). Returns H and an error report in mm."""
    if len(pairs) < 4:
        raise ValueError(f"need >= 4 point pairs, got {len(pairs)}")
    src = np.array([p for p, _ in pairs], np.float64)
    dst = np.array([t for _, t in pairs], np.float64)
    H, _ = cv2.findHomography(src, dst, 0)  # all points (only 4-8 of them, no RANSAC)
    if H is None:
        raise ValueError("findHomography failed (points collinear or duplicated?)")
    proj = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H).reshape(-1, 2)
    err = np.linalg.norm(proj - dst, axis=1)
    report = {"per_point_mm": [round(float(e), 2) for e in err],
              "rms_mm": round(float(np.sqrt((err ** 2).mean())), 2),
              "max_mm": round(float(err.max()), 2)}
    return H, report


def save(H: np.ndarray, pairs: list, report: dict, survey_tool_mm=None,
         camera_mm=None, path: Path = CAL_FILE) -> dict:
    """camera_mm: approximate camera XYZ at the survey pose (for rim-height parallax)."""
    cal = {"H": np.asarray(H).tolist(), "pairs": [[list(p), list(t)] for p, t in pairs],
           "report": report, "survey_tool_mm": survey_tool_mm, "camera_mm": camera_mm}
    path.write_text(json.dumps(cal, indent=2))
    return cal


def load(path: Path = CAL_FILE) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def pixel_to_table(px: float, py: float, cal: dict) -> tuple[float, float]:
    """Pixel in the survey image -> point on the table plane (z = 0), mm."""
    pt = cv2.perspectiveTransform(np.array([[[px, py]]], np.float64), np.array(cal["H"]))
    return float(pt[0, 0, 0]), float(pt[0, 0, 1])


def table_to_pixel(x: float, y: float, cal: dict) -> tuple[float, float]:
    Hinv = np.linalg.inv(np.array(cal["H"]))
    pt = cv2.perspectiveTransform(np.array([[[x, y]]], np.float64), Hinv)
    return float(pt[0, 0, 0]), float(pt[0, 0, 1])


def parallax_correct(xy: tuple[float, float], height_mm: float, cal: dict) -> tuple[float, float]:
    """H maps rays onto the table plane, but a cup rim is `height_mm` above it: the true
    point lies on the same camera ray, pulled toward the camera's foot point.
    Needs cal["camera_mm"]; without it, returns xy unchanged."""
    cam = cal.get("camera_mm")
    if not cam or height_mm <= 0 or cam[2] <= height_mm:
        return xy
    f = (cam[2] - height_mm) / cam[2]
    return cam[0] + (xy[0] - cam[0]) * f, cam[1] + (xy[1] - cam[1]) * f


def marker_pixels(img: np.ndarray) -> dict[int, tuple[float, float]]:
    import vision

    return {d["id"]: (d["cx"], d["cy"]) for d in vision.detect_aruco(img.copy())
            if d["id"] in MARKER_IDS}


# ---- human-run CLI (connects to the real robot) ------------------------------
async def _cli(typed: bool, camera_offset_mm: list[float]) -> None:
    from robot_skills import Robot
    from robot_tools import ask_terminal

    from stacking import skills

    cfg = skills.load_cfg()
    async with Robot() as robot:
        await robot.enable()
        await skills.goto_pose(robot, cfg["survey_pose"], cfg, ask_terminal)
        st = await robot.state()
        survey_tool = [round(v * 1000, 1) for v in st.tool.position]
        img = cv2.imdecode(np.frombuffer(await robot.get_wrist_jpeg(), np.uint8), cv2.IMREAD_COLOR)
        cv2.imwrite(str(Path(__file__).parent / "survey_calibration.jpg"), img)
        px = marker_pixels(img)
        print(f"markers seen: {sorted(px)}  (need {list(MARKER_IDS)})")
        missing = [i for i in MARKER_IDS if i not in px]
        if missing:
            raise SystemExit(f"markers {missing} not visible from the survey pose; move them and retry")
        pairs = []
        for i in MARKER_IDS:
            if typed:
                xy = [float(v) for v in input(f"marker {i} table x,y in mm: ").split(",")]
            else:
                input(f"Put the arm in Manual (console: 'Disable in place'), guide the gripper tip "
                      f"onto the centre of marker {i}, then press Enter ")
                tool = (await robot.state()).tool.position
                xy = [tool[0] * 1000, tool[1] * 1000]
                print(f"   marker {i}: {xy[0]:.1f}, {xy[1]:.1f} mm")
            pairs.append((px[i], tuple(xy)))
        H, report = compute_homography(pairs)
        camera = [survey_tool[k] + camera_offset_mm[k] for k in range(3)]
        save(H, pairs, report, survey_tool_mm=survey_tool, camera_mm=camera)
        print(f"saved {CAL_FILE}\nreprojection error: {report}")
        if report["max_mm"] > 5:
            print("WARNING: > 5 mm error. Re-check marker XY readings before trusting this.")


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Survey homography calibration (moves the arm!)")
    ap.add_argument("--typed", action="store_true", help="type marker XY instead of hand-guiding")
    ap.add_argument("--camera-offset", default="0,0,50",
                    help="camera position relative to the tool point at survey, mm (x,y,z)")
    a = ap.parse_args()
    asyncio.run(_cli(a.typed, [float(v) for v in a.camera_offset.split(",")]))


if __name__ == "__main__":
    main()
