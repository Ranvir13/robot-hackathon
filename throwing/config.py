"""Throwing-track settings. Every number here is a PLACEHOLDER a human calibrates
(see throwing/README.md). Override any key in throwing/config.json.

Units: mm for positions (world: +X forward, +Y left, +Z up, table z = 0),
rad and rad/s for joints, pixels in the 320x240 wrist image.
"""

import json
from pathlib import Path

CFG_FILE = Path(__file__).parent / "config.json"
LOG_FILE = Path(__file__).parent / "throw_log.json"

DEFAULT_CFG = {
    # ---- taught poses (teach.py) --------------------------------------------
    "pick_view_pose": "pick_view",   # gripper pointing down, cube area in view
    "throw_start_pose": "throw_start",  # wound-up pose holding the cube
    "cup_view_pose": "cup_view",     # camera looking down at the cup
    "drop_pose": "cup_drop",         # gripper right above the cup (fallback drop_shot)

    # ---- pick_cube ----------------------------------------------------------
    "cube_colour": "red",
    "centre_px": [160, 120],         # cube pixel when the gripper is exactly above it
    "px_to_mm": [[0.0, -0.5], [-0.5, 0.0]],  # world (dX, dY) mm per pixel error (ex, ey)
    "recentre_tol_px": 8.0,
    "recentre_max_steps": 8,
    "max_step_mm": 15.0,
    "grasp_z_mm": 25.0,              # tool z when the fingers straddle the cube (>= 20 floor)
    "lift_z_mm": 120.0,
    "gripper_open": 0.8,
    "gripper_closed": 0.0,
    "speed": 0.3,                    # rad/s for every non-throw move (capped at 0.5)
    "speed_slow": 0.15,              # final descent
    "held_min_area_px": 1500,        # a held cube is big in the wrist image ...
    "held_min_cy_frac": 0.55,        # ... below this fraction of the image height ...
    "held_max_dx_px": 70,            # ... and near the horizontal centre
    "pick_dry_run": False,           # True: centre only, no descent / gripper

    # ---- throw --------------------------------------------------------------
    # Joint deltas from throw_start (rad, order: pan, lift, elbow, wrist_flex, roll).
    # SIGNS ARE NOT VERIFIED: watch the first approval preview / dry run.
    "release_delta": [0.0, -0.30, -0.25, -0.20, 0.0],
    "end_delta": [0.0, -0.50, -0.40, -0.35, 0.0],
    "release_gripper_opening": 1.0,
    "hold_gripper_opening": 0.0,
    "allow_fast": False,             # human sets True after a good 0.5 rad/s dry run
    "max_joint_delta": 0.6,          # per-joint limit of release/end vs start (rad)

    # ---- score --------------------------------------------------------------
    "cup_colour": "blue",
    "cup_aruco_id": None,            # int: find the cup by this ArUco tag instead of colour
    "aruco_offset_px": [0, 0],       # cup centre = tag centre + offset (tag next to the cup)
    "cup_radius_px": 35.0,           # used with ArUco (no rim to measure)
    "hit_radius_frac": 0.8,          # cube within this many cup radii of the centre = hit
    "far_dir_px": [0, -1],           # image direction of "farther from the robot" at cup_view
    "left_dir_px": [-1, 0],          # image direction of "robot's left" (+Y) at cup_view

    # ---- learn --------------------------------------------------------------
    "learn_max_speed": 0.5,          # learner never proposes more (raise deliberately, <= 2.5)
    "learn_min_speed": 0.3,
    "speed_step": 0.1,
    "lead_step": 0.05,
    "lead_max": 0.5,
    "pan_step": 0.03,
    "pan_max": 0.3,
    "pan_left_sign": 1,              # +1 if a larger pan_offset sends the shot left (+Y)
    "lead_longer_sign": -1,          # sign of release_lead change that throws farther
}


def load_cfg(path: Path = CFG_FILE, **overrides) -> dict:
    cfg = dict(DEFAULT_CFG)
    if path.exists():
        cfg.update(json.loads(path.read_text()))
    cfg.update(overrides)
    return cfg
