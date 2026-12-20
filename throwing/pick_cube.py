"""Deterministic pick of a small coloured cube from the table.

pick_view pose -> find the cube (vision.detect_colours) -> centre it with small
move_to_xyz nudges -> descend -> close -> lift -> camera check.

Centring is a proportional controller: pixel error e = cube_px - centre_px,
world nudge d = px_to_mm @ e (mm), clamped to max_step_mm (<= 15) per axis,
at most recentre_max_steps (<= 8) steps. The sign/scale/axis mapping in
px_to_mm and centre_px are unknown until a human calibrates them (README).
"""

import numpy as np

import vision
from robot_skills import SPEED_LIMIT, SkillError
from throwing.score import to_bgr
from throwing.throw_skill import NotApproved

MAX_STEP_MM = 15.0
MAX_STEPS = 8


async def tool_mm(robot) -> list[float]:
    st = await robot.state()
    if st.tool is None:
        raise SkillError("no tool pose available")
    return [v * 1000 for v in st.tool.position]


async def move_xyz(robot, approve, xyz_mm, cfg, why: str, slow: bool = False) -> None:
    if xyz_mm[2] < 20.0:
        raise SkillError(f"{why}: z={xyz_mm[2]:.0f} mm is below the 20 mm floor")
    speed = min(cfg["speed_slow" if slow else "speed"], SPEED_LIMIT)
    cur = await tool_mm(robot)
    target = [round(float(v), 1) for v in xyz_mm]
    if not await approve("move_to_xyz", {"xyz_mm": target, "speed": speed, "why": why},
                         {"from_mm": [round(v) for v in cur], "target_mm": [round(v) for v in target]}):
        raise NotApproved(f"{why}: not approved by the operator")
    await robot.move_to_xyz([v / 1000 for v in target], speed=speed)


async def set_gripper(robot, approve, opening: float, why: str) -> None:
    if not await approve("gripper", {"opening": opening, "why": why}, None):
        raise NotApproved(f"{why}: not approved by the operator")
    await robot.gripper(opening)


async def goto_pose(robot, approve, name: str, cfg) -> None:
    preview = await robot.preview_pose(name, min(cfg["speed"], SPEED_LIMIT))
    if not await approve("move_to_pose", {"name": name, "speed": preview["speed"]}, preview):
        raise NotApproved(f"move to {name}: not approved by the operator")
    await robot.move_to_pose(name, preview["speed"], expected_revision=preview["revision"])


def find_cube(jpeg, colour: str) -> dict | None:
    img = to_bgr(jpeg)
    dets = vision.detect_colours(img, [colour])
    return dets[0] if dets else None


def holding_cube(jpeg, cfg: dict) -> dict:
    """A held cube is a big blob near the bottom centre of the wrist image."""
    img = to_bgr(jpeg)
    h, w = img.shape[:2]
    b = find_cube(img, cfg["cube_colour"])
    if b is None:
        return {"holding": False, "reason": "cube colour not visible"}
    ok = (b["area"] >= cfg["held_min_area_px"] and b["cy"] >= cfg["held_min_cy_frac"] * h
          and abs(b["cx"] - w / 2) <= cfg["held_max_dx_px"])
    return {"holding": bool(ok), "area": b["area"], "px": [b["cx"], b["cy"]]}


async def centre_on_cube(robot, approve, cfg) -> dict:
    M = np.array(cfg["px_to_mm"], float)
    c = np.array(cfg["centre_px"], float)
    max_step = min(cfg["max_step_mm"], MAX_STEP_MM)
    n = min(int(cfg["recentre_max_steps"]), MAX_STEPS)
    err = None
    for step in range(n + 1):
        b = find_cube(await robot.get_wrist_jpeg(), cfg["cube_colour"])
        if b is None:
            return {"ok": False, "reason": f"no {cfg['cube_colour']} cube in view", "steps": step}
        err = np.array([b["cx"], b["cy"]]) - c
        if np.hypot(*err) <= cfg["recentre_tol_px"]:
            return {"ok": True, "steps": step, "err_px": err.round(1).tolist()}
        if step == n:
            break
        d = np.clip(M @ err, -max_step, max_step)
        x, y, z = await tool_mm(robot)
        await move_xyz(robot, approve, [x + d[0], y + d[1], z], cfg,
                       f"centre on cube (err {err[0]:+.0f},{err[1]:+.0f} px)")
    return {"ok": False, "reason": "centring did not converge", "err_px": err.round(1).tolist()}


async def pick_cube(robot, cfg: dict, approve) -> dict:
    try:
        await goto_pose(robot, approve, cfg["pick_view_pose"], cfg)
        rc = await centre_on_cube(robot, approve, cfg)
        if not rc["ok"]:
            return {"ok": False, "reason": rc["reason"], "centre": rc}
        x, y, z0 = await tool_mm(robot)
        if cfg["pick_dry_run"]:
            return {"ok": True, "dry_run": True, "centre": rc, "xy_mm": [round(x), round(y)]}
        await set_gripper(robot, approve, cfg["gripper_open"], "open for cube")
        await move_xyz(robot, approve, [x, y, cfg["grasp_z_mm"]], cfg, "descend to cube", slow=True)
        await set_gripper(robot, approve, cfg["gripper_closed"], "grip cube")
        await move_xyz(robot, approve, [x, y, max(cfg["lift_z_mm"], cfg["grasp_z_mm"])], cfg,
                       "lift cube")
        check = holding_cube(await robot.get_wrist_jpeg(), cfg)
        if not check["holding"]:
            await set_gripper(robot, approve, cfg["gripper_open"], "release failed grasp")
            return {"ok": False, "reason": "grasp not seen by camera", "check": check}
        return {"ok": True, "centre": rc, "check": check}
    except NotApproved:
        raise
    except (SkillError, ValueError) as e:
        return {"ok": False, "reason": str(e)}

