"""Deterministic cup skills: survey, pick_cup (rim pinch), place_into (nest).

Every motion goes through a robot_skills.Robot method AND an
`approve(name, args, preview) -> bool` callback (robot_tools.ask_terminal shape).
Heights are mm above the table (z = 0). Grasp = pinch the rim from above, one
finger inside the cup, one outside, at `rim_offset_mm` from the cup centre.

Visual re-centre: at hover height the wrist camera sees the cup; the pixel error
e = (cup centre px) - centre_px is turned into a world nudge d = scale * M @ e
(M = px_to_mm, scale = camera distance / z_hover_mm), clamped to max_step_mm.
centre_px is where the cup centre appears when the gripper is exactly at the
pinch XY. All numbers in DEFAULT_CFG are placeholders for a human to calibrate
(see README); override them in stacking/config.json.
"""

import json
import math
from pathlib import Path

import numpy as np

from robot_skills import SPEED_LIMIT, SkillError
from stacking import calibrate, cups

CFG_FILE = Path(__file__).parent / "config.json"
DEFAULT_CFG = {
    "survey_pose": "survey",
    "cup_height_mm": 95.0,          # table -> rim top of one upright cup
    "nest_step_mm": 12.0,           # each nested cup raises the rim this much
    "rim_offset_mm": [-38.0, 0.0],  # pinch XY relative to cup centre (toward the robot)
    "grasp_depth_mm": 12.0,         # fingertips this far below the rim top
    "z_hover_mm": 60.0,             # re-centre this far above the rim (pick)
    "z_carry_mm": 240.0,            # travel height; held cup must clear every rim
    "z_min_mm": 20.0,
    "place_clearance_mm": 15.0,     # held cup bottom this far above the target rim on release
    "gripper_open": 0.7,
    "gripper_closed": 0.05,
    "speed": 0.3,                   # rad/s, capped at robot_skills.SPEED_LIMIT (0.5)
    "speed_slow": 0.15,             # final descents
    "centre_px": [160, 140],        # pick: cup centre pixel when gripper is at the pinch XY
    "place_centre_px": [160, 100],  # place: target centre pixel at carry height
    "px_to_mm": [[0.0, -0.5], [-0.5, 0.0]],  # world (dX, dY) mm per pixel error (ex, ey)
    "recentre_tol_px": 6.0,
    "recentre_max_steps": 6,
    "max_step_mm": 10.0,
    "place_recentre": True,
    "grasp_region": [0.2, 0.6, 0.8, 1.0],  # image fractions x0,y0,x1,y1 where a held cup shows
    "grasp_fill_min": 0.5,
    "match_px": 30.0,               # re-detection matching radius (survey image)
    "dry_run": False,               # True: hover + re-centre only, no descent, no gripper
}


class NotApproved(SkillError):
    pass


def load_cfg(path: Path = CFG_FILE, **overrides) -> dict:
    cfg = dict(DEFAULT_CFG)
    if path.exists():
        cfg.update(json.loads(path.read_text()))
    cfg.update(overrides)
    return cfg


def rim_z(cfg: dict, stack_n: int = 1) -> float:
    return cfg["cup_height_mm"] + (stack_n - 1) * cfg["nest_step_mm"]


# ---- approved motion primitives ---------------------------------------------
async def tool_mm(robot) -> list[float]:
    st = await robot.state()
    if st.tool is None:
        raise SkillError("no tool pose available")
    return [v * 1000 for v in st.tool.position]


async def move_xyz(robot, approve, xyz_mm, cfg, why: str, slow: bool = False) -> None:
    if xyz_mm[2] < max(cfg["z_min_mm"], 20.0):
        raise SkillError(f"{why}: z={xyz_mm[2]:.0f} mm is below the {cfg['z_min_mm']} mm floor")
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


async def goto_pose(robot, name: str, cfg, approve) -> None:
    speed = min(cfg["speed"], SPEED_LIMIT)
    preview = await robot.preview_pose(name, speed)
    if not await approve("move_to_pose", {"name": name, "speed": preview["speed"]}, preview):
        raise NotApproved(f"move to {name}: not approved by the operator")
    await robot.move_to_pose(name, preview["speed"], expected_revision=preview["revision"])


# ---- survey -----------------------------------------------------------------
async def survey(robot, cfg, approve, cal=None) -> tuple[list[dict], bytes]:
    """Go to the survey pose, take a picture, return (cups, jpeg)."""
    await goto_pose(robot, cfg["survey_pose"], cfg, approve)
    jpeg = await robot.get_wrist_jpeg()
    cal = cal if cal is not None else calibrate.load()
    return cups.detect_cups(jpeg, cal, rim_height_mm=cfg["cup_height_mm"]), jpeg


# ---- visual re-centre -------------------------------------------------------
async def recentre(robot, approve, cfg, colour: str, centre_px, rim_z_mm: float,
                   ignore=None) -> dict:
    """Nudge in XY until the `colour` cup centre sits on centre_px. Z is kept."""
    M = np.array(cfg["px_to_mm"], float)
    err = None
    for step in range(cfg["recentre_max_steps"] + 1):
        jpeg = await robot.get_wrist_jpeg()
        blob = cups.nearest_blob(jpeg, colour, centre_px, ignore)
        if blob is None:
            return {"ok": False, "reason": f"{colour} cup not visible in close-up", "steps": step}
        err = (blob["px"] - centre_px[0], blob["py"] - centre_px[1])
        if math.hypot(*err) <= cfg["recentre_tol_px"]:
            return {"ok": True, "steps": step, "err_px": [round(e, 1) for e in err]}
        if step == cfg["recentre_max_steps"]:
            break
        cur = await tool_mm(robot)
        scale = max(cur[2] - rim_z_mm, 10.0) / cfg["z_hover_mm"]
        d = np.clip(scale * M @ np.array(err), -cfg["max_step_mm"], cfg["max_step_mm"])
        await move_xyz(robot, approve, [cur[0] + d[0], cur[1] + d[1], cur[2]], cfg,
                       f"re-centre on {colour} (err {err[0]:+.0f},{err[1]:+.0f} px)")
    return {"ok": False, "reason": "re-centre did not converge",
            "err_px": [round(e, 1) for e in err]}


def _ignore_box(cfg, jpeg_shape=(240, 320)) -> tuple:
    h, w = jpeg_shape
    x0, y0, x1, y1 = cfg["grasp_region"]
    return (x0 * w, y0 * h, x1 * w, y1 * h)


# ---- skills -----------------------------------------------------------------
async def pick_cup(robot, cup: dict, cfg: dict, approve, stack_n: int = 1) -> dict:
    """Pinch the rim of `cup` (needs cup['table_xy_mm']) and lift it to carry height."""
    try:
        if not cup.get("table_xy_mm"):
            raise SkillError("cup has no table position (run stacking.calibrate first)")
        rz = rim_z(cfg, stack_n)
        x = cup["table_xy_mm"][0] + cfg["rim_offset_mm"][0]
        y = cup["table_xy_mm"][1] + cfg["rim_offset_mm"][1]
        hover = rz + cfg["z_hover_mm"]
        await move_xyz(robot, approve, [x, y, cfg["z_carry_mm"]], cfg, f"above {cup['id']}")
        await move_xyz(robot, approve, [x, y, hover], cfg, f"hover over {cup['id']}")
        rc = await recentre(robot, approve, cfg, cup["colour"], cfg["centre_px"], rz)
        if not rc["ok"]:
            await move_xyz(robot, approve, [*(await tool_mm(robot))[:2], cfg["z_carry_mm"]], cfg,
                           "back up after failed re-centre")
            return {"ok": False, "reason": rc["reason"], "recentre": rc}
        x, y, _ = await tool_mm(robot)
        if cfg["dry_run"]:
            await move_xyz(robot, approve, [x, y, cfg["z_carry_mm"]], cfg, "dry run: back up")
            return {"ok": True, "dry_run": True, "recentre": rc, "pinch_xy_mm": [round(x), round(y)]}
        await set_gripper(robot, approve, cfg["gripper_open"], "open for rim")
        await move_xyz(robot, approve, [x, y, rz - cfg["grasp_depth_mm"]], cfg,
                       f"descend onto {cup['id']} rim", slow=True)
        await set_gripper(robot, approve, cfg["gripper_closed"], f"pinch {cup['id']}")
        await move_xyz(robot, approve, [x, y, cfg["z_carry_mm"]], cfg, f"lift {cup['id']}")
        fill = cups.colour_fill(await robot.get_wrist_jpeg(), cup["colour"], cfg["grasp_region"])
        if fill < cfg["grasp_fill_min"]:
            await set_gripper(robot, approve, cfg["gripper_open"], "release failed grasp")
            return {"ok": False, "reason": f"grasp not seen (fill {fill:.2f})", "fill": fill}
        return {"ok": True, "fill": round(fill, 2), "recentre": rc}
    except NotApproved:
        raise
    except SkillError as e:
        return {"ok": False, "reason": str(e)}


async def place_into(robot, target: dict, cfg: dict, approve, held_colour: str,
                     target_stack_n: int = 1) -> dict:
    """Carry the held cup over `target` (a cup or stack), lower it to just above the
    rim, release, and lift. The cup funnels in (tolerant to ~10-15 mm)."""
    try:
        if not target.get("table_xy_mm"):
            raise SkillError("target has no table position")
        rz = rim_z(cfg, target_stack_n)
        x = target["table_xy_mm"][0] + cfg["rim_offset_mm"][0]
        y = target["table_xy_mm"][1] + cfg["rim_offset_mm"][1]
        release_z = rz + cfg["place_clearance_mm"] + cfg["cup_height_mm"] - cfg["grasp_depth_mm"]
        if release_z > cfg["z_carry_mm"]:
            raise SkillError(f"stack too tall: release z {release_z:.0f} > carry z {cfg['z_carry_mm']}")
        await move_xyz(robot, approve, [x, y, cfg["z_carry_mm"]], cfg, f"carry over {target['id']}")
        rc = {"ok": False, "reason": "skipped"}
        if cfg["place_recentre"]:
            rc = await recentre(robot, approve, cfg, target["colour"], cfg["place_centre_px"], rz,
                                ignore=_ignore_box(cfg))
            # not fatal: the survey position is usually within the cup's funnel tolerance
        x, y, _ = await tool_mm(robot)
        if cfg["dry_run"]:
            return {"ok": True, "dry_run": True, "recentre": rc}
        await move_xyz(robot, approve, [x, y, release_z], cfg, f"lower into {target['id']}", slow=True)
        await set_gripper(robot, approve, cfg["gripper_open"], "release into target")
        await move_xyz(robot, approve, [x, y, cfg["z_carry_mm"]], cfg, "lift clear")
        return {"ok": True, "recentre": rc}
    except NotApproved:
        raise
    except SkillError as e:
        return {"ok": False, "reason": str(e)}


async def calibrate_gains(robot, approve, cfg, colour: str, rim_z_mm: float,
                          step_mm: float = 8.0) -> dict:
    """Human-run helper: from hover above a cup, nudge +X then +Y, measure the pixel
    shift and return the px_to_mm matrix (and the cup pixel = candidate centre_px)."""
    def px(jpeg):
        b = cups.nearest_blob(jpeg, colour, cfg["centre_px"])
        if b is None:
            raise SkillError(f"{colour} cup not visible")
        return np.array([b["px"], b["py"]])

    x, y, z = await tool_mm(robot)
    p0 = px(await robot.get_wrist_jpeg())
    cols = []
    for dx, dy in ((step_mm, 0), (0, step_mm)):
        await move_xyz(robot, approve, [x + dx, y + dy, z], cfg, "gain calibration nudge")
        cols.append((px(await robot.get_wrist_jpeg()) - p0) / step_mm)
        await move_xyz(robot, approve, [x, y, z], cfg, "gain calibration back")
    J = np.column_stack(cols)  # px per mm of gripper motion
    # moving the gripper by d shifts the cup pixel by J d; to cancel error e: d = -J^-1 e
    scale = max(z - rim_z_mm, 10.0) / cfg["z_hover_mm"]
    M = -np.linalg.inv(J) / scale
    return {"px_to_mm": np.round(M, 3).tolist(), "cup_px": p0.round(1).tolist(),
            "px_per_mm": np.round(J, 3).tolist()}
