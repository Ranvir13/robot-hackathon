"""Plug the throwing skills into robot_tools.RobotInterface (one import):

    from throwing import tools as throwing_tools
    throwing_tools.register(iface)     # adds pick_cube, throw, drop_shot, score_shot

Specs are appended to robot_tools.SPECS (== robot_tools.TOOLS) so agent.py and
robot_cli.py see them. Every motion goes through iface.approve.
"""

import robot_tools
from robot_tools import _fn
from throwing import learn, pick_cube, score, throw_skill
from throwing.config import LOG_FILE, load_cfg
from throwing.throw_skill import HARD_MAX_SPEED, SAFE_SPEED, ThrowParams

SPECS = [
    _fn("pick_cube", "Pick the small coloured cube from the table: go to pick_view, centre on it "
        "with the camera, grasp, lift, and check the grasp with the camera."),
    _fn("throw", f"Throw the held cube at the cup with one fast swing timed on the robot. "
        f"swing_speed is in rad/s ({SAFE_SPEED} = slow/safe; above that only if enabled by the "
        f"operator, never above {HARD_MAX_SPEED}). Use the values suggested by score_shot.",
        {"swing_speed": {"type": "number", "description": "rad/s"},
         "release_lead": {"type": "number", "description": "0..1, how early the jaw opens"},
         "pan_offset": {"type": "number", "description": "rad, aim left/right"}},
        ["swing_speed", "release_lead", "pan_offset"]),
    _fn("drop_shot", "Fallback: move slowly to the taught pose right above the cup and drop "
        "the held cube in."),
    _fn("score_shot", "Look at the cup from the cup_view pose and score the last throw "
        "(hit / miss-short / miss-long / miss-left / miss-right). Logs it and suggests the "
        "next throw parameters (one knob changed by a bounded step).",
        {"use_llm": {"type": "boolean", "description": "let the OpenAI model pick the knob"}},
        ["use_llm"]),
]
NAMES = {s["name"] for s in SPECS}


def make_params(cfg: dict, swing_speed: float, release_lead: float = 0.0,
                pan_offset: float = 0.0) -> ThrowParams:
    return ThrowParams(
        swing_speed=float(swing_speed), start_pose=cfg["throw_start_pose"],
        release_delta=list(cfg["release_delta"]), end_delta=list(cfg["end_delta"]),
        release_gripper_opening=cfg["release_gripper_opening"],
        hold_gripper_opening=cfg["hold_gripper_opening"], release_lead=float(release_lead),
        pan_offset=float(pan_offset), allow_fast=bool(cfg["allow_fast"]),
        max_joint_delta=min(float(cfg["max_joint_delta"]), 0.6))


def register(iface: robot_tools.RobotInterface, cfg: dict | None = None, log_path=LOG_FILE) -> None:
    cfg = cfg or load_cfg()
    st = {"last_params": None}
    known = {s["name"] for s in robot_tools.SPECS}
    robot_tools.SPECS.extend(s for s in SPECS if s["name"] not in known)
    robot_tools.MOTION |= NAMES

    async def tool_pick_cube() -> dict:
        return await pick_cube.pick_cube(iface.robot, cfg, iface.approve)

    async def tool_throw(swing_speed: float, release_lead: float = 0.0,
                         pan_offset: float = 0.0) -> dict:
        params = make_params(cfg, swing_speed, release_lead, pan_offset)
        r = await throw_skill.throw(iface.robot, params, iface.approve)
        st["last_params"] = params.to_dict()
        return r

    async def tool_drop_shot() -> dict:
        r = await throw_skill.drop_shot(iface.robot, cfg["drop_pose"], iface.approve)
        st["last_params"] = None  # not a throw: nothing to learn from
        return r

    async def tool_score_shot(use_llm: bool = False) -> dict:
        r = await score.score_shot(iface.robot, cfg, iface.approve)
        iface.last_jpeg = r.pop("jpeg")
        out = {"score": r}
        if st["last_params"] is not None:
            log = learn.record(st["last_params"], r, log_path)
            nxt = await learn.suggest(st["last_params"], r, cfg, log=log, use_llm=use_llm)
            out["next"] = {k: nxt["params"][k] for k in learn.KNOBS}
            out["change"], out["change_source"] = nxt["change"], nxt["source"]
            st["last_params"] = None
        return out

    for fn in (tool_pick_cube, tool_throw, tool_drop_shot, tool_score_shot):
        setattr(iface, fn.__name__, fn)
