"""Taught-spot cup stacking: the reliable path (no calibration, works with white cups).

Spots are tape marks on the table (default L, M, R). For each spot two joint poses are
taught by hand (poses.json):
    grip_<S>   fingers around the rim of an upright cup on S (one finger inside)
    above_<S>  same place, fingertips ~12 cm above the rim (a held cup clears other rims)
Optional: home.

    pick_spot(S):  open -> above_S -> grip_S (slow) -> close -> above_S
    drop_on(S):    above_S -> open (held cup drops and nests into the cup on S) -> close a bit
    stack_spots(target): pick every other occupied spot and drop it on target

Every motion goes through iface.approve (lease on the skill server, y/N in the CLI).
"""

import asyncio
import os

import robot_tools
from robot_skills import SkillError, load_poses

SPOTS = ["L", "M", "R"]
SPEED = 0.35        # rad/s for travel (cap 0.5)
SPEED_SLOW = 0.2    # rad/s for the last move onto the rim
OPEN, CLOSED = 0.7, 0.05
VERIFY = os.environ.get("SPOTS_VERIFY", "1") != "0"   # GPT checks each lift (side camera)
RETRIES = 1                                            # re-grip once if the check says no

SPECS = [
    robot_tools._fn("pick_spot", "Pick the top cup standing on a taught table spot by its rim, "
                    "and lift it to carry height. Motion.",
                    {"spot": {"type": "string", "enum": SPOTS}}, ["spot"]),
    robot_tools._fn("drop_on", "Carry the held cup over a spot and release it so it nests into "
                    "the cup there. Motion.", {"spot": {"type": "string", "enum": SPOTS}}, ["spot"]),
    robot_tools._fn("stack_spots", "Stack every cup onto one spot (pick each other spot, drop on "
                    "target). Motion.", {"target": {"type": "string", "enum": SPOTS}}, ["target"]),
    robot_tools._fn("spot_status", "Which spots are taught, how many cups each holds, and what "
                    "the gripper is holding.", {}, []),
]
NAMES = {s["name"] for s in SPECS}


def taught_spots() -> list[str]:
    poses = load_poses()
    return [s for s in SPOTS if f"grip_{s}" in poses and f"above_{s}" in poses]


def register(iface: robot_tools.RobotInterface) -> None:
    known = {s["name"] for s in robot_tools.SPECS}
    robot_tools.SPECS.extend(s for s in SPECS if s["name"] not in known)
    robot_tools.MOTION |= NAMES - {"spot_status"}
    st = iface.spot_state = {"count": {s: 1 for s in SPOTS}, "holding": None}

    def _spot(s: str) -> str:
        s = str(s).upper().strip()
        if s not in taught_spots():
            raise SkillError(f"spot {s!r} not taught; taught: {', '.join(taught_spots()) or '-'}")
        return s

    async def pose(name: str, speed: float = SPEED) -> None:
        await iface._approved("move_to_pose", {"name": name, "speed": speed})
        await iface.robot.move_to_pose(name, speed)

    async def grip(opening: float, why: str) -> None:
        await iface._approved("gripper", {"opening": opening, "why": why})
        await iface.robot.gripper(opening)

    def narrate(text: str) -> None:
        """Fire-and-forget commentary if the caller installed iface.narrate."""
        fn = getattr(iface, "narrate", None)
        if fn:
            fn(text)

    async def verify() -> dict:
        if os.environ.get("SPOTS_VERIFY", "1") == "0":
            return {"holding": True, "detail": "not checked"}
        try:
            return await iface.tool_check_grasp()
        except Exception as e:  # vision down: don't block the demo
            return {"holding": True, "detail": f"check skipped: {e}"}

    async def tool_pick_spot(spot: str) -> dict:
        s = _spot(spot)
        last = None
        for attempt in range(RETRIES + 1):
            r = await _pick_once(s)
            last = await verify()
            if last["holding"]:
                narrate(f"Got the cup from {s}.")
                st["holding"], st["count"][s] = s, st["count"][s] - 1
                return {**r, "verified": last["detail"], "attempts": attempt + 1}
            narrate("Missed it. Let me try that again." if attempt < RETRIES else "No luck.")
            await grip(OPEN, "release missed grasp")
            await pose(f"above_{s}")
        raise SkillError(f"grasp failed on {s} after {RETRIES + 1} tries: {last['detail']}")

    async def _pick_once(s: str) -> dict:
        if st["holding"]:
            raise SkillError(f"already holding a cup from {st['holding']}; drop_on a spot first")
        if st["count"].get(s, 0) < 1:
            raise SkillError(f"no cup left on {s}")
        if st["count"][s] > 1:
            raise SkillError(f"{s} is a nested stack; pick from a single-cup spot")
        await grip(OPEN, "open for rim")
        await pose(f"above_{s}")
        await pose(f"grip_{s}", SPEED_SLOW)
        await grip(CLOSED, f"pinch rim on {s}")
        await asyncio.sleep(0.3)
        await pose(f"above_{s}", SPEED_SLOW)
        return {"picked_from": s}

    async def tool_drop_on(spot: str) -> dict:
        s = _spot(spot)
        if not st["holding"]:
            raise SkillError("not holding a cup (pick_spot first)")
        narrate(f"Carrying it over to {s}.")
        await pose(f"above_{s}")
        await grip(OPEN, f"release over {s}")
        await asyncio.sleep(0.5)
        src, st["holding"] = st["holding"], None
        st["count"][s] = st["count"].get(s, 0) + 1
        return {"dropped_on": s, "from": src, "stack_height": st["count"][s]}

    async def tool_stack_spots(target: str) -> dict:
        t = _spot(target)
        done = []
        for s in taught_spots():
            if s == t or st["count"].get(s, 0) != 1:
                continue
            await tool_pick_spot(s)
            await tool_drop_on(t)
            done.append(f"{s}->{t}")
        return {"moves": done, "stack_height": st["count"][t]}

    async def tool_spot_status() -> dict:
        return {"taught": taught_spots(), "cups": st["count"], "holding": st["holding"]}

    for fn in (tool_pick_spot, tool_drop_on, tool_stack_spots, tool_spot_status):
        setattr(iface, fn.__name__, fn)
