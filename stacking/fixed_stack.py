"""Supervised physical transfer, L inside M, then both inside R. Offline preflight by default."""
import argparse
import asyncio
import math
import time

from robot_skills import SkillError, load_poses
from robot_tools import RobotInterface
from stacking.tape import TapeRobot, distance

# Fresh, measured waypoints only. The generated 30-degree layout has a known collision.
NAMES = ("carry_L", "pinch_L", "carry_M", "pinch_pair_M", "carry_R")
STEPS = (
    ("pinch_L", "Check left rim alignment and clear descent"),
    ("close", "Check fingers straddle left rim"),
    ("carry_L", "Check secure pinch before lifting"),
    ("carry_M", "Check left cup lifted and path clears centre rim"),
    ("open", "Check first cup centred above second"),
    ("pinch_pair_M", "Check both cups settled upright and clear descent"),
    ("close", "Check fingers straddle BOTH walls"),
    ("carry_M", "Check both walls captured before lifting"),
    ("carry_R", "Check BOTH cups airborne and clear of right rim"),
    ("open", "Check pair centred above third cup"),
)
SPEED = .15


def layout(poses):
    missing = [n for n in NAMES if n not in poses]
    if missing:
        raise SkillError("Missing measured positions: " + ", ".join(missing))
    for n in NAMES:
        v = poses[n]
        q, p = v.get("joints") or [], v.get("tool_position") or []
        if (v.get("derived") or len(q) != 5 or len(p) != 3
                or not all(math.isfinite(a) for a in [*q, *p])):
            raise SkillError(f"Invalid measured position {n}")
        low, high = (.105, .16) if n.startswith("carry") else (.025, .043)
        if not low <= p[2] <= high:
            raise SkillError(f"Check measured height of {n}")
    for top, bottom in [(0, 1), (2, 3)]:
        if math.dist(*(poses[NAMES[i]]["tool_position"][:2] for i in (top, bottom))) > .006:
            raise SkillError("Pinch not vertically aligned with carry")
    for i, j in [(0, 2), (2, 4), (0, 4)]:
        if math.dist(*(poses[NAMES[k]]["tool_position"][:2] for k in (i, j))) < .105:
            raise SkillError("Carry positions too close")
    return poses


def validate(s, arm, pose, opening):
    if (s.arm != arm or str(s.mode) != "holding" or s.fault or s.revision is None
            or any(getattr(s, k, None) for k in ("active_trip", "interlocks", "recovery_issue", "active_command"))):
        raise SkillError("Expected idle assigned arm in hold")
    stamp = getattr(getattr(s, "sampled_unix_nano", None), "root", None)
    if not stamp or not -.5 <= time.time() - int(stamp)/1e9 <= 1.5:
        raise SkillError("Stale telemetry")
    q = s.measured_joints or []
    if (len(q) != 5 or not all(map(math.isfinite, q)) or distance(q, pose["joints"]) > 1
            or not s.tool or not math.dist(s.tool.position, pose["tool_position"]) <= .004
            or s.gripper_opening is None or not abs(s.gripper_opening-opening) <= .025):
        raise SkillError("Measured pose or jaw opening differs from plan")
    record = s.last_command
    done = getattr(getattr(record, "phase", None), "completion", None)
    if not done or str(done.outcome) != "completed":
        raise SkillError("Last command was not confirmed complete")
    if record.command.kind == "gripper" and getattr(done.gripper, "kind", None) != "reached":
        raise SkillError("Jaw travel unconfirmed or stopped short")
    return record.command_id


async def execute(iface, poses, arm, opened, closed):
    layout(poses)
    if not (.25 <= opened <= .45 and .05 <= closed <= .18):
        raise SkillError("Invalid tested jaw settings")
    robot = iface.robot
    pose, opening, previous = poses["carry_L"], opened, None
    for name, check in STEPS:
        st = await robot.state()
        prior = validate(st, arm, pose, opening)
        if previous is not None and prior != previous:
            raise SkillError("Another command intervened")
        jaw = name in ("open", "close")
        target = pose if jaw else poses[name]
        next_gap = {"open": opened, "close": closed}.get(name, opening)
        joints = st.measured_joints if jaw else target["joints"]
        preview = await robot.preview_joints(joints, SPEED)
        if (preview["revision"] != st.revision or preview["max_delta_deg"] > 50):
            raise SkillError("Preview changed or travel too large")
        start = time.monotonic()
        await iface._approved(name, {"verify": check, "opening": next_gap, "speed": SPEED}, preview)
        now = await robot.state()
        if (validate(now, arm, pose, opening) != prior or now.revision != st.revision
                or time.monotonic()-start > 20 or distance(st.measured_joints, now.measured_joints) > .5):
            raise SkillError("Preview no longer valid")
        if jaw:
            await robot.gripper(next_gap, speed=SPEED)
        else:
            await robot.move_to_joints(joints, SPEED, purpose=name, expected_revision=st.revision)
        await asyncio.sleep(.4)
        final = await robot.state()
        previous = validate(final, arm, target, next_gap)
        if previous == prior or (final.last_command.command.kind == "gripper") != jaw:
            raise SkillError("No new matching completion")
        pose, opening = target, next_gap
    print("Release completed. Visually verify nesting.")


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--arm")
    parser.add_argument("--opened", type=float)
    parser.add_argument("--closed", type=float)
    args = parser.parse_args()
    poses = layout(load_poses())
    if not args.real:
        print("Measured positions available. Offline only.")
        return
    if not args.arm or args.opened is None or args.closed is None:
        parser.error("Provide --arm and tested --opened and --closed settings")
    if input("Gripper serviced and tested, paths rehearsed, at carry_L, clear and at Stop? [y/N] ") != "y":
        return
    async with TapeRobot(arm=args.arm) as robot:
        await execute(RobotInterface(robot), poses, args.arm, args.opened, args.closed)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except SkillError as error:
        raise SystemExit(f"Halted. {error}")
