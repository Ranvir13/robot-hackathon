"""One reviewed step at a time for the yellow tape roll at M. No automatic retries."""

import argparse
import asyncio
import math
import time

import robot_tools
from fake_robot import FakeRobot
from robot_skills import Robot, SkillError, load_poses

# Fractions of the above_M -> grip_M joint segment. Nominal tool z from the
# soft-gripper URDF, in mm. Real measurements can differ by several mm.
LEVELS = {"top": (0., 103), "approach": (.35, 76), "rim": (.58, 58),
          "pinch": (.81, 40), "lift": (.52, 63)}
ARM_SPEED = 0.15
JAW_SPEED = 0.25
# Finite choices only. No generic relative jog, enable, retry or automatic release.
JAWS = {"narrow": .50, "part_close": .30, "close": .05, "open": .70}
STEPS = [*LEVELS, *JAWS]
SPEC = robot_tools._fn("tape_step", "One supervised M tape test step. Check both views before approval.",
                       {"step": {"type": "string", "enum": STEPS}}, ["step"])


class TapeRobot(Robot):
    """Preserve Robot's speed limiting and send the preview revision for jaws too."""

    async def ensure_fresh(self):
        # This is a single short operation. Do not reconnect between approval
        # and dispatch, even if the CLI keeps returning the same aging token.
        if self._expires - time.time() < 90:
            raise SkillError("RUA token near expiry. Wait for refresh and preview again")

    async def _session_retry(self, fn):
        return await fn()  # a lost session invalidates this operator decision

    async def preview_joints(self, joints, speed):
        preview = await super().preview_joints(joints, speed)
        self._review_revision = preview["revision"]
        return preview

    async def _run(self, steps, purpose, expected_revision=None):
        revision = self._review_revision
        self._review_revision = None
        if revision is None or expected_revision not in (None, revision):
            raise SkillError("Missing or changed preview revision")
        await super()._run(steps, purpose, expected_revision=revision)


def segment():
    poses = load_poses()
    ends = []
    for name, reference in (("above_M", (0.1, -23.4, 9.7, 93.7, -87.1)),
                            ("grip_M", (0.2, -8.7, 27.9, 70.8, -87.0))):
        joints = poses.get(name, {}).get("joints", [])
        if len(joints) != 5 or not all(abs(math.degrees(j)-r) < .15
                                      for j, r in zip(joints, reference)):
            raise SkillError(f"{name} changed since the M geometry check")
        ends.append(joints)
    return {name: [a+(b-a)*fraction for a, b in zip(*ends)]
            for name, (fraction, _) in LEVELS.items()}


def distance(joints, target):
    return max(abs(math.degrees(a-b)) for a, b in zip(joints, target))


def check(st):
    if (str(st.mode) != "holding" or st.fault or st.revision is None
            or any(getattr(st, k, None) for k in
                   ("active_trip", "interlocks", "recovery_issue", "active_command"))):
        raise SkillError(f"Need idle holding and no faults. Mode {st.mode}, fault {st.fault}")
    if hasattr(st, "sampled_unix_nano"):
        stamp = st.sampled_unix_nano
        if stamp is None or not -.5 <= time.time() - int(stamp.root)/1e9 <= 1.5:
            raise SkillError("Missing or stale feedback. Check RUA and the local clock")
    if (not st.tool or len(st.measured_joints or []) != 5 or
            not all(math.isfinite(q) for q in st.measured_joints)
            or st.gripper_opening is None or not 0 <= st.gripper_opening <= 1):
        raise SkillError("Invalid feedback")
    x, y, z = [v*1000 for v in st.tool.position]
    if not (190 <= x <= 230 and abs(y) <= 10 and 29 <= z <= 115):
        raise SkillError(f"Outside the M test area ({x:.1f}, {y:.1f}, {z:.1f}) mm")
    return z


def register(iface: robot_tools.RobotInterface):
    if not any(s["name"] == SPEC["name"] for s in robot_tools.SPECS):
        robot_tools.SPECS.append(SPEC)
    robot_tools.MOTION.add("tape_step")
    lock = asyncio.Lock()

    async def run(step):
        robot = iface.robot
        if step not in STEPS or not isinstance(robot, (TapeRobot, FakeRobot)):
            raise SkillError("Use a named tape step with the revision-checked tape runner")
        path = segment()
        start = await robot.state()
        z = check(start)
        joints = start.measured_joints
        if not any(distance(joints, q) < 3 and abs(z-LEVELS[k][1]) < 11
                   for k, q in path.items()):
            raise SkillError("Start must match a reviewed M waypoint")
        jaw = step in JAWS
        target = joints if jaw else path[step]
        if jaw:
            if z > 47 or distance(joints, path["pinch"]) > 3:
                raise SkillError("Jaw changes require pinch height. Check support before opening")
            expected = {"narrow": .70, "part_close": .50, "close": .30}
            if step in expected and abs(start.gripper_opening-expected[step]) > .04:
                raise SkillError("Check the preceding jaw step first")
        else:
            if distance(joints, target) > 11 or abs(z-LEVELS[step][1]) > 34:
                raise SkillError("Travel too large. Use the adjacent M waypoint")
            if step == "lift" and start.gripper_opening > .24:
                raise SkillError("No pinch. Check roll and jaws")
            if step == "top" and start.gripper_opening < .65:
                raise SkillError("Only withdraw to the top with empty open jaws")
            if step == "pinch" and start.gripper_opening < .25 and z < 49:
                raise SkillError("Already low with jaws closed")
        preview = await robot.preview_joints(target, ARM_SPEED)
        if preview["revision"] != start.revision:
            raise SkillError("Arm changed before preview")
        args = {"step": step, "z_mm": round(z, 1), "opening": round(start.gripper_opening, 3),
                "speed": JAW_SPEED if jaw else ARM_SPEED}
        if jaw:
            args["to_opening"] = JAWS[step]
        else:
            args["nominal_z_mm"] = LEVELS[step][1]
        t0 = time.monotonic()
        await iface._approved("tape_step", args, preview)
        current = await robot.state()
        z_now = check(current)
        if (time.monotonic()-t0 > 25 or current.revision != start.revision
                or current.arm != start.arm or distance(joints, current.measured_joints) > .7
                or abs(current.gripper_opening-start.gripper_opening) > .02
                or abs(z_now-z) > 3 or getattr(current, "last_command", None) !=
                getattr(start, "last_command", None)):
            raise SkillError("Preview expired or arm changed. Inspect before a fresh preview")
        if jaw:
            await robot.gripper(JAWS[step], speed=JAW_SPEED)
        else:
            await robot.move_to_joints(target, ARM_SPEED, purpose=f"Tape at M - {step}",
                                       expected_revision=preview["revision"])
        # The cloud can briefly report the previous sample after job completion.
        # Only poll feedback here, never retry motion.
        await asyncio.sleep(.30)
        final = await robot.state()
        for _ in range(5):
            if str(final.mode) != "moving" or final.fault:
                break
            await asyncio.sleep(.15)
            final = await robot.state()
        height = check(final)
        if distance(final.measured_joints, target) > 3:
            raise SkillError("Stopped outside joint tolerance. Inspect arm")
        return {"step": step, "tool_mm": [round(v*1000, 1) for v in final.tool.position],
                "dz_mm": round(height-z, 1), "opening": round(final.gripper_opening, 3),
                "grasp": "unverified - check side view"}

    async def tape_step(step: str):
        if lock.locked():
            raise SkillError("Tape step already active")
        async with lock:
            return await run(step)

    iface.tool_tape_step = tape_step


async def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--real", action="store_true", required=True, help="use assigned real arm")
    ap.add_argument("step", choices=STEPS)
    args = ap.parse_args()
    async with TapeRobot() as robot:
        print("Arm", robot.arm_name, "wrist", robot.wrist_camera)
        iface = robot_tools.RobotInterface(robot)
        register(iface)
        result = await iface.execute("tape_step", {"step": args.step})
        print(result)
        if not result["ok"]:
            raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
