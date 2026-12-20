"""Compute the L/M/R spot poses from geometry (server IK preview, NO motion) into poses.json.

    uv run python -m stacking.make_spots --cup-mm 50 --radius-mm 210 --spread-deg 30

Why: the SO-101 cannot keep the gripper vertical above ~95 mm tool height (shoulder and
wrist joint limits), so a held cup must be short: carrying needs
    carry_z >= target_rim + stack_growth + hang + margin,   hang = grip_z (cup bottom on table).
grip_<S>: gripper vertical at grip_z;  above_<S>: same XY, carry_z, tilted `--carry-tilt`.
L/R are M rotated about the base by +/- spread (same joints, only shoulder_pan changes).
"""

import argparse
import asyncio
import json
import math
from uuid import uuid4

import numpy as np

import rua_compat  # noqa: F401
from hebbian_rua.client.contract.server_api import (Job, JobCompiled, JobJointsGoal, JobMove, JobStep,
                                                    PosePreviewCandidate, PreviewPose,
                                                    ProjectedPoseOutcome, QuaternionOrientation)
from robot_skills import POSES_FILE, Robot, load_poses

# Gripper pointing straight down (xyzw), found by matching the tested grip pose (+-4 deg).
DOWN_XYZW = None  # filled from poses.json "_down_quat" or --down-quat file


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def tilted(down_xyzw, tilt_deg):
    base = np.array([down_xyzw[3], *down_xyzw[:3]])
    a = math.radians(tilt_deg) / 2
    q = _qmul(np.array([math.cos(a), 0, math.sin(a), 0]), base)
    return [float(q[1]), float(q[2]), float(q[3]), float(q[0])]


async def solve(r, x, z, q):
    res = await r.arm.preview_poses([PosePreviewCandidate(
        id=str(uuid4()), pose=PreviewPose(position=[x, 0.0, z], orientation=QuaternionOrientation(quaternion=q)))])
    o = getattr(getattr(res.results[0].answer, "projection", None), "outcome", None)
    if not (isinstance(o, ProjectedPoseOutcome) and o.within_tolerance):
        raise SystemExit(f"unreachable: x={x * 1000:.0f} z={z * 1000:.0f} mm")
    return list(o.pose.joints)


async def main(a) -> None:
    down = json.load(open(a.down_quat))["quat"]
    grip_z = a.cup_mm - a.grip_below_rim_mm
    hang = grip_z
    carry_z = max(a.carry_mm, a.cup_mm + a.max_stack * a.nest_step_mm + hang + a.margin_mm)
    print(f"cup {a.cup_mm} mm: grip tool z {grip_z} mm, carry tool z {carry_z} mm "
          f"(held cup bottom {carry_z - hang} mm vs top rim {a.cup_mm + a.max_stack * a.nest_step_mm} mm)")
    async with Robot() as r:
        x = a.radius_mm / 1000
        grip = await solve(r, x, grip_z / 1000, tilted(down, 0))
        above = await solve(r, x, carry_z / 1000, tilted(down, a.carry_tilt))
        poses = load_poses()
        for name, dpan in (("M", 0.0), ("L", math.radians(a.spread_deg)), ("R", -math.radians(a.spread_deg))):
            for kind, j in (("grip", grip), ("above", above)):
                jj = [j[0] + dpan] + j[1:]
                move = JobMove(goal=JobJointsGoal(joints=jj), max_joint_speed=0.25)
                ok = isinstance(await r.server.compile_job(Job(steps=[JobStep(arms={r.arm_name: move})])), JobCompiled)
                if not ok:
                    raise SystemExit(f"server rejected {kind}_{name}")
                poses[f"{kind}_{name}"] = {"joints": jj, "gripper": 0.7, "tool_position": None,
                                           "derived": {"cup_mm": a.cup_mm, "radius_mm": a.radius_mm}}
                print(f"{kind}_{name}: {[round(math.degrees(v), 1) for v in jj]}")
        POSES_FILE.write_text(json.dumps(poses, indent=2))
    print("saved to", POSES_FILE)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cup-mm", type=float, default=50)
    ap.add_argument("--grip-below-rim-mm", type=float, default=25, help="tool point below rim when pinching")
    ap.add_argument("--radius-mm", type=float, default=210)
    ap.add_argument("--spread-deg", type=float, default=30)
    ap.add_argument("--carry-tilt", type=float, default=-10)
    ap.add_argument("--carry-mm", type=float, default=0)
    ap.add_argument("--max-stack", type=int, default=2, help="cups already nested on the target")
    ap.add_argument("--nest-step-mm", type=float, default=8)
    ap.add_argument("--margin-mm", type=float, default=12)
    ap.add_argument("--down-quat", default="stacking/down_quat.json")
    asyncio.run(main(ap.parse_args()))
