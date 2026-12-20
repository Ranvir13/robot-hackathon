"""The throw: one server-timed swing that opens the jaw on the way.

    params = ThrowParams(swing_speed=0.5, release_delta=[...], end_delta=[...])
    await throw(robot, params, approve)

build_throw_job() makes ONE JobMove: start -> (hold waypoint) -> release waypoint
-> follow-through goal. The jaw opening rides on the waypoints, so the RUA server
times the release on the robot instead of over the network.

release_lead (0..1) is how early the jaw starts opening, as a fraction of the
start->release segment: a "hold closed" waypoint sits at (1 - lead) of the way,
the "open" waypoint at release_joints. If the server interpolates the gripper
between waypoints, the jaw opens over that stretch; if it steps, it opens at the
release point. Which one it does is checked in the first dry run (README).

Safety: swing_speed has no default (ThrowParams.dry_run() gives 0.5 rad/s), is
refused above 2.5 rad/s, and above 0.5 needs allow_fast=True. Release/end joints
must stay within max_joint_delta (0.6 rad) of the start per joint unless
allow_large_delta=True. Every motion is previewed and passes `approve`.
"""

import math
from dataclasses import asdict, dataclass, field

import rua_compat  # noqa: F401  (must precede hebbian_rua)
from hebbian_rua.client.contract.server_api import (
    Job,
    JobCompiled,
    JobJointsGoal,
    JobMove,
    JobRunCompleted,
    JobStep,
    JobWaypoint,
)

import robot_skills
from robot_skills import JOINT_NAMES, SPEED_LIMIT, SkillError

HARD_MAX_SPEED = 2.5      # rad/s, SO-101 hardware limit: refused above this
SAFE_SPEED = 0.5          # rad/s, anything faster needs allow_fast=True
START_TOL_RAD = 0.08      # measured start must be this close to the commanded start


class NotApproved(SkillError):
    pass


@dataclass
class ThrowParams:
    swing_speed: float                       # rad/s, REQUIRED (no default)
    start_pose: str = "throw_start"
    release_joints: list[float] | None = None  # absolute, or ...
    end_joints: list[float] | None = None
    release_delta: list[float] | None = None   # ... deltas from the start pose
    end_delta: list[float] | None = None
    release_gripper_opening: float = 1.0
    hold_gripper_opening: float = 0.0
    release_lead: float = 0.0
    pan_offset: float = 0.0                  # rad added to shoulder_pan of start/release/end
    max_joint_acceleration: float | None = None  # None = server default
    allow_fast: bool = False
    allow_large_delta: bool = False
    max_joint_delta: float = 0.6
    note: str = field(default="", compare=False)

    def __post_init__(self) -> None:
        s = self.swing_speed
        if not isinstance(s, (int, float)) or not math.isfinite(s) or s <= 0:
            raise ValueError(f"swing_speed must be a positive number, got {s!r}")
        if s > HARD_MAX_SPEED:
            raise ValueError(f"swing_speed {s} rad/s exceeds the {HARD_MAX_SPEED} rad/s hard cap")
        if s > SAFE_SPEED and not self.allow_fast:
            raise ValueError(f"swing_speed {s} rad/s > {SAFE_SPEED} needs allow_fast=True "
                             f"(do a {SAFE_SPEED} rad/s dry run first)")
        if (self.release_joints is None) == (self.release_delta is None):
            raise ValueError("give exactly one of release_joints / release_delta")
        if (self.end_joints is None) == (self.end_delta is None):
            raise ValueError("give exactly one of end_joints / end_delta")
        for name in ("release_joints", "end_joints", "release_delta", "end_delta"):
            v = getattr(self, name)
            if v is not None and (len(v) != len(JOINT_NAMES)
                                  or not all(math.isfinite(float(x)) for x in v)):
                raise ValueError(f"{name} needs {len(JOINT_NAMES)} finite numbers, got {v!r}")
        if not 0.0 <= self.release_lead <= 1.0:
            raise ValueError(f"release_lead must be in 0..1, got {self.release_lead}")
        for name in ("release_gripper_opening", "hold_gripper_opening"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be in 0..1")
        if abs(self.pan_offset) > self.max_joint_delta:
            raise ValueError(f"pan_offset {self.pan_offset} rad is too large")
        if self.max_joint_delta > 0.6 and not self.allow_large_delta:
            raise ValueError("max_joint_delta > 0.6 rad needs allow_large_delta=True")

    @classmethod
    def dry_run(cls, **kw) -> "ThrowParams":
        """The only 'default' construction: slow (0.5 rad/s), never fast."""
        kw.pop("allow_fast", None)
        return cls(swing_speed=min(kw.pop("swing_speed", SAFE_SPEED), SAFE_SPEED), **kw)

    def to_dict(self) -> dict:
        return asdict(self)


# ---- planning ---------------------------------------------------------------
def pose_joints(robot, name: str) -> list[float]:
    poses = robot_skills.load_poses()
    if name in poses:
        return [float(j) for j in poses[name]["joints"]]
    if hasattr(robot, "_pose"):  # FakeRobot: invents a plausible pose offline
        return [float(j) for j in robot._pose(name)]
    raise SkillError(f"Unknown pose {name!r}; teach it with teach.py")


def start_joints(robot, p: ThrowParams) -> list[float]:
    j = pose_joints(robot, p.start_pose)
    j[0] += p.pan_offset
    return j


def plan(p: ThrowParams, start: list[float]) -> dict:
    """Absolute start/hold/release/end joints, validated against the start."""
    start = [float(v) for v in start]
    pan = [p.pan_offset, 0, 0, 0, 0]
    if p.release_joints is not None:
        release = [float(v) + o for v, o in zip(p.release_joints, pan)]
    else:
        release = [s + float(d) for s, d in zip(start, p.release_delta)]
    if p.end_joints is not None:
        end = [float(v) + o for v, o in zip(p.end_joints, pan)]
    else:
        end = [s + float(d) for s, d in zip(start, p.end_delta)]
    limit = p.max_joint_delta
    for label, target in (("release", release), ("end", end)):
        for n, s, t in zip(JOINT_NAMES, start, target):
            if abs(t - s) > limit + 1e-9 and not p.allow_large_delta:
                raise SkillError(f"{label} {n} moves {math.degrees(t - s):+.0f} deg from start "
                                 f"(limit {math.degrees(limit):.0f} deg; allow_large_delta=True "
                                 "to override)")
    f = 1.0 - p.release_lead
    hold = [s + f * (r - s) for s, r in zip(start, release)] if 0 < p.release_lead else None
    seg1 = max(abs(r - s) for s, r in zip(start, release))
    seg2 = max(abs(e - r) for r, e in zip(release, end))
    return {"start": start, "hold": hold, "release": release, "end": end,
            "release_at_s": round(seg1 / p.swing_speed, 3),
            "duration_s": round((seg1 + seg2) / p.swing_speed, 3)}


def build_throw_job(arm_name: str, params: ThrowParams, start: list[float]) -> Job:
    """`start` = the commanded start joints, pan_offset already applied (start_joints())."""
    pl = plan(params, start)
    waypoints = []
    if pl["hold"] is not None:
        waypoints.append(JobWaypoint(at=JobJointsGoal(joints=pl["hold"]),
                                     gripper_opening=float(params.hold_gripper_opening)))
    waypoints.append(JobWaypoint(at=JobJointsGoal(joints=pl["release"]),
                                 gripper_opening=float(params.release_gripper_opening)))
    move = JobMove(goal=JobJointsGoal(joints=pl["end"]), waypoints=waypoints,
                   gripper_opening=float(params.release_gripper_opening),
                   max_joint_speed=float(params.swing_speed),
                   max_joint_acceleration=params.max_joint_acceleration)
    return Job(steps=[JobStep(arms={arm_name: move})])


def travel_table(pl: dict) -> list[dict]:
    deg = lambda v: round(math.degrees(v), 1)  # noqa: E731
    return [{"joint": n, "from_deg": deg(s), "release_deg": deg(r), "to_deg": deg(e),
             "delta_deg": deg(e - s)}
            for n, s, r, e in zip(JOINT_NAMES, pl["start"], pl["release"], pl["end"])]


# ---- skills -----------------------------------------------------------------
async def _goto_joints(robot, approve, joints, why: str, speed: float = 0.3) -> None:
    speed = min(speed, SPEED_LIMIT)
    preview = await robot.preview_joints(joints, speed)
    if not await approve("move_to_joints", {"why": why, "speed": preview["speed"]}, preview):
        raise NotApproved(f"{why}: not approved by the operator")
    await robot.move_to_joints(joints, preview["speed"], purpose=why,
                               expected_revision=preview["revision"])


async def throw(robot, params: ThrowParams, approve, *, approach_speed: float = 0.3) -> dict:
    """Slow move to the start pose (approved), then the swing (compiled, approved)."""
    start = start_joints(robot, params)
    pl = plan(params, start)  # validate before anything moves
    await _goto_joints(robot, approve, start, f"go to throw start {params.start_pose}",
                       approach_speed)
    st = await robot.state()
    measured = list(st.measured_joints or [])
    if len(measured) != len(start) or max(abs(m - s) for m, s in zip(measured, start)) > START_TOL_RAD:
        raise SkillError(f"arm is not at the throw start (measured {measured})")
    job = build_throw_job(robot.arm_name, params, start)

    server = None
    if hasattr(robot, "server"):
        await robot.ensure_fresh()
        server = robot.server
        outcome = await server.compile_job(job)
        if not isinstance(outcome, JobCompiled):
            raise SkillError(f"server rejected the throw: {getattr(outcome, 'diagnostics', outcome)}")

    travel = travel_table(pl)
    print(f"[throw] swing {params.swing_speed} rad/s, release at ~{pl['release_at_s']} s, "
          f"total ~{pl['duration_s']} s, lead {params.release_lead}, pan {params.pan_offset:+.3f}")
    for t in travel:
        print(f"   {t['joint']:14s} {t['from_deg']:+7.1f} -> {t['release_deg']:+7.1f} (release)"
              f" -> {t['to_deg']:+7.1f}")
    preview = {"travel": travel, "revision": st.revision, "speed": params.swing_speed,
               "release_at_s": pl["release_at_s"], "duration_s": pl["duration_s"],
               "compiled": server is not None}
    args = {"swing_speed": params.swing_speed, "release_lead": params.release_lead,
            "pan_offset": params.pan_offset, "start_pose": params.start_pose}
    if not await approve("throw", args, preview):
        raise NotApproved("throw: not approved by the operator")

    purpose = f"Throw at {params.swing_speed} rad/s"
    if server is not None:
        await robot.ensure_fresh()
        execution = await robot.server.start_job_execution(
            job, purpose=purpose, expected_revisions={robot.arm_name: st.revision})
        result = await execution.wait()
        if not isinstance(result.phase, JobRunCompleted):
            raise SkillError(f"throw did not complete: {result.phase}")
    else:  # offline (FakeRobot): log the planned job instead of running it
        summary = {"speed": params.swing_speed, "release_lead": params.release_lead,
                   "pan_offset": params.pan_offset, "waypoints": len(job.steps[0].arms[robot.arm_name].waypoints),
                   "end": [round(v, 3) for v in pl["end"]]}
        if hasattr(robot, "_log"):
            robot._log("throw_job", summary)
        else:
            print("[throw] offline, planned job:", summary)
        if hasattr(robot, "joints"):
            robot.joints = list(pl["end"])
            robot.gripper_opening = params.release_gripper_opening
    return {"ok": True, "params": params.to_dict(), "release_at_s": pl["release_at_s"],
            "duration_s": pl["duration_s"]}


async def drop_shot(robot, cup_pose: str, approve, *, speed: float = 0.25,
                    opening: float = 1.0) -> dict:
    """Fallback: slowly move to a taught pose right above the cup and open the jaw."""
    speed = min(speed, SPEED_LIMIT)
    preview = await robot.preview_pose(cup_pose, speed)
    if not await approve("move_to_pose", {"name": cup_pose, "speed": preview["speed"],
                                          "why": "drop shot"}, preview):
        raise NotApproved("drop_shot: move not approved by the operator")
    await robot.move_to_pose(cup_pose, preview["speed"], expected_revision=preview["revision"])
    if not await approve("gripper", {"opening": opening, "why": "drop into cup"}, None):
        raise NotApproved("drop_shot: release not approved by the operator")
    await robot.gripper(opening)
    return {"ok": True, "dropped_at": cup_pose}
