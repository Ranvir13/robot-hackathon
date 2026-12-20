"""Small, safe robot helpers on top of the RUA SDK (same calls as hello_robot.py).

Usage:
    async with Robot() as robot:
        await robot.enable()
        await robot.move_to_pose("home", speed=0.3)   # taught in poses.json
        await robot.gripper(1.0)
        jpeg = await robot.get_wrist_jpeg()

Safety:
- Every move speed is clamped to SPEED_LIMIT (rad/s). Raise it deliberately.
- move_to_pose() "previews" a joint target first: it compiles the job on the
  server (checks joint bounds/limits, no motion) and reports per-joint travel.
  (preview_poses is Cartesian only, so joint targets are checked by compiling.)
- move_to_xyz() runs preview_poses first, exactly like hello_robot.py.
- Pass expected_revision (from a preview) so the server refuses the move if
  the arm changed since you looked. Pass confirm=True to require Enter.
- The RUA token (~30 min) is refreshed automatically by reconnecting.
"""

import asyncio
import json
import math
import time
from pathlib import Path
from uuid import uuid4

import rua_auth
import rua_compat  # noqa: F401  (must precede hebbian_rua; see file)
from hebbian_rua import RuaClient
from hebbian_rua.client.contract.server_api import (
    ArmMode,
    Job,
    JobCompiled,
    JobGripper,
    JobJointsGoal,
    JobMove,
    JobPoseGoal,
    JobRunCompleted,
    JobStep,
    PosePreviewCandidate,
    PreviewPose,
    PreviewRefused,
    ProjectedPoseOutcome,
    QuaternionOrientation,
    UnavailableProjection,
)
from hebbian_rua.client.environment import load_environment

POSES_FILE = Path(__file__).parent / "poses.json"
SPEED_LIMIT = 0.5  # rad/s. Testing cap. Hardware max is ~2.5 rad/s (143 deg/s).
GRIPPER_SPEED_LIMIT = 0.5  # rad/s, separate so mouth/stacking can raise it later
JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
REFRESH_MARGIN_S = 300


class SkillError(RuntimeError):
    pass


def _clamp(speed: float, limit: float) -> float:
    if speed > limit:
        print(f"[skills] speed {speed} clamped to {limit} rad/s")
    return min(speed, limit)


def load_poses() -> dict:
    return json.loads(POSES_FILE.read_text()) if POSES_FILE.exists() else {}


def save_pose(name: str, state) -> dict:
    poses = load_poses()
    poses[name] = {
        "joints": list(state.measured_joints),
        "gripper": state.gripper_opening,
        "tool_position": list(state.tool.position) if state.tool else None,
    }
    POSES_FILE.write_text(json.dumps(poses, indent=2))
    return poses[name]


class Robot:
    def __init__(self, *, record: bool = True, arm: str | None = None,
                 session: bool = True) -> None:
        load_environment()
        self._record = record
        self._want_session = session
        self._arm_request = arm
        self._session = None
        self._expires = 0.0
        self._conn_lock = asyncio.Lock()
        self.server: RuaClient | None = None
        self.arm_name = ""
        self.wrist_camera: str | None = None
        self.cameras: list[str] = []

    # ---- connection ----------------------------------------------------
    async def _open(self) -> None:
        token, self._expires = await asyncio.to_thread(rua_auth.fetch_token)
        self.server = RuaClient(bearer_token=token)
        if self._want_session:
            self._session = self.server.session(record=self._record)
            await self._session.__aenter__()
        self.arm_name = await self.server.resolve_arm_name(self._arm_request)
        self.arm = self.server.arm(self.arm_name)
        self.cameras = await self.server.camera_names()
        self.wrist_camera = next((c for c in self.cameras if "wrist" in c), None)

    async def _close(self) -> None:
        try:
            if self._session is not None:
                await self._session.__aexit__(None, None, None)
        finally:
            self._session = None
            if self.server is not None:
                await self.server.close()

    async def ensure_fresh(self) -> None:
        """Reconnect with a new token shortly before the old one expires."""
        if time.time() < self._expires - REFRESH_MARGIN_S:
            return
        async with self._conn_lock:
            if time.time() < self._expires - REFRESH_MARGIN_S:
                return
            print("[skills] refreshing RUA token")
            await self._close()
            try:
                await self._open()
            except Exception:
                self._expires = 0.0  # not connected: retry on the next call
                raise

    async def __aenter__(self) -> "Robot":
        await self._open()
        return self

    async def __aexit__(self, *exc) -> None:
        await self._close()

    # ---- state / power -------------------------------------------------
    async def state(self):
        await self.ensure_fresh()
        return await self.arm.state()

    async def _session_retry(self, fn):
        """Run fn(); if the server dropped our session (controller outage), reconnect once and
        retry. Safe: 'Connect to the robot first' means the request was rejected unstarted."""
        try:
            return await fn()
        except Exception as e:
            if "Connect to the robot first" not in str(e):
                raise
            print("[skills] session dropped by server; reconnecting")
            self._expires = 0.0
            await self.ensure_fresh()
            return await fn()

    async def enable(self) -> None:
        """Power the motors, holding the current pose (no motion)."""
        await self.ensure_fresh()
        if (await self.state()).mode == ArmMode.holding:
            return
        result = await self._session_retry(lambda: self.arm.enable())
        if not result.completed:
            raise SkillError(f"Could not enable the arm: {result}")

    async def stop(self) -> None:
        """Brake and hold with torque on. Reconnects once if the connection is dead."""
        try:
            await self.arm.stop()
        except Exception:
            self._expires = 0.0
            await self.ensure_fresh()
            await self.arm.stop()

    # ---- motion --------------------------------------------------------
    async def _run(self, steps, purpose: str, expected_revision: int | None = None) -> None:
        await self.ensure_fresh()
        result = await self._session_retry(lambda: self.arm.run_job(
            steps, purpose=purpose, expected_revision=expected_revision))
        if not isinstance(result.phase, JobRunCompleted):
            raise SkillError(f"{purpose!r} did not complete: {result.phase}")

    async def preview_joints(self, joints: list[float], speed: float) -> dict:
        """Compile on the server (no motion). Returns travel per joint and the arm revision."""
        st = await self.state()
        current = st.measured_joints or [math.nan] * len(joints)
        travel = [
            {"joint": n, "from_deg": round(math.degrees(c), 1), "to_deg": round(math.degrees(t), 1),
             "delta_deg": round(math.degrees(t - c), 1)}
            for n, c, t in zip(JOINT_NAMES, current, joints)
        ]
        for row in travel:
            print(f"   {row['joint']:14s} {row['from_deg']:+7.1f} -> {row['to_deg']:+7.1f}"
                  f"  (Δ {row['delta_deg']:+6.1f})")
        move = JobMove(goal=JobJointsGoal(joints=joints), max_joint_speed=speed)
        outcome = await self.server.compile_job(Job(steps=[JobStep(arms={self.arm_name: move})]))
        if not isinstance(outcome, JobCompiled):
            raise SkillError(f"Server rejected the joint target: {outcome.diagnostics}")
        return {"travel": travel, "revision": st.revision, "speed": speed,
                "max_delta_deg": max((abs(r["delta_deg"]) for r in travel), default=0.0)}

    async def move_to_joints(self, joints: list[float], speed: float = 0.3, *,
                             purpose: str = "Move to joint target", confirm: bool = False,
                             expected_revision: int | None = None) -> None:
        speed = _clamp(speed, SPEED_LIMIT)
        if expected_revision is None:  # no prior preview: preview now
            preview = await self.preview_joints(joints, speed)
            expected_revision = preview["revision"]
        if confirm:
            await asyncio.to_thread(input, f"[confirm] Enter to run '{purpose}' at {speed} rad/s ")
        await self._run([JobMove(goal=JobJointsGoal(joints=joints), max_joint_speed=speed)],
                        purpose, expected_revision)

    async def preview_pose(self, name: str, speed: float = 0.3) -> dict:
        return await self.preview_joints(self._pose_joints(name), _clamp(speed, SPEED_LIMIT))

    async def move_to_pose(self, name: str, speed: float = 0.3, *, confirm: bool = False,
                           expected_revision: int | None = None) -> None:
        """Move to a joint pose taught with teach.py."""
        await self.move_to_joints(self._pose_joints(name), speed,
                                  purpose=f"Move to taught pose {name}", confirm=confirm,
                                  expected_revision=expected_revision)

    @staticmethod
    def _pose_joints(name: str) -> list[float]:
        poses = load_poses()
        if name not in poses:
            raise SkillError(f"Unknown pose {name!r}. Known: {', '.join(poses) or '-'}")
        return poses[name]["joints"]

    async def move_to_xyz(self, xyz_m: list[float], speed: float = 0.3, *,
                          confirm: bool = False) -> None:
        """Cartesian move in world metres (+X fwd, +Y left, +Z up), previewed first."""
        await self.ensure_fresh()
        speed = _clamp(speed, SPEED_LIMIT)
        if xyz_m[2] < 0.02:
            raise SkillError(f"z={xyz_m[2]} m is too close to the table (keep >= 20 mm)")
        batch = await self.arm.preview_poses(
            [PosePreviewCandidate(id=str(uuid4()), pose=PreviewPose(position=list(xyz_m)))]
        )
        answer = batch.results[0].answer
        if isinstance(answer, PreviewRefused):
            raise SkillError(f"Preview refused: {answer.reason}: {answer.detail}")
        match answer.projection.outcome:
            case ProjectedPoseOutcome(pose=pose, within_tolerance=True):
                orientation = QuaternionOrientation(quaternion=pose.quaternion)
            case ProjectedPoseOutcome(reason=reason):
                raise SkillError(f"Preview only found an approximate pose: {reason}")
            case UnavailableProjection(reason=reason):
                raise SkillError(f"Preview unavailable: {reason}")
        print(f"[preview] xyz {xyz_m} OK")
        if confirm:
            await asyncio.to_thread(input, f"[confirm] Enter to move to {xyz_m} at {speed} rad/s ")
        await self._run([JobMove(goal=JobPoseGoal(position=list(xyz_m), orientation=orientation),
                                 max_joint_speed=speed)], f"Move to {xyz_m}")

    async def gripper(self, opening: float, speed: float | None = None) -> None:
        """0 = closed, 1 = open. Cannot confirm a grasp: check the camera."""
        opening = max(0.0, min(1.0, float(opening)))
        await self._run([JobGripper(gripper_opening=opening,
                                    max_joint_speed=_clamp(speed or GRIPPER_SPEED_LIMIT,
                                                           GRIPPER_SPEED_LIMIT))],
                        f"Gripper to {opening:.2f}")

    # ---- camera --------------------------------------------------------
    async def get_jpeg(self, camera: str | None = None) -> bytes:
        await self.ensure_fresh()
        name = camera or self.wrist_camera
        if name is None:
            raise SkillError("No wrist camera found")
        return (await self.server.camera_jpeg(name)).jpeg

    async def get_wrist_jpeg(self) -> bytes:
        return await self.get_jpeg()
