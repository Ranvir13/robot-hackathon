"""Offline stand-in for robot_skills.Robot. No network, no motion.

    async with FakeRobot(images="snapshots") as robot:
        await robot.move_to_pose("home")       # logged, joints updated
        jpeg = await robot.get_wrist_jpeg()    # cycles through JPEGs in `images`

Same method names and return shapes as robot_skills.Robot, so skills can be
tested end to end. `robot.calls` records every command in order.
"""

import math
from pathlib import Path
from types import SimpleNamespace

import robot_skills
from robot_skills import JOINT_NAMES, SPEED_LIMIT, SkillError


class FakeRobot:
    def __init__(self, images: str | Path = "snapshots", tool_mm=(200.0, 0.0, 150.0)) -> None:
        folder = Path(images)
        self.images = sorted(folder.glob("*.jpg")) if folder.exists() else []
        self._i = 0
        self.joints = [0.0, -1.0, 1.0, 0.5, 0.0]
        self.tool = [v / 1000 for v in tool_mm]
        self.gripper_opening = 0.5
        self.mode = "disabled"
        self.revision = 0
        self.calls: list[tuple] = []
        self.arm_name = "fake-arm"
        self.wrist_camera = "fake_wrist"
        self.cameras = [self.wrist_camera]

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return None

    async def ensure_fresh(self):
        return None

    def _log(self, *call):
        self.calls.append(call)
        self.revision += 1
        print("[fake]", *call)

    async def state(self):
        return SimpleNamespace(
            arm=self.arm_name, mode=self.mode, fault=None, revision=self.revision,
            measured_joints=list(self.joints), gripper_opening=self.gripper_opening,
            tool=SimpleNamespace(position=list(self.tool)),
        )

    async def enable(self):
        self.mode = "holding"
        self._log("enable")

    async def stop(self):
        self._log("stop")

    async def preview_joints(self, joints, speed):
        travel = [{"joint": n, "from_deg": round(math.degrees(c), 1),
                   "to_deg": round(math.degrees(t), 1), "delta_deg": round(math.degrees(t - c), 1)}
                  for n, c, t in zip(JOINT_NAMES, self.joints, joints)]
        return {"travel": travel, "revision": self.revision, "speed": min(speed, SPEED_LIMIT),
                "max_delta_deg": max(abs(r["delta_deg"]) for r in travel)}

    async def preview_pose(self, name, speed=0.3):
        return await self.preview_joints(self._pose(name), speed)

    async def move_to_joints(self, joints, speed=0.3, **_):
        self._need_enabled()
        self.joints = list(joints)
        self._log("move_to_joints", [round(j, 3) for j in joints], min(speed, SPEED_LIMIT))

    async def move_to_pose(self, name, speed=0.3, **_):
        self._need_enabled()
        self.joints = self._pose(name)
        self._log("move_to_pose", name, min(speed, SPEED_LIMIT))

    async def move_to_xyz(self, xyz_m, speed=0.3, **_):
        self._need_enabled()
        if xyz_m[2] < 0.02:
            raise SkillError(f"z={xyz_m[2]} m is too close to the table (keep >= 20 mm)")
        self.tool = list(xyz_m)
        self._log("move_to_xyz", [round(v * 1000) for v in xyz_m], min(speed, SPEED_LIMIT))

    async def gripper(self, opening, speed=None):
        self._need_enabled()
        self.gripper_opening = max(0.0, min(1.0, float(opening)))
        self._log("gripper", self.gripper_opening)

    async def get_jpeg(self, camera=None):
        if not self.images:
            raise SkillError("FakeRobot has no images; pass images=<folder of .jpg>")
        path = self.images[self._i % len(self.images)]
        self._i += 1
        return path.read_bytes()

    async def get_wrist_jpeg(self):
        return await self.get_jpeg()

    def _need_enabled(self):
        if self.mode != "holding":
            raise SkillError("arm not enabled (call enable first)")

    @staticmethod
    def _pose(name):
        poses = robot_skills.load_poses()
        if name not in poses:
            # offline: invent a plausible pose so skills can be exercised
            return [0.0, -0.8, 0.9, 0.6, 0.0]
        return poses[name]["joints"]
