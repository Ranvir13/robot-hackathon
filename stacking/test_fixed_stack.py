import time
import unittest
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

from fake_robot import FakeRobot
from robot_skills import SkillError
from robot_tools import RobotInterface
from stacking.fixed_stack import NAMES, execute, layout


class Device(FakeRobot):
    def __init__(self):
        super().__init__()
        self.mode = "holding"
        self.gripper_opening = .3
        self.poses = {n: dict(joints=[x, z, 0, 0, 0], tool_position=[.2, x, z])
                      for n, (x, z) in zip(NAMES, [(-.12, .12), (-.12, .04),
                                                   (0, .12), (0, .035), (.12, .12)])}
        self.joints = self.poses["carry_L"]["joints"]
        self.block = False

    async def state(self):
        s = await super().state()
        s.tool.position = [.2, *self.joints[:2]]
        s.sampled_unix_nano = NS(root=str(time.time_ns()))
        jaw = self.calls and self.calls[-1][0] == "gripper"
        result = NS(kind="stopped_short" if self.block else "reached")
        s.last_command = NS(command_id=str(self.revision), command=NS(kind="gripper" if jaw else "move"),
                            phase=NS(completion=NS(outcome="completed", gripper=result)))
        return s

    async def move_to_joints(self, joints, speed, *, purpose, expected_revision):
        assert speed == .15 and self.revision == expected_revision
        await super().move_to_joints(joints, speed)


class FixedStack(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.robot = Device()
        self.iface = RobotInterface(self.robot, approve=AsyncMock(return_value=True))

    async def attempt(self):
        with patch("stacking.fixed_stack.asyncio.sleep", new_callable=AsyncMock):
            await execute(self.iface, self.robot.poses, self.robot.arm_name, .3, .1)

    async def test_path(self):
        await self.attempt()
        self.assertEqual([c.args[0] for c in self.iface.approve.await_args_list],
                         "pinch_L close carry_L carry_M open pinch_pair_M close carry_M carry_R open".split())

    async def test_stopped_short_even_if_opening_matches(self):
        self.robot.block = True
        with self.assertRaisesRegex(SkillError, "stopped short"):
            await self.attempt()
        self.assertEqual(len(self.robot.calls), 2)

    async def test_unchanged_jaws(self):
        self.robot.gripper = AsyncMock()
        with self.assertRaisesRegex(SkillError, "jaw opening"):
            await self.attempt()
        self.assertEqual(len(self.robot.calls), 1)

    async def test_moved_during_approval(self):
        async def changed(*args):
            self.robot.revision += 1
            return True
        self.iface.approve = changed
        with self.assertRaises(SkillError):
            await self.attempt()
        self.assertFalse(self.robot.calls)

    def test_missing_and_derived(self):
        with self.assertRaises(SkillError):
            layout({})
        self.robot.poses["carry_L"]["derived"] = True
        with self.assertRaises(SkillError):
            layout(self.robot.poses)
