"""Offline regression checks for the supervised M tape test."""

import time
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fake_robot import FakeRobot
from robot_tools import RobotInterface, deny_all
from stacking import tape


class TapeFake(FakeRobot):
    async def move_to_joints(self, joints, speed, *, expected_revision, purpose):
        assert expected_revision == self.revision
        assert speed == .15
        await super().move_to_joints(joints, speed)
        name = next(k for k, q in tape.segment().items() if q == joints)
        self.tool[2] = tape.LEVELS[name][1] / 1000

    async def gripper(self, opening, speed):
        assert speed == .25
        await super().gripper(opening, speed)


class TestTape(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.r = TapeFake(tool_mm=(204, 0, 97))
        self.r.mode = "holding"
        self.r.joints = tape.segment()["top"]
        self.r.gripper_opening = .70
        self.i = RobotInterface(self.r, approve=AsyncMock(return_value=True))
        tape.register(self.i)
        self.addCleanup(patch.stopall)
        patch("stacking.tape.asyncio.sleep", new_callable=AsyncMock).start()

    async def step(self, step):
        return await self.i.execute("tape_step", {"step": step})

    async def test_cycle(self):
        stages = "approach rim pinch narrow part_close close lift approach lift pinch open rim approach top".split()
        for name in stages:
            result = await self.step(name)
            self.assertTrue(result["ok"], result)
            self.assertIn("unverified", result["grasp"])
        self.assertEqual(self.i.approve.await_count, len(stages))
        self.assertEqual(len(self.r.calls), len(stages))
        self.assertEqual(self.r.gripper_opening, .70)

    async def test_reject_denial(self):
        self.i.approve = deny_all
        self.assertFalse((await self.step("approach"))["ok"])
        self.assertFalse(self.r.calls)

    async def test_no_long_descent_or_release_at_height(self):
        for step in ("pinch", "close", "open", "narrow", "part_close", "other"):
            self.assertFalse((await self.step(step))["ok"], step)
        self.assertFalse(self.r.calls)

    async def test_interrupted_preview(self):
        async def interrupted(*args):
            self.r.revision += 1
            return True
        self.i.approve = interrupted
        self.assertFalse((await self.step("approach"))["ok"])
        self.assertFalse(self.r.calls)

    async def test_drift(self):
        async def drift(*args):
            self.r.joints[1] += .02
            return True
        self.i.approve = drift
        self.assertFalse((await self.step("approach"))["ok"])
        self.assertFalse(self.r.calls)

    async def test_feedback(self):
        st = await self.r.state()
        for k, v in (("fault", "feedback lost"), ("interlocks", ["stop"]),
                     ("mode", "disabled"), ("mode", "moving"), ("active_trip", "trip"),
                     ("sampled_unix_nano", SimpleNamespace(root=str(time.time_ns()-5_000_000_000)))):
            with self.subTest(k=k):
                with self.assertRaises(tape.SkillError):
                    tape.check(SimpleNamespace(**{**vars(st), k: v}))

    async def test_pose_changed(self):
        with patch("stacking.tape.load_poses", return_value={}):
            self.assertFalse((await self.step("approach"))["ok"])
        self.assertFalse(self.r.calls)


if __name__ == "__main__":
    unittest.main()
