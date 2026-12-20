"""Offline tests: FakeRobot + synthetic images + the wrist snapshots. No network, no robot.

    .venv/bin/python -m throwing.test_offline      (from the repo root)
    .venv/bin/python -m pytest throwing/test_offline.py
"""

import asyncio
import math
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

import robot_tools
from fake_robot import FakeRobot
from hebbian_rua.client.contract.server_api import JobCompiled, JobRunCompleted, JobWaypoint
from robot_skills import SPEED_LIMIT, SkillError
from throwing import learn, pick_cube, score, throw_skill, tools
from throwing.config import load_cfg
from throwing.throw_skill import HARD_MAX_SPEED, NotApproved, ThrowParams

SNAPSHOTS = Path(__file__).resolve().parent.parent / "snapshots"
if not SNAPSHOTS.exists():
    SNAPSHOTS = Path("/home/ranvir/robot-hackathon/snapshots")
TABLE = (165, 180, 190)
RED, BLUE = (40, 40, 210), (200, 90, 30)
MOTION_CALLS = {"move_to_joints", "move_to_pose", "move_to_xyz", "gripper", "throw_job"}
NO_FILE = Path("/nonexistent/config.json")


def cfg_for_test(**kw) -> dict:
    return load_cfg(NO_FILE, **kw)


def blank():
    return np.full((240, 320, 3), TABLE, np.uint8)


def finish(img) -> bytes:
    rng = np.random.default_rng(0)
    img = np.clip(img.astype(np.int16) + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    return cv2.imencode(".jpg", cv2.GaussianBlur(img, (3, 3), 0))[1].tobytes()


def square(img, cx, cy, half, col):
    cv2.rectangle(img, (int(cx - half), int(cy - half)), (int(cx + half), int(cy + half)), col, -1)


def draw_cup(img, cx, cy, r=30):
    cv2.circle(img, (cx, cy), r, (90, 90, 90), -1, cv2.LINE_AA)    # dark inside
    cv2.circle(img, (cx, cy), r, BLUE, 6, cv2.LINE_AA)             # rim from above


def approver(robot, answer=True):
    async def approve(name, args, preview):
        robot.calls.append(("approve", name, args))
        return answer
    return approve


def check_every_motion_approved(calls):
    for i, c in enumerate(calls):
        if c[0] in MOTION_CALLS:
            assert i > 0 and calls[i - 1][0] == "approve", f"unapproved motion {c} at {i}"


def check_speeds(calls, throw_cap):
    for c in calls:
        if c[0] in ("move_to_joints", "move_to_pose", "move_to_xyz"):
            assert c[-1] <= SPEED_LIMIT + 1e-9, c
        if c[0] == "throw_job":
            assert c[1]["speed"] <= min(throw_cap, HARD_MAX_SPEED) + 1e-9, c


class SimRobot(FakeRobot):
    """FakeRobot with a simulated table: a red cube that can be picked, and a blue cup
    seen from cup_view. Landing point of a throw depends on speed and pan."""

    J_TRUE = np.array([[0.0, -2.2], [-1.8, 0.0]])  # px per mm (cfg assumes 2.0)
    BEST_SPEED, BEST_PAN = 0.8, 0.09

    def __init__(self, cfg):
        super().__init__(images="/nonexistent", tool_mm=(200, 0, 150))
        self.cfg = cfg
        self.cube_xy = np.array([214.0, -9.0])
        self.view, self.held, self.landed = "other", False, None

    def reset_cube(self):
        self.cube_xy, self.landed = np.array([214.0, -9.0]), None

    async def move_to_pose(self, name, speed=0.3, **kw):
        await super().move_to_pose(name, speed, **kw)
        self.view = {self.cfg["pick_view_pose"]: "pick", self.cfg["cup_view_pose"]: "cup"}.get(name, "other")
        if self.view == "pick":
            self.tool = [0.2, 0.0, 0.15]

    async def move_to_joints(self, joints, speed=0.3, **kw):
        await super().move_to_joints(joints, speed, **kw)
        self.view = "other"

    async def gripper(self, opening, speed=None):
        await super().gripper(opening, speed)
        t = np.array(self.tool) * 1000
        if opening < 0.2 and not self.held and self.cube_xy is not None:
            if np.linalg.norm(t[:2] - self.cube_xy) < 8 and t[2] <= self.cfg["grasp_z_mm"] + 5:
                self.held, self.cube_xy = True, None
        elif opening >= 0.2 and self.held:
            self.held = False
            self.cube_xy = t[:2]  # dropped where it is

    def _log(self, *call):
        if call[0] == "throw_job" and self.held:
            s = call[1]
            along = 150 * (s["speed"] - self.BEST_SPEED)              # + = long
            left = 300 * (s["pan_offset"] - self.BEST_PAN)            # + = left
            self.landed, self.held = (along, left), False
        super()._log(*call)

    async def get_jpeg(self, camera=None):
        img = blank()
        if self.held:
            square(img, 160, 205, 40, RED)  # big blob, bottom centre
        elif self.view == "pick" and self.cube_xy is not None:
            t = np.array(self.tool) * 1000
            p = np.array(self.cfg["centre_px"]) + self.J_TRUE @ (self.cube_xy - t[:2])
            square(img, p[0], p[1], 9, RED)
        elif self.view == "cup":
            draw_cup(img, 160, 120)
            if self.landed is not None:
                along, left = self.landed
                square(img, 160 - left, 120 - along, 7, RED)
        return finish(img)


# ---- params / job ------------------------------------------------------------
def test_params_validation():
    deltas = dict(release_delta=[0, -0.3, -0.2, -0.1, 0], end_delta=[0, -0.5, -0.4, -0.3, 0])
    try:
        ThrowParams(**deltas)  # type: ignore[call-arg]
        raise AssertionError("swing_speed must be required")
    except TypeError:
        pass
    for bad in (3.0, 2.51, 0, -1, float("nan")):
        try:
            ThrowParams(swing_speed=bad, allow_fast=True, **deltas)
            raise AssertionError(f"speed {bad} accepted")
        except ValueError:
            pass
    try:
        ThrowParams(swing_speed=1.0, **deltas)
        raise AssertionError("fast without allow_fast accepted")
    except ValueError:
        pass
    assert ThrowParams(swing_speed=2.5, allow_fast=True, **deltas).swing_speed == 2.5
    assert ThrowParams.dry_run(swing_speed=2.0, allow_fast=True, **deltas).swing_speed == 0.5
    assert not ThrowParams.dry_run(**deltas).allow_fast
    for bad in (dict(release_lead=1.5), dict(release_gripper_opening=2.0),
                dict(release_delta=[0, 0, 0]), dict(release_joints=[0] * 5)):
        try:
            ThrowParams(swing_speed=0.5, **{**deltas, **bad})
            raise AssertionError(f"accepted {bad}")
        except ValueError:
            pass
    # per-joint ±0.6 rad guard, with explicit override
    big = dict(release_delta=[0, -0.3, -0.2, -0.1, 0], end_delta=[0, -0.9, 0, 0, 0])
    p = ThrowParams(swing_speed=0.5, **big)
    try:
        throw_skill.plan(p, [0, -1, 1, 0.5, 0])
        raise AssertionError("0.9 rad delta accepted")
    except SkillError:
        pass
    p = ThrowParams(swing_speed=0.5, allow_large_delta=True, max_joint_delta=1.0, **big)
    throw_skill.plan(p, [0, -1, 1, 0.5, 0])
    abs_p = ThrowParams(swing_speed=0.5, release_joints=[0, -1.3, 1, 0.5, 0],
                        end_joints=[0, -1.7, 1, 0.5, 0])
    try:
        throw_skill.plan(abs_p, [0, -1, 1, 0.5, 0])
        raise AssertionError("absolute end 0.7 rad away accepted")
    except SkillError:
        pass


def test_build_job():
    start = [0.1, -1.0, 1.0, 0.5, 0.0]
    p = ThrowParams(swing_speed=0.5, release_delta=[0, -0.3, -0.2, -0.2, 0],
                    end_delta=[0, -0.5, -0.4, -0.3, 0], release_lead=0.2, pan_offset=0.05)
    job = throw_skill.build_throw_job("arm1", p, start)
    assert len(job.steps) == 1 and list(job.steps[0].arms) == ["arm1"]
    move = job.steps[0].arms["arm1"]
    assert move.kind == "move" and move.max_joint_speed == 0.5
    assert all(isinstance(w, JobWaypoint) for w in move.waypoints) and len(move.waypoints) == 2
    hold, rel = move.waypoints
    assert hold.gripper_opening == 0.0 and rel.gripper_opening == 1.0
    assert np.allclose(rel.at.joints, [0.1, -1.3, 0.8, 0.3, 0.0])  # start already panned
    assert np.allclose(hold.at.joints, np.array(start) + 0.8 * (np.array(rel.at.joints) - start))
    assert np.allclose(move.goal.joints, [0.1, -1.5, 0.6, 0.2, 0.0])
    job.model_dump(mode="json")  # serialisable for the server
    p0 = ThrowParams(swing_speed=0.4, release_delta=[0] * 5, end_delta=[0, -0.1, 0, 0, 0])
    assert len(throw_skill.build_throw_job("a", p0, start).steps[0].arms["a"].waypoints) == 1


# ---- throw execution paths ----------------------------------------------------------
class ServerRobot(FakeRobot):
    """FakeRobot with a mocked .server, to exercise the real-robot code path."""

    def __init__(self, compiled=True, completed=True):
        super().__init__(images="/nonexistent")
        self.fresh = 0
        self.started = []
        outer = self

        class Server:
            async def compile_job(self, job):
                return mock.Mock(spec=JobCompiled) if compiled else SimpleNamespace(diagnostics=["nope"])

            async def start_job_execution(self, job, *, purpose, expected_revisions):
                outer.started.append((job, purpose, expected_revisions))

                class Handle:
                    async def wait(self_inner):
                        phase = mock.Mock(spec=JobRunCompleted) if completed else "failed"
                        return SimpleNamespace(phase=phase)
                return Handle()

        self.server = Server()

    async def ensure_fresh(self):
        self.fresh += 1


def throw_params(speed=0.5, **kw):
    return tools.make_params(cfg_for_test(allow_fast=True), speed, **kw)


def run(coro):
    return asyncio.run(coro)


def test_throw_real_path_mocked_server():
    async def go():
        r = ServerRobot()
        await r.enable()
        out = await throw_skill.throw(r, throw_params(1.2), approver(r))
        assert out["ok"] and len(r.started) == 1
        job, purpose, rev = r.started[0]
        assert rev == {"fake-arm": r.revision} and "1.2" in purpose and r.fresh >= 2
        assert not any(c[0] == "throw_job" for c in r.calls)  # ran on the "server"
        check_every_motion_approved(r.calls)

        bad = ServerRobot(compiled=False)
        await bad.enable()
        try:
            await throw_skill.throw(bad, throw_params(), approver(bad))
            raise AssertionError("rejected compile ran")
        except SkillError as e:
            assert "rejected" in str(e)
        assert not bad.started and [c for c in bad.calls if c[:2] == ("approve", "throw")] == []

        fail = ServerRobot(completed=False)
        await fail.enable()
        try:
            await throw_skill.throw(fail, throw_params(), approver(fail))
            raise AssertionError("failed run reported ok")
        except SkillError:
            pass
    run(go())


def test_denied_throw_does_not_move():
    async def go():
        r = FakeRobot(images="/nonexistent")
        await r.enable()
        n = len(r.calls)
        try:
            await throw_skill.throw(r, throw_params(), approver(r, False))
            raise AssertionError("denied throw ran")
        except NotApproved:
            pass
        assert not [c for c in r.calls[n:] if c[0] in MOTION_CALLS]
        # interface wraps it as ok=False
        iface = robot_tools.RobotInterface(r, robot_tools.deny_all)
        tools.register(iface, cfg_for_test())
        res = await iface.execute("throw", {"swing_speed": 0.5, "release_lead": 0, "pan_offset": 0})
        assert res["ok"] is False and "not approved" in res["error"]
        res = await iface.execute("throw", {"swing_speed": 3.0, "release_lead": 0, "pan_offset": 0})
        assert res["ok"] is False and "hard cap" in res["error"]
        res = await iface.execute("throw", {"swing_speed": 1.0, "release_lead": 0, "pan_offset": 0})
        assert res["ok"] is False and "allow_fast" in res["error"]
    run(go())


def test_drop_shot():
    async def go():
        r = FakeRobot(images="/nonexistent")
        await r.enable()
        out = await throw_skill.drop_shot(r, "cup_drop", approver(r), speed=2.0)
        assert out["ok"] and r.gripper_opening == 1.0
        check_every_motion_approved(r.calls)
        check_speeds(r.calls, 0.5)
    run(go())


# ---- vision -----------------------------------------------------------------
def test_score_synthetic_and_aruco():
    cfg = cfg_for_test()
    cases = {(0, 0): "hit", (0, -60): "miss-long", (0, 60): "miss-short",
             (-60, 10): "miss-left", (60, -10): "miss-right"}
    for (dx, dy), want in cases.items():
        img = blank()
        draw_cup(img, 160, 120)
        square(img, 160 + dx, 120 + dy, 7, RED)
        got = score.score_image(finish(img), cfg)
        assert got["result"] == want, (dx, dy, got)
    img = blank()
    draw_cup(img, 160, 120)
    assert score.score_image(finish(img), cfg)["result"] == "no_cube"
    assert score.score_image(finish(blank()), cfg)["result"] == "no_cup"

    tag = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), 7, 50)
    img = np.full((240, 320, 3), 255, np.uint8)
    img[70:120, 60:110] = cv2.cvtColor(tag, cv2.COLOR_GRAY2BGR)  # tag centre ~ (85, 95)
    square(img, 200, 140, 7, RED)
    acfg = cfg_for_test(cup_aruco_id=7, aruco_offset_px=[115, 25], cup_radius_px=30)
    got = score.score_image(finish(img), acfg)
    assert got["cup_by"] == "aruco" and got["result"] == "hit", got
    assert score.score_image(finish(img), cfg_for_test(cup_aruco_id=3))["result"] == "no_cup"


def test_snapshots_do_not_crash():
    snaps = sorted(SNAPSHOTS.glob("*.jpg"))
    assert snaps, f"no snapshots in {SNAPSHOTS}"
    cfg = cfg_for_test()
    for s in snaps:
        jpeg = s.read_bytes()
        assert score.score_image(jpeg, cfg)["result"] in score.RESULTS
        assert isinstance(pick_cube.holding_cube(jpeg, cfg)["holding"], bool)

    async def go():
        r = FakeRobot(images=SNAPSHOTS)
        await r.enable()
        out = await pick_cube.pick_cube(r, cfg, approver(r))
        assert isinstance(out, dict) and "ok" in out
        check_every_motion_approved(r.calls)
        check_speeds(r.calls, 0.5)
    run(go())


def test_pick_cube_sim_and_failed_grasp():
    async def go():
        cfg = cfg_for_test()
        r = SimRobot(cfg)
        await r.enable()
        out = await pick_cube.pick_cube(r, cfg, approver(r))
        assert out["ok"] and r.held, out
        assert 1 <= out["centre"]["steps"] <= 8
        nudges = [c for c in r.calls if c[0] == "move_to_xyz"]
        assert min(c[1][2] for c in nudges) >= 20
        check_every_motion_approved(r.calls)
        check_speeds(r.calls, 0.5)
        # wrong gain sign: never converges, gives up after 8 bounded steps
        bad = cfg_for_test(px_to_mm=[[0.0, 0.5], [0.5, 0.0]])
        r2 = SimRobot(bad)
        await r2.enable()
        out = await pick_cube.pick_cube(r2, bad, approver(r2))
        assert not out["ok"] and not r2.held
        steps = [c for c in r2.calls if c[0] == "move_to_xyz"]
        assert len(steps) <= 8
        prev = None
        for c in steps:
            if prev is not None:
                assert max(abs(a - b) for a, b in zip(c[1], prev)) <= 15 + 1
            prev = c[1]
    run(go())


# ---- learning -------------------------------------------------------------------
def test_learn_caps_and_fallback():
    cfg = cfg_for_test(learn_max_speed=1.0)
    p = throw_params(0.5).to_dict()
    p["allow_fast"] = False
    for _ in range(20):
        p = learn.rule(p, "miss-short", cfg)[0]
    assert p["swing_speed"] == 0.5  # allow_fast False: stays at 0.5 ...
    assert p["release_lead"] in (0.0, cfg["lead_max"])  # ... then lead hits its bound
    p = throw_params(0.5).to_dict()
    for _ in range(30):
        p = learn.rule(p, "miss-short", cfg)[0]
        assert p["swing_speed"] <= 1.0 + 1e-9
    for _ in range(30):
        p = learn.rule(p, "miss-left", cfg)[0]
        assert abs(p["pan_offset"]) <= cfg["pan_max"] + 1e-9
    assert learn.rule(p, "hit", cfg)[1] is None

    async def boom(*a, **k):
        raise RuntimeError("no network in tests")

    async def greedy(*a, **k):
        return {"knob": "swing_speed", "direction": "increase", "reason": "go faster"}

    async def go():
        base = throw_params(0.5).to_dict()
        with mock.patch.object(learn, "llm_choice", boom):
            s = await learn.suggest(base, {"result": "miss-short"}, cfg, use_llm=True)
            assert s["source"] == "rule" and "llm failed" in s["reason"]
            assert s["change"]["knob"] == "swing_speed"
        with mock.patch.object(learn, "llm_choice", greedy):
            p = base
            for _ in range(20):
                p = (await learn.suggest(p, {"result": "miss-short"}, cfg, use_llm=True))["params"]
            assert p["swing_speed"] <= 1.0 + 1e-9
    run(go())

    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "log.json"
        learn.record({"swing_speed": 0.5}, {"result": "hit", "jpeg": b"x"}, path)
        log = learn.record({"swing_speed": 0.6}, {"result": "miss-long"}, path)
        assert len(log) == 2 and "jpeg" not in log[0]["result"]


# ---- the whole loop -------------------------------------------------------------
def test_full_loop_pick_throw_score_learn():
    async def go():
        cfg = cfg_for_test(allow_fast=True, learn_max_speed=1.2)
        r = SimRobot(cfg)
        approve = approver(r)
        iface = robot_tools.RobotInterface(r, approve)
        with tempfile.TemporaryDirectory() as d:
            log_path = Path(d) / "log.json"
            tools.register(iface, cfg, log_path=log_path)
            names = {s["name"] for s in robot_tools.SPECS}
            assert tools.NAMES <= names and tools.NAMES <= robot_tools.MOTION
            assert (await iface.execute("enable"))["ok"]
            nxt = {"swing_speed": 0.5, "release_lead": 0.0, "pan_offset": 0.0}
            results = []
            for _ in range(10):
                r.reset_cube()
                got = await iface.execute("pick_cube")
                assert got["ok"], got
                got = await iface.execute("throw", nxt)
                assert got["ok"], got
                got = await iface.execute("score_shot", {"use_llm": False})
                assert got["ok"], got
                results.append(got["score"]["result"])
                if results[-1] == "hit":
                    break
                nxt = got["next"]
                assert got["change"] is not None
            print("   throws:", results)
            assert results[-1] == "hit", results
            assert len(learn.load_log(log_path)) == len(results)
        res = await iface.execute("drop_shot")
        assert res["ok"], res
        check_every_motion_approved(r.calls)
        check_speeds(r.calls, cfg["learn_max_speed"])
        assert all(c[1]["waypoints"] >= 1 for c in r.calls if c[0] == "throw_job")
    run(go())


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"all {len(tests)} throwing tests passed")
