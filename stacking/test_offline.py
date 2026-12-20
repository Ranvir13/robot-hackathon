"""Offline tests: synthetic images + a simulated FakeRobot. No network, no robot.

    .venv/bin/python -m stacking.test_offline      (from the repo root)
    .venv/bin/python -m pytest stacking/test_offline.py
"""

import asyncio
import json
import math
import tempfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

import robot_tools
from fake_robot import FakeRobot
from robot_skills import SkillError
from stacking import calibrate, cups, planner, runner, skills, tools

SNAPSHOTS = Path(__file__).resolve().parent.parent / "snapshots"
if not SNAPSHOTS.exists():
    SNAPSHOTS = Path("/home/ranvir/robot-hackathon/snapshots")
TABLE = (165, 180, 190)
BGR = {"red": (40, 40, 210), "blue": (200, 90, 30), "green": (60, 170, 60)}
S = 0.8  # survey px per mm


def survey_pixel(x, y):  # ground truth camera model of the synthetic survey view
    return 160 - y * S, 120 - (x - 250) * S


def make_cal() -> dict:
    pairs = [(survey_pixel(x, y), (x, y)) for x, y in [(380, 150), (380, -150), (120, -150), (120, 150)]]
    H, report = calibrate.compute_homography(pairs)
    return {"H": H.tolist(), "report": report, "camera_mm": None}


def draw_cup(img, px, py, r, colour):
    col = BGR[colour]
    cv2.circle(img, (int(px), int(py)), int(r), col, -1, cv2.LINE_AA)
    cv2.circle(img, (int(px), int(py)), int(r * 0.75), tuple(int(c * 0.7) for c in col), -1, cv2.LINE_AA)
    cv2.circle(img, (int(px), int(py)), int(r), (235, 235, 235), 2, cv2.LINE_AA)


def finish(img) -> bytes:
    rng = np.random.default_rng(0)
    img = np.clip(img.astype(np.int16) + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    return cv2.imencode(".jpg", cv2.GaussianBlur(img, (3, 3), 0))[1].tobytes()


def blank():
    return np.full((240, 320, 3), TABLE, np.uint8)


class SimRobot(FakeRobot):
    """FakeRobot whose camera renders the simulated table, and whose gripper really
    picks and drops cups. Each motion consumes one approval token."""

    J_TRUE = np.array([[0.0, -1.7], [-2.3, 0.0]])  # px per mm at hover scale (cfg assumes 2.0)
    SURVEY_ERR_MM = np.array([12.0, -8.0])  # calibration/parallax error the close-up must fix

    def __init__(self, world, cfg, slip=()):
        super().__init__(images="/nonexistent", tool_mm=(250, 0, 300))
        self.cfg = cfg
        self.stacks = [{"xy": np.array(xy, float), "cups": [(cid, col)]} for cid, col, xy in world]
        self.held = None
        self.slip = set(slip)  # cup ids whose first grasp fails
        self.at_survey = False
        self.tokens = 0
        self.speeds, self.min_z = [], 1e9

    def _use_token(self, speed=None):
        assert self.tokens > 0, "motion without approval"
        self.tokens -= 1
        if speed is not None:
            self.speeds.append(speed)

    async def move_to_pose(self, name, speed=0.3, **kw):
        self._use_token(speed)
        await super().move_to_pose(name, speed, **kw)
        self.at_survey, self.tool = name == "survey", [0.25, 0.0, 0.40]

    async def move_to_xyz(self, xyz_m, speed=0.3, **kw):
        self._use_token(speed)
        await super().move_to_xyz(xyz_m, speed, **kw)
        self.at_survey = False
        self.min_z = min(self.min_z, xyz_m[2] * 1000)

    def _xyz(self):
        return np.array(self.tool) * 1000

    def _rim(self, st):
        return skills.rim_z(self.cfg, len(st["cups"]))

    async def gripper(self, opening, speed=None):
        self._use_token(speed or 0.5)
        await super().gripper(opening, speed)
        t, off = self._xyz(), np.array(self.cfg["rim_offset_mm"])
        if opening <= 0.2 and self.held is None:
            for k, st in enumerate(self.stacks):
                cid = st["cups"][-1][0]
                close = np.linalg.norm(st["xy"] + off - t[:2]) < 10
                if len(st["cups"]) == 1 and close and t[2] <= self._rim(st) - 5:
                    if cid in self.slip:
                        self.slip.discard(cid)
                        return
                    self.held = st["cups"][0]
                    del self.stacks[k]
                    return
        elif opening > 0.2 and self.held is not None:
            cup_xy = t[:2] - off
            for st in self.stacks:
                if np.linalg.norm(st["xy"] - cup_xy) < 15:
                    st["cups"].append(self.held)
                    break
            else:
                self.stacks.append({"xy": cup_xy, "cups": [self.held]})
            self.held = None

    async def get_jpeg(self, camera=None):
        img = blank()
        if self.at_survey:
            for st in self.stacks:
                draw_cup(img, *survey_pixel(*(st["xy"] + self.SURVEY_ERR_MM)), 40 * S, st["cups"][-1][1])
            return finish(img)
        t, off = self._xyz(), np.array(self.cfg["rim_offset_mm"])
        holding = self.held is not None
        centre = np.array(self.cfg["place_centre_px" if holding else "centre_px"], float)
        for st in self.stacks:
            scale = max(t[2] - self._rim(st), 10) / self.cfg["z_hover_mm"]
            p = centre + self.J_TRUE @ (st["xy"] + off - t[:2]) / scale
            draw_cup(img, p[0], p[1], 40 * 2.0 / scale, st["cups"][-1][1])
        if holding:
            x0, y0, x1, y1 = self.cfg["grasp_region"]
            cv2.rectangle(img, (int(x0 * 320), int(y0 * 240)), (int(x1 * 320), 239), BGR[self.held[1]], -1)
        return finish(img)


WORLD = [("A", "red", (320, 120)), ("B", "red", (180, -60)), ("C", "blue", (330, -110)),
         ("D", "blue", (190, 110)), ("E", "green", (250, 10))]


def approver(sim, log):
    async def approve(name, args, preview):
        log.append((name, args, preview))
        assert args.get("speed", 0) <= 0.5
        sim.tokens += 1
        return True
    return approve


# ---- tests ------------------------------------------------------------------
def test_homography_round_trip():
    cal = make_cal()
    assert cal["report"]["max_mm"] < 0.01, cal["report"]
    for x, y in [(250, 0), (300, -80), (150, 120)]:
        px, py = calibrate.table_to_pixel(x, y, cal)
        assert np.allclose((px, py), survey_pixel(x, y), atol=1e-6)
        assert np.allclose(calibrate.pixel_to_table(px, py, cal), (x, y), atol=1e-6)
    # noisy hand-guided readings: error report reflects it
    pairs = [(survey_pixel(x, y), (x + dx, y)) for (x, y), dx in
             zip([(380, 150), (380, -150), (120, -150), (120, 150), (250, 0)], [0, 0, 0, 0, 4])]
    _, rep = calibrate.compute_homography(pairs)
    assert 0.5 < rep["max_mm"] < 5, rep
    # parallax: rim 100 mm up, camera 400 mm up at (250, 0): pulled 1/4 toward the camera
    x, y = calibrate.parallax_correct((350, 40), 100, {"camera_mm": [250, 0, 400]})
    assert math.isclose(x, 325) and math.isclose(y, 30)


def test_aruco_markers_to_homography():
    img = blank()
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    truth = {0: (330, 110), 1: (330, -110), 2: (160, -110), 3: (160, 110)}
    for i, (x, y) in truth.items():
        m = cv2.cvtColor(cv2.aruco.generateImageMarker(dic, i, 36), cv2.COLOR_GRAY2BGR)
        m = cv2.copyMakeBorder(m, 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        px, py = survey_pixel(x, y)
        x0, y0 = int(round(px - 24)), int(round(py - 24))
        img[y0:y0 + 48, x0:x0 + 48] = m
    seen = calibrate.marker_pixels(img)
    assert sorted(seen) == [0, 1, 2, 3], seen
    H, rep = calibrate.compute_homography([(seen[i], truth[i]) for i in truth])
    assert rep["max_mm"] < 2.0, rep
    path = Path(tempfile.mkdtemp()) / "calibration.json"
    calibrate.save(H, [(seen[i], truth[i]) for i in truth], rep, path=path)
    cal = calibrate.load(path)
    assert np.allclose(calibrate.pixel_to_table(*survey_pixel(250, 0), cal), (250, 0), atol=2.0)


def test_detect_synthetic_cups():
    img = blank()
    for _, col, xy in WORLD:
        draw_cup(img, *survey_pixel(*xy), 40 * S, col)
    found = cups.detect_cups(finish(img), make_cal())
    assert sorted(c["colour"] for c in found) == ["blue", "blue", "green", "red", "red"], found
    for _, col, xy in WORLD:
        best = min((c for c in found if c["colour"] == col),
                   key=lambda c: math.dist(c["table_xy_mm"], xy))
        assert math.dist(best["table_xy_mm"], xy) < 4, (best, xy)
        assert abs(best["radius_px"] - 40 * S) < 4
    assert sum(c["rim"] for c in found) >= 4, "Hough rim fusion should match most cups"
    assert len({c["id"] for c in found}) == 5
    # oblique view: rims look like ellipses
    img3 = blank()
    for (px, py), col in [((80, 120), "red"), ((230, 110), "blue")]:
        cv2.ellipse(img3, (px, py), (34, 24), 0, 0, 360, BGR[col], -1)
        cv2.ellipse(img3, (px, py), (25, 17), 0, 0, 360, tuple(int(c * 0.7) for c in BGR[col]), -1)
    el = cups.detect_cups(finish(img3))
    assert sorted(c["colour"] for c in el) == ["blue", "red"], el
    assert all(math.dist((c["px"], c["py"]), p) < 4 for c, p in
               zip(sorted(el, key=lambda c: c["px"]), [(80, 120), (230, 110)]))
    # partial/odd shapes: a red bar is not a cup
    img2 = blank()
    cv2.rectangle(img2, (40, 40), (200, 70), BGR["red"], -1)
    assert cups.detect_cups(finish(img2)) == []
    # real (room) snapshots: must not crash
    for p in sorted(SNAPSHOTS.glob("*.jpg"))[:5]:
        print(f"   {p.name}: {len(cups.detect_cups(p.read_bytes()))} cup candidates")


def test_planner_deterministic_and_validation():
    found = [{"id": "red1", "colour": "red", "px": 60, "py": 60, "radius_px": 32},
             {"id": "red2", "colour": "red", "px": 150, "py": 115, "radius_px": 32},
             {"id": "red3", "colour": "red", "px": 260, "py": 200, "radius_px": 25},
             {"id": "blue1", "colour": "blue", "px": 250, "py": 60, "radius_px": 32}]
    plan = planner.deterministic_plan(found)
    assert planner.validate_plan(plan, found) is None
    assert {s["target_id"] for s in plan if s["action"] == "place_into"} == {"red2"}  # big + central
    bad = [{"action": "pick", "cup_id": "red1", "target_id": None},
           {"action": "place_into", "cup_id": "red1", "target_id": "red9"}]
    assert "unknown" in planner.validate_plan(bad, found)
    chain = [{"action": "pick", "cup_id": "red1", "target_id": None},
             {"action": "place_into", "cup_id": "red1", "target_id": "red2"},
             {"action": "pick", "cup_id": "red3", "target_id": None},
             {"action": "place_into", "cup_id": "red3", "target_id": "red1"}]
    assert "already inside" in planner.validate_plan(chain, found)

    class FakeClient:  # stands in for AsyncOpenAI: returns canned JSON
        def __init__(self, steps):
            self.responses = SimpleNamespace(create=self._create)
            self.steps, self.seen = steps, None

        async def _create(self, **kw):
            self.seen = kw
            if isinstance(self.steps, Exception):
                raise self.steps
            return SimpleNamespace(output_text=json.dumps({"steps": self.steps, "comment": ""}))

    good = [{"action": "pick", "cup_id": "red1", "target_id": None},
            {"action": "place_into", "cup_id": "red1", "target_id": "blue1"}]
    fc = FakeClient(good)
    r = asyncio.run(planner.make_plan(found, "red on blue", True, client=fc))
    assert r["source"] == "llm" and r["plan"] == good
    assert "xy" not in json.dumps(fc.seen["input"]) and fc.seen["text"]["format"]["strict"]
    r = asyncio.run(planner.make_plan(found, "x", True, client=FakeClient(bad)))
    assert r["source"] == "deterministic" and "rejected" in r["note"]
    r = asyncio.run(planner.make_plan(found, "x", True, client=FakeClient(RuntimeError("offline"))))
    assert r["source"] == "deterministic" and "failed" in r["note"]


async def _run_full(cfg, slip=(), plan_fn=planner.deterministic_plan):
    sim, log = SimRobot(WORLD, cfg, slip), []
    approve = approver(sim, log)
    await sim.enable()
    cal = make_cal()
    found, _ = await skills.survey(sim, cfg, approve, cal)
    result = await runner.run_plan(sim, plan_fn(found), found, cfg, approve, cal)
    return sim, log, result


def test_full_plan_on_sim():
    cfg = skills.load_cfg(path=Path("/nonexistent"))
    sim, log, result = asyncio.run(_run_full(cfg, slip={"A", "B", "C", "D"}))
    assert result["ok"], result
    assert result["done"] == 2 and sorted(result["stacks"].values()) == [2, 2]
    sizes = sorted(len(st["cups"]) for st in sim.stacks)
    assert sizes == [1, 2, 2], sim.stacks
    colours = [{c for _, c in st["cups"]} for st in sim.stacks]
    assert all(len(c) == 1 for c in colours), "sorted by colour"
    assert any(h.get("attempt") == 2 for h in result["history"]), "retry after slipped grasp"
    assert max(sim.speeds) <= 0.5 and sim.min_z >= 20
    assert sim.tokens == 0 and len(log) == sum(c[0] in ("move_to_pose", "move_to_xyz", "gripper")
                                               for c in sim.calls)
    rc = [h["recentre"]["steps"] for h in result["history"] if "recentre" in h]
    assert all(h["recentre"]["ok"] for h in result["history"] if "recentre" in h)
    assert sum(rc) > 0, "survey error should need close-up nudges"
    print(f"   {len(log)} approved motions, re-centre steps per approach: {rc}")


def test_one_tower_red_on_top():
    cfg = skills.load_cfg(path=Path("/nonexistent"))

    def tower(found):  # what an LLM might return for "one tower, red on top"
        base = next(c for c in found if c["colour"] == "green")
        order = sorted((c for c in found if c is not base), key=lambda c: c["colour"] == "red")
        return [s for c in order for s in (
            {"action": "pick", "cup_id": c["id"], "target_id": None},
            {"action": "place_into", "cup_id": c["id"], "target_id": base["id"]})]

    cfg["z_carry_mm"] = 300  # 5-cup tower needs more clearance
    sim, _, result = asyncio.run(_run_full(cfg, plan_fn=tower))
    assert result["ok"], result
    assert len(sim.stacks) == 1 and sim.stacks[0]["cups"][-1][1] == "red"


def test_repeated_failure_stops_and_dry_run():
    cfg = skills.load_cfg(path=Path("/nonexistent"), recentre_max_steps=1, px_to_mm=[[0, 0.5], [0.5, 0]])
    sim, _, result = asyncio.run(_run_full(cfg))  # wrong-sign gains: never converges
    assert not result["ok"] and "failed twice" in result["reason"], result
    assert sim.held is None and sim.min_z >= 20
    cfg = skills.load_cfg(path=Path("/nonexistent"), dry_run=True)
    sim, log, result = asyncio.run(_run_full(cfg))
    assert result["ok"] and len(sim.stacks) == 5 and sim.held is None
    assert not any(n == "gripper" for n, _, _ in log)
    assert sim.min_z >= skills.rim_z(cfg) + cfg["z_hover_mm"] - 1


def test_refused_approval_stops():
    cfg = skills.load_cfg(path=Path("/nonexistent"))
    sim = SimRobot(WORLD, cfg)

    async def go():
        await sim.enable()
        n = {"k": 0}

        async def approve(name, args, preview):
            n["k"] += 1
            ok = n["k"] <= 3  # survey + 2 moves, then the operator says no
            sim.tokens += ok
            return ok
        found, _ = await skills.survey(sim, cfg, approve, make_cal())
        return await runner.run_plan(sim, planner.deterministic_plan(found), found, cfg, approve)
    result = asyncio.run(go())
    assert not result["ok"] and "not approved" in result["reason"]


def test_gain_calibration_recovers_matrix():
    cfg = skills.load_cfg(path=Path("/nonexistent"))
    sim = SimRobot(WORLD, cfg)
    approve = approver(sim, [])

    async def go():
        await sim.enable()
        x, y = np.array(WORLD[4][2]) + cfg["rim_offset_mm"]
        sim.tokens += 1
        await sim.move_to_xyz([x / 1000, y / 1000, (skills.rim_z(cfg) + cfg["z_hover_mm"]) / 1000])
        return await skills.calibrate_gains(sim, approve, cfg, "green", skills.rim_z(cfg))
    r = asyncio.run(go())
    assert np.allclose(r["px_to_mm"], np.linalg.inv(SimRobot.J_TRUE), atol=0.05), r


def test_tools_register():
    cfg = skills.load_cfg(path=Path("/nonexistent"))
    sim = SimRobot(WORLD, cfg)
    log = []
    iface = robot_tools.RobotInterface(sim, approve=approver(sim, log))
    tools.register(iface, cfg)
    tools.register(iface, cfg)  # idempotent
    names = [s["name"] for s in robot_tools.TOOLS]
    for n in tools.NAMES:
        assert names.count(n) == 1 and n in robot_tools.MOTION
    for s in tools.SPECS:
        assert s["type"] == "function" and s["parameters"]["additionalProperties"] is False
        assert set(s["parameters"]["required"]) == set(s["parameters"]["properties"])

    async def go():
        await sim.enable()
        original = calibrate.load
        calibrate.load = make_cal  # no calibration.json offline
        try:
            d = await iface.execute("detect_cups", {"go_to_survey": True})
            assert d["ok"] and len(d["cups"]) == 5
            assert not (await iface.execute("place_into", {"target_id": "red1"}))["ok"]
            p = await iface.execute("pick_cup", {"cup_id": "red1"})
            assert p["ok"], p
            q = await iface.execute("place_into", {"target_id": "red2"})
            assert q["ok"], q
            return await iface.execute("run_stack_plan", {"goal": "", "use_llm": False})
        finally:
            calibrate.load = original
    r = asyncio.run(go())
    assert r["ok"] and r["plan_source"] == "deterministic", r
    assert sorted(len(st["cups"]) for st in sim.stacks) == [1, 2, 2]


if __name__ == "__main__":
    tests = [(k, v) for k, v in dict(globals()).items() if k.startswith("test_")]
    for name, fn in tests:
        print(f"== {name}")
        fn()
    print(f"\nall {len(tests)} tests passed")
