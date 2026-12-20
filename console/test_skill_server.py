"""Safety tests for the Skydive/voice skill server (docs/PLAN_skydive.md §8).

    .venv/bin/python console/test_skill_server.py

Runs the real aiohttp app with --fake (simulated table, no robot, no network).
"Remote" clients are simulated with an X-Test-Remote header.
"""

import asyncio
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from aiohttp.test_utils import TestClient, TestServer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import server  # noqa: E402
import skills_api  # noqa: E402


def fake_is_local(request) -> bool:
    return "X-Test-Remote" not in request.headers


skills_api.is_local = fake_is_local
server.is_local = fake_is_local
REMOTE = {"X-Test-Remote": "1"}
results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name + (f"  ({detail})" if detail and not cond else ""))


async def main():
    console = server.Console(record=False, fake=True, key="testkey")
    app = server.build_app(console)
    async with TestClient(TestServer(app)) as c:
        await asyncio.sleep(0.5)  # frame loop
        robot = console.robot
        n0 = len(robot.calls)

        r = await c.post("/api/skill/survey", json={})
        check("lease off -> motion skill 403", r.status == 403)
        check("lease off -> robot did nothing", len(robot.calls) == n0, robot.calls[n0:])

        r = await c.post("/api/skill/move_relative", json={"dx_mm": 50})
        check("non-whitelisted skill -> 403", r.status == 403)

        r = await c.post("/api/lease", json={"seconds": 120}, headers=REMOTE)
        check("remote cannot arm lease", r.status == 403)
        r = await c.get("/api/scene", headers=REMOTE)
        check("remote without key -> 401", r.status == 401)
        r = await c.get("/api/scene", headers={**REMOTE, "X-Cockpit-Key": "testkey"})
        check("remote with key -> scene 200", r.status == 200)
        for path in ("/api/go", "/api/gripper", "/api/enable", "/api/teach", "/api/ask"):
            r = await c.post(path, json={}, headers={**REMOTE, "X-Cockpit-Key": "testkey"})
            check(f"remote {path} -> 403 even with key", r.status == 403)
        r = await c.get("/", headers=REMOTE)
        check("remote operator page -> 403", r.status == 403)
        r = await c.post("/api/stop", json={}, headers=REMOTE)
        check("remote STOP without key works", r.status == 200)

        r = await c.post("/api/lease", json={"seconds": 9999})
        lease = (await r.json())["lease_s_left"]
        check("lease armed and capped at 600 s", r.status == 200 and 590 <= lease <= 600, lease)

        r = await c.post("/api/skill/survey", json={}, headers={**REMOTE, "X-Cockpit-Key": "testkey"})
        body = await r.json()
        scene = await (await c.get("/api/scene")).json()
        ids = [o["id"] for o in scene["objects"]]
        check("lease on -> survey runs and finds cups", r.status == 200 and len(ids) >= 4, body)
        check("survey_id advanced", scene["survey_id"] == 1)

        r = await c.get("/api/frame.jpg?overlay=labels&k=testkey", headers=REMOTE)
        img = cv2.imdecode(np.frombuffer(await r.read(), np.uint8), cv2.IMREAD_COLOR)
        check("labelled frame is live over survey (480x720)", img is not None and img.shape[:2] == (720, 480))

        target = next(i for i in ids if i.startswith("red"))
        r = await c.post("/api/skill/pick_cup", json={"cup_id": target, "speed": 3.0})
        body = await r.json()
        scene = await (await c.get("/api/scene")).json()
        check("pick_cup runs; extra args dropped", r.status in (200, 400) and "speed" not in str(body.get("result", {}).get("args", "")))
        check("holding tracked after pick", (not body["ok"]) or scene["holding"] == target, scene["holding"])

        await console.motion.acquire()
        console.busy = "test hold"
        r = await c.post("/api/skill/go_home", json={})
        check("busy -> 409", r.status == 409)
        console.motion.release()
        console.busy = None

        r = await c.post("/api/skill/throw", json={"preset": "rocket"})
        check("unknown throw preset -> 400", r.status == 400)

        console.api.lease_until = time.time() - 1
        n1 = len(robot.calls)
        r = await c.post("/api/skill/go_home", json={})
        check("expired lease -> 403", r.status == 403 and len(robot.calls) == n1)

        r = await c.post("/api/skill/look", json={})
        check("non-motion skill works without lease", r.status == 200)

        speeds = [x[2] for x in robot.calls if x[0] in ("move_to_pose", "move_to_xyz", "move_to_joints")]
        check("no motion faster than 0.5 rad/s", all(s <= 0.5 for s in speeds), speeds)
        audit = console.api.audit_path.read_text().splitlines()
        check("audit log written", len(audit) > 5)

    failed = [n for n, ok in results if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} passed")
    sys.exit(1 if failed else 0)


asyncio.run(main())
