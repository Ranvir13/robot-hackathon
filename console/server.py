"""Operator console: live wrist camera, arm state, safe controls, TTS, ask-GPT.

    uv run console/server.py            # then open http://127.0.0.1:8800
    uv run console/server.py --no-record --port 8800

Safety model:
- Opening the console connects a robot session but never moves anything.
- A pose move needs a preview first (server compile + per-joint travel shown),
  then "Go" with that preview's token within 60 s. The arm revision from the
  preview is passed to the server, which refuses the move if the arm changed.
- Speeds are clamped in robot_skills (SPEED_LIMIT). One motion at a time.
- Stop is always accepted, even while another motion runs.

Skydive / voice (docs/PLAN_skydive.md): `--lan` serves the cockpit to the venue
network with a random key; remote clients reach ONLY the cockpit, scene, frame,
skill and stop endpoints. Motion skills need a lease armed on this operator page.
`--fake` runs everything against a simulated table (no robot, no network).

    uv run console/server.py --lan            # prints the cockpit URL for Skydive
    uv run console/server.py --fake --lan     # rehearse without the arm
"""

import argparse
import asyncio
import base64
import collections
import math
import os
import secrets
import sys
import time
from pathlib import Path

from aiohttp import web

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import robot_skills  # noqa: E402
import say  # noqa: E402
import vision  # noqa: E402
from agent import register_tracks  # noqa: E402
from robot_skills import Robot, SkillError  # noqa: E402
from robot_tools import RobotInterface  # noqa: E402
from skills_api import SkillAPI, is_local  # noqa: E402

STATIC = Path(__file__).resolve().parent / "static"
SNAPSHOTS = ROOT / "snapshots"
FRAME_PERIOD_S = 0.25
PREVIEW_TTL_S = 60
VISION_MODEL = os.environ.get("OPENAI_VISION_MODEL", "gpt-6.1-terra")
REMOTE_OK = ("/cockpit", "/api/scene", "/api/frame.jpg", "/api/stop", "/api/skill/")

LOG: collections.deque = collections.deque(maxlen=300)
_seq = 0


def log(msg: str) -> None:
    global _seq
    _seq += 1
    LOG.append({"n": _seq, "t": time.strftime("%H:%M:%S"), "msg": msg})
    print(f"[console] {msg}", flush=True)


def make_fake_robot():
    """Simulated table with 5 cups (stacking test world). No network, no motion."""
    from stacking import calibrate, skills as st_skills
    from stacking.test_offline import WORLD, SimRobot, make_cal

    cal = make_cal()
    calibrate.load = lambda *a, **k: cal  # the sim camera's true homography
    return SimRobot(WORLD, st_skills.load_cfg(path=Path("/nonexistent")))


class Console:
    def __init__(self, record: bool, fake: bool = False, key: str | None = None) -> None:
        self.fake = fake
        self.robot = make_fake_robot() if fake else Robot(record=record)
        self.log_fn = log
        self.api = SkillAPI(self, key)
        self.iface = RobotInterface(self.robot, approve=self.api.approve)
        register_tracks(self.iface)
        self.voice = None
        if os.environ.get("OPENAI_API_KEY") and not fake and os.environ.get("NARRATE", "1") != "0":
            from demo import Voice
            self.voice = Voice(True)
            self.iface.narrate = self.voice.say
        self.cockpit_url = ""
        self.frame: bytes | None = None
        self.frame_time = 0.0
        self.frame_error: str | None = None
        self.motion = asyncio.Lock()
        self.previews: dict[str, dict] = {}
        self.busy: str | None = None

    async def start(self, app) -> None:
        self.connected = False
        app["connect"] = asyncio.create_task(self.connect_loop())
        app["frames"] = asyncio.create_task(self.frame_loop())

    async def connect_loop(self) -> None:
        """Keep trying until the robot host is online (it drops out often)."""
        delay = 2.0
        while not self.connected:
            try:
                await self.robot.__aenter__()
                if self.fake:
                    await self.robot.enable()
                self.connected = True
                log(f"connected: arm={self.robot.arm_name} cameras={self.robot.cameras}"
                    + (" [FAKE simulated table]" if self.fake else ""))
            except Exception as e:
                log(f"robot not reachable yet ({str(e)[:90]}); retrying in {delay:.0f}s")
                try:
                    await self.robot._close()
                except Exception:
                    pass
                await asyncio.sleep(delay)
                delay = min(delay * 1.5, 15.0)

    async def stop_app(self, app) -> None:
        app["frames"].cancel()
        app["connect"].cancel()
        if self.connected:
            await self.robot.__aexit__(None, None, None)

    async def frame_loop(self) -> None:
        from robot_tools import side_camera
        self.side_frame, n = None, 0
        while True:
            if not self.connected:
                await asyncio.sleep(1.0)
                continue
            try:
                self.frame = await self.robot.get_wrist_jpeg()
                self.frame_time = time.time()
                self.frame_error = None
                n += 1
                cam = side_camera(getattr(self.robot, "cameras", None))
                if n % 3 == 0 and cam:
                    try:
                        self.side_frame = await self.robot.get_jpeg(cam)
                    except Exception:
                        self.side_frame = None
            except Exception as e:  # keep the feed alive
                if str(e) != self.frame_error:
                    log(f"camera error: {e}")
                self.frame_error = str(e)
                await asyncio.sleep(1.0)
            await asyncio.sleep(FRAME_PERIOD_S)

    async def run_motion(self, label: str, coro_fn):
        if self.motion.locked():
            raise web.HTTPConflict(text=f"busy: {self.busy}")
        async with self.motion:
            self.busy = label
            log(f"START {label}")
            try:
                await coro_fn()
                log(f"DONE  {label}")
            except SkillError as e:
                log(f"FAIL  {label}: {e}")
                raise web.HTTPBadRequest(text=str(e))
            finally:
                self.busy = None


C: Console


def ok(**data):
    return web.json_response({"ok": True, **data})


async def body(request) -> dict:
    return await request.json() if request.can_read_body else {}


# ---- read-only -------------------------------------------------------------
async def index(_):
    return web.FileResponse(STATIC / "index.html")


async def frame(request):
    if request.query.get("cam") == "side" and getattr(C, "side_frame", None):
        return web.Response(body=C.side_frame, content_type="image/jpeg", headers={"Cache-Control": "no-store"})
    if request.query.get("overlay") == "labels" or not is_local(request):
        return await C.api.frame(request)
    if C.frame is None:
        raise web.HTTPServiceUnavailable(text=C.frame_error or "no frame yet")
    jpeg, _ = await asyncio.to_thread(vision.detect, C.frame, request.query.get("mode", "none"))
    return web.Response(body=jpeg, content_type="image/jpeg",
                        headers={"Cache-Control": "no-store"})


async def detections(request):
    if C.frame is None:
        return ok(detections=[])
    _, dets = await asyncio.to_thread(vision.detect, C.frame, request.query.get("mode", "colour"))
    return ok(detections=dets)


async def state(_):
    if not C.connected:
        return ok(arm="-", mode="offline", fault="robot host offline, retrying", revision=0,
                  joints_deg=[], joint_names=robot_skills.JOINT_NAMES, tool_mm=None, gripper=None,
                  busy=C.busy, poses=list(robot_skills.load_poses()), speed_limit=robot_skills.SPEED_LIMIT,
                  frame_age_s=None, token_min_left=0, lease_s_left=C.api.lease_left(),
                  cockpit_url=C.cockpit_url, fake=C.fake)
    st = await C.robot.state()
    return ok(
        arm=st.arm, mode=str(st.mode), fault=st.fault, revision=st.revision,
        joints_deg=[round(math.degrees(j), 1) for j in (st.measured_joints or [])],
        joint_names=robot_skills.JOINT_NAMES,
        tool_mm=[round(v * 1000) for v in st.tool.position] if st.tool else None,
        gripper=None if st.gripper_opening is None else round(st.gripper_opening, 3),
        busy=C.busy, poses=list(robot_skills.load_poses()),
        speed_limit=robot_skills.SPEED_LIMIT,
        frame_age_s=round(time.time() - C.frame_time, 1) if C.frame_time else None,
        token_min_left=round((getattr(C.robot, "_expires", time.time()) - time.time()) / 60, 1),
        lease_s_left=C.api.lease_left(), cockpit_url=C.cockpit_url, fake=C.fake,
    )


async def get_log(request):
    after = int(request.query.get("after", 0))
    return ok(lines=[x for x in LOG if x["n"] > after])


# ---- controls --------------------------------------------------------------
async def stop(_):
    try:
        await C.robot.stop()
    except Exception as e:  # e.g. expired token: reconnect once and retry
        log(f"stop failed ({e}); reconnecting and retrying")
        C.robot._expires = 0
        await C.robot.ensure_fresh()
        await C.robot.stop()
    log("STOP sent")
    return ok()


async def enable(_):
    await C.run_motion("enable (hold current pose)", C.robot.enable)
    return ok()


async def preview(request):
    b = await body(request)
    name, speed = b.get("pose"), float(b.get("speed", 0.3))
    try:
        p = await C.robot.preview_pose(name, speed)
    except SkillError as e:
        log(f"preview {name}: {e}")
        raise web.HTTPBadRequest(text=str(e))
    token = secrets.token_hex(8)
    C.previews = {token: {"pose": name, "at": time.time(), **p}}  # only the latest is valid
    log(f"preview {name} @ {p['speed']} rad/s: max Δ {p['max_delta_deg']}°")
    return ok(token=token, **p)


async def go(request):
    b = await body(request)
    p = C.previews.pop(b.get("token", ""), None)
    if p is None or time.time() - p["at"] > PREVIEW_TTL_S:
        raise web.HTTPBadRequest(text="Preview missing or expired. Preview again.")
    await C.run_motion(
        f"move to {p['pose']} @ {p['speed']} rad/s",
        lambda: C.robot.move_to_pose(p["pose"], p["speed"], expected_revision=p["revision"]),
    )
    return ok()


async def gripper(request):
    b = await body(request)
    opening = float(b["opening"])
    await C.run_motion(f"gripper → {opening:.2f}", lambda: C.robot.gripper(opening))
    return ok()


async def teach(request):
    name = (await body(request)).get("name", "").strip()
    if not name or not name.replace("_", "").replace("-", "").isalnum():
        raise web.HTTPBadRequest(text="Pose name: letters, digits, - or _")
    st = await C.robot.state()
    if not st.measured_joints:
        raise web.HTTPBadRequest(text=f"No joint feedback (mode {st.mode})")
    robot_skills.save_pose(name, st)
    log(f"taught pose '{name}' (mode {st.mode})")
    return ok(poses=list(robot_skills.load_poses()))


async def delete_pose(request):
    name = (await body(request)).get("name", "")
    poses = robot_skills.load_poses()
    if poses.pop(name, None) is not None:
        robot_skills.POSES_FILE.write_text(__import__("json").dumps(poses, indent=2))
        log(f"deleted pose '{name}'")
    return ok(poses=list(poses))


async def snapshot(request):
    if C.frame is None:
        raise web.HTTPServiceUnavailable(text="no frame")
    SNAPSHOTS.mkdir(exist_ok=True)
    path = SNAPSHOTS / f"wrist_{time.strftime('%H%M%S')}.jpg"
    path.write_bytes(C.frame)
    log(f"saved {path.relative_to(ROOT)}")
    return ok(path=str(path.relative_to(ROOT)))


async def speak(request):
    b = await body(request)
    text = b.get("text", "").strip()
    if not text:
        raise web.HTTPBadRequest(text="empty text")

    async def run():
        t0 = time.time()
        try:
            await say.speak_async(text, b.get("voice") or "ash", b.get("style") or None)
            log(f"said ({time.time() - t0:.1f}s): {text[:60]}")
        except Exception as e:
            log(f"TTS error: {e}")

    asyncio.create_task(run())
    return ok()


async def ask(request):
    b = await body(request)
    question = b.get("question", "").strip() or "Describe what you see."
    if C.frame is None:
        raise web.HTTPServiceUnavailable(text="no frame")
    from openai import AsyncOpenAI

    image = "data:image/jpeg;base64," + base64.b64encode(C.frame).decode()
    t0 = time.time()
    try:
        async with AsyncOpenAI() as client:
            r = await client.responses.create(
                model=b.get("model") or VISION_MODEL,
                instructions=("You are the eye of a robot arm. The image is from a wrist camera "
                              "mounted above the gripper, looking toward the fingers. Be brief."),
                input=[{"role": "user", "content": [
                    {"type": "input_text", "text": question},
                    {"type": "input_image", "image_url": image},
                ]}],
            )
    except Exception as e:
        log(f"ask error: {e}")
        raise web.HTTPBadGateway(text=str(e))
    dt = time.time() - t0
    log(f"ask ({r.model}, {dt:.1f}s): {question[:50]}")
    return ok(answer=r.output_text, model=r.model, seconds=round(dt, 1))


@web.middleware
async def local_only(request, handler):
    """Remote (LAN) clients may only use the cockpit endpoints."""
    if not is_local(request) and not request.path.startswith(REMOTE_OK):
        raise web.HTTPForbidden(text="operator-only (localhost)")
    return await handler(request)


async def audit_tail(_):
    path = C.api.audit_path
    lines = path.read_text().splitlines()[-20:] if path.exists() else []
    return ok(lines=[__import__("json").loads(x) for x in lines])


@web.middleware
async def errors(request, handler):
    try:
        return await handler(request)
    except web.HTTPException:
        raise
    except Exception as e:
        log(f"error {request.path}: {e}")
        return web.json_response({"ok": False, "error": str(e)}, status=500)


def build_app(console: "Console") -> web.Application:
    global C
    C = console
    app = web.Application(middlewares=[local_only, errors])
    app.on_startup.append(C.start)
    app.on_cleanup.append(C.stop_app)
    app.add_routes([
        web.get("/", index), web.get("/api/frame.jpg", frame), web.get("/api/state", state),
        web.get("/api/detections", detections), web.get("/api/log", get_log),
        web.post("/api/stop", stop), web.post("/api/enable", enable),
        web.post("/api/preview", preview), web.post("/api/go", go),
        web.post("/api/gripper", gripper), web.post("/api/teach", teach),
        web.post("/api/delete_pose", delete_pose), web.post("/api/snapshot", snapshot),
        web.post("/api/say", speak), web.post("/api/ask", ask),
        web.get("/operator", index), web.get("/api/audit", audit_tail),
        *C.api.routes(),
    ])
    return app


def main() -> None:
    global C
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8800)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--lan", action="store_true", help="serve the cockpit on 0.0.0.0 for Skydive")
    ap.add_argument("--fake", action="store_true", help="simulated table, no robot")
    ap.add_argument("--key", default=os.environ.get("RUA_COCKPIT_KEY"), help="cockpit key")
    args = ap.parse_args()
    C = Console(record=not args.no_record, fake=args.fake, key=args.key)
    host = "0.0.0.0" if args.lan else args.host
    if args.lan:
        import socket
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
        except OSError:
            ip = "<this-laptop-ip>"
        finally:
            s.close()
        C.cockpit_url = f"http://{ip}:{args.port}/cockpit?k={C.api.key}"
    else:
        C.cockpit_url = f"http://127.0.0.1:{args.port}/cockpit"
    app = build_app(C)
    web.run_app(app, host=host, port=args.port, print=lambda *_: log(
        f"operator console on http://127.0.0.1:{args.port}  |  cockpit: {C.cockpit_url}"))


if __name__ == "__main__":
    main()
