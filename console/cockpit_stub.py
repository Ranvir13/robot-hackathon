"""Offline stub of the cockpit API (plan §3.1 contract), for building and
rehearsing console/static/cockpit.html without a robot or console/server.py.

    .venv/bin/python console/cockpit_stub.py [--port 8899] [--key test]
    open http://127.0.0.1:8899/cockpit?k=test
    curl -X POST localhost:8899/stub/lease -d '{"seconds":300}'   # arm lease
    curl -X POST localhost:8899/stub/online -d '{"online":false}' # simulate dropout

Fake state only. Never talks to hardware.
"""
from __future__ import annotations

import argparse
import asyncio
import time
from pathlib import Path

import cv2
import numpy as np
from aiohttp import web

STATIC = Path(__file__).parent / "static"

SKILLS = [
    {"name": "survey", "label": "SURVEY TABLE", "needs": None, "group": "stacking"},
    {"name": "pick_cup", "label": "PICK", "needs": "cup", "group": "stacking"},
    {"name": "place_into", "label": "NEST INTO", "needs": "target", "group": "stacking"},
    {"name": "run_stack_plan", "label": "STACK EVERYTHING BY COLOUR", "needs": None, "group": "stacking"},
    {"name": "pick_cube", "label": "PICK CUBE", "needs": None, "group": "throwing"},
    {"name": "drop_shot", "label": "DROP SHOT", "needs": None, "group": "throwing"},
    {"name": "throw", "label": "THROW", "needs": None, "group": "throwing"},
    {"name": "score_shot", "label": "SCORE SHOT", "needs": None, "group": "throwing"},
    {"name": "go_home", "label": "GO HOME", "needs": None, "group": "core"},
    {"name": "look", "label": "LOOK", "needs": None, "group": "core"},
    {"name": "check_grasp", "label": "CHECK GRASP", "needs": None, "group": "core"},
]
NO_MOTION = {"look", "get_state", "check_grasp", "say"}
OBJECTS = [
    {"id": "red1", "kind": "cup", "colour": "red", "px": 70, "py": 150},
    {"id": "red2", "kind": "cup", "colour": "red", "px": 160, "py": 170},
    {"id": "blue1", "kind": "cup", "colour": "blue", "px": 250, "py": 140},
    {"id": "cube", "kind": "cube", "colour": "green", "px": 160, "py": 70},
]
BGR = {"red": (40, 40, 220), "blue": (220, 120, 40), "green": (60, 180, 60)}


class Stub:
    def __init__(self, key: str) -> None:
        self.key = key
        self.lease_until = 0.0
        self.online = True
        self.busy: str | None = None
        self.holding: str | None = None
        self.objects: list[dict] = []
        self.survey_id = 0
        self.last_result: dict | None = None

    def lease_left(self) -> int:
        return max(0, int(round(self.lease_until - time.time())))


def check_key(request) -> None:
    st: Stub = request.app["st"]
    k = request.headers.get("X-Cockpit-Key") or request.query.get("k", "")
    if k != st.key:
        raise web.HTTPUnauthorized(text='{"ok":false,"error":"bad cockpit key"}', content_type="application/json")


async def cockpit(request):
    check_key(request)
    return web.FileResponse(STATIC / "cockpit.html", headers={"Cache-Control": "no-store"})


async def scene(request):
    check_key(request)
    st: Stub = request.app["st"]
    mode = "offline" if not st.online else ("holding" if st.lease_left() else "disabled")
    return web.json_response({
        "ok": True, "mode": mode, "robot_online": st.online, "lease_s_left": st.lease_left(),
        "busy": st.busy, "holding": st.holding, "objects": st.objects, "skills": SKILLS,
        "last_result": st.last_result, "survey_id": st.survey_id,
    })


async def frame(request):
    check_key(request)
    st: Stub = request.app["st"]
    img = np.full((240, 320, 3), (70, 90, 105), np.uint8)
    cv2.rectangle(img, (0, 200), (320, 240), (50, 60, 70), -1)
    for o in st.objects:
        x, y = o["px"], o["py"]
        if o["kind"] == "cube":
            cv2.rectangle(img, (x - 14, y - 14), (x + 14, y + 14), BGR[o["colour"]], -1)
        else:
            cv2.ellipse(img, (x, y), (26, 18), 0, 0, 360, BGR[o["colour"]], -1)
        for col, th in (((0, 0, 0), 4), ((255, 255, 255), 1)):
            cv2.putText(img, o["id"], (x - 28, y - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, th + 1, cv2.LINE_AA)
    cv2.putText(img, time.strftime("%H:%M:%S") + " STUB", (6, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (230, 230, 230), 1, cv2.LINE_AA)
    _, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return web.Response(body=jpg.tobytes(), content_type="image/jpeg", headers={"Cache-Control": "no-store"})


async def skill(request):
    check_key(request)
    st: Stub = request.app["st"]
    name = request.match_info["name"]
    try:
        args = await request.json() if request.can_read_body else {}
    except Exception:
        args = {}
    if name not in {s["name"] for s in SKILLS}:
        return web.json_response({"ok": False, "error": f"skill {name} not allowed"}, status=403)
    if not st.online:
        return web.json_response({"ok": False, "error": "robot offline"}, status=400)
    if name not in NO_MOTION and st.lease_left() <= 0:
        return web.json_response({"ok": False, "error": "Motion LOCKED: ask the operator"}, status=403)
    if st.busy:
        return web.json_response({"ok": False, "error": f"busy: {st.busy}"}, status=409)
    ids = {o["id"] for o in st.objects if o["kind"] in ("cup", "cup_target")}
    for k in ("cup_id", "target_id"):
        if k in args and args[k] not in ids:
            return web.json_response(
                {"ok": False, "error": f"unknown cup {args[k]}, known: {', '.join(sorted(ids)) or 'none'}"}, status=400)
    st.busy = (name + " " + " ".join(str(v) for v in args.values() if isinstance(v, str))).strip()
    t0 = time.time()
    try:
        await asyncio.sleep(2.0)
        text = f"{name} OK"
        if name == "survey":
            st.objects = [dict(o) for o in OBJECTS]
            st.survey_id += 1
            text = "survey OK, saw " + ", ".join(o["id"] for o in st.objects)
        elif name == "pick_cup":
            st.holding = args["cup_id"]
            text = f"pick {args['cup_id']} OK, grasp confirmed by camera"
        elif name == "place_into":
            text = f"placed {st.holding or 'nothing'} into {args['target_id']} OK"
            st.holding = None
        elif name == "pick_cube":
            st.holding = "cube"
        elif name in ("drop_shot", "throw"):
            st.holding = None
            text = f"{name} {args.get('preset', '')} done".replace("  ", " ")
        took = round(time.time() - t0, 1)
        st.last_result = {"skill": name, "args": args, "ok": True, "text": text, "took_s": took}
        return web.json_response({"ok": True, "result": {"skill": name}, "text": text, "took_s": took})
    finally:
        st.busy = None


async def stop(request):
    st: Stub = request.app["st"]
    st.last_result = {"skill": "stop", "args": {}, "ok": True, "text": "STOP: robot stopped", "took_s": 0.0}
    return web.json_response({"ok": True})


async def stub_lease(request):
    st: Stub = request.app["st"]
    s = int((await request.json()).get("seconds", 0))
    st.lease_until = time.time() + s if s > 0 else 0
    return web.json_response({"ok": True, "lease_s_left": st.lease_left()})


async def stub_online(request):
    request.app["st"].online = bool((await request.json()).get("online", True))
    return web.json_response({"ok": True})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8899)
    ap.add_argument("--key", default="test")
    a = ap.parse_args()
    app = web.Application()
    app["st"] = Stub(a.key)
    app.add_routes([
        web.get("/cockpit", cockpit), web.get("/api/scene", scene), web.get("/api/frame.jpg", frame),
        web.post("/api/skill/{name}", skill), web.post("/api/stop", stop),
        web.post("/stub/lease", stub_lease), web.post("/stub/online", stub_online),
    ])
    print(f"Cockpit stub: http://127.0.0.1:{a.port}/cockpit?k={a.key}", flush=True)
    web.run_app(app, host="127.0.0.1", port=a.port, print=None)


if __name__ == "__main__":
    main()
