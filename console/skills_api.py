"""Skill API for remote front ends: Skydive (cockpit page) and the Realtime voice agent.

Plan: docs/PLAN_skydive.md §3.1 and §4. Contract used by console/static/cockpit.html
and realtime_agent.py:

  GET  /cockpit?k=KEY            cockpit page (KEY required off-localhost)
  GET  /api/scene                state, lease, objects, skills, last result
  GET  /api/frame.jpg?overlay=labels   live frame | last survey with big labels
  POST /api/skill/<name>         run one whitelisted skill (JSON args)
  POST /api/stop                 always allowed, no key
  POST /api/lease {seconds}      localhost only: arm (60..600) or revoke (0)

Safety: motion skills only run while a human-armed lease is active (checked
before the skill and again by the approve callback at every motion inside it,
so a lease that expires mid-plan stops the plan). Only whitelisted skills are
reachable. Every call is appended to logs/skills.jsonl.
"""

import asyncio
import contextvars
import json
import secrets
import time
from pathlib import Path

import cv2
import numpy as np
from aiohttp import web

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "logs"
MAX_LEASE_S = 600

THROW_PRESETS = {  # fixed presets only; "medium" needs allow_fast in throwing config
    "soft": {"swing_speed": 0.5, "release_lead": 0.0, "pan_offset": 0.0},
    "medium": {"swing_speed": 0.9, "release_lead": 0.0, "pan_offset": 0.0},
}

# name: (label, needs, group, motion, tool, fixed_args)
WHITELIST: dict[str, tuple] = {
    "survey": ("SURVEY TABLE", None, "stacking", True, "detect_cups", {"go_to_survey": True}),
    "pick_cup": ("PICK", "cup", "stacking", True, "pick_cup", {}),
    "place_into": ("NEST INTO", "target", "stacking", True, "place_into", {}),
    "run_stack_plan": ("STACK EVERYTHING BY COLOUR", None, "stacking", True, "run_stack_plan",
                       {"goal": "nest each colour into one stack", "use_llm": False}),
    "pick_spot": ("PICK FROM", "spot", "stacking", True, "pick_spot", {}),
    "drop_on": ("DROP ONTO", "spot", "stacking", True, "drop_on", {}),
    "stack_spots": ("STACK ALL ONTO M", None, "stacking", True, "stack_spots", {"target": "M"}),
    "pick_cube": ("PICK CUBE", None, "throwing", True, "pick_cube", {}),
    "drop_shot": ("DROP SHOT", None, "throwing", True, "drop_shot", {}),
    "throw": ("THROW", None, "throwing", True, "throw", {"preset": "soft"}),
    "score_shot": ("SCORE SHOT", None, "throwing", True, "score_shot", {"use_llm": False}),
    "go_home": ("GO HOME", None, "core", True, "move_to_pose", {"name": "home", "speed": 0.3}),
    "look": ("LOOK", None, "core", False, "look", {"detector": "colour"}),
    "check_grasp": ("CHECK GRASP", None, "core", False, "check_grasp", {}),
    "say": ("SAY", None, "core", False, "say", {}),
}
ALLOWED_ARGS = {"pick_spot": {"spot"}, "drop_on": {"spot"}, "stack_spots": {"target"}, "pick_cup": {"cup_id"}, "place_into": {"target_id"}, "say": {"text"},
                "run_stack_plan": {"goal", "use_llm"}, "throw": {"preset"}, "score_shot": {"use_llm"}}

source_var: contextvars.ContextVar[str] = contextvars.ContextVar("source", default="cli")


def is_local(request) -> bool:
    return request.remote in ("127.0.0.1", "::1", None)


class SkillAPI:
    def __init__(self, console, key: str | None = None) -> None:
        self.c = console
        self.key = key or secrets.token_urlsafe(8)
        self.lease_until = 0.0
        self.objects: list[dict] = []
        self.survey_id = 0
        self.survey_jpeg: bytes | None = None
        self.holding: str | None = None
        self.last_result: dict | None = None
        self.result_n = 0
        LOGS.mkdir(exist_ok=True)
        self.audit_path = LOGS / "skills.jsonl"

    # ---- lease / approval ---------------------------------------------------
    def lease_left(self) -> int:
        return max(0, int(self.lease_until - time.time()))

    async def approve(self, name: str, args: dict, preview: dict | None) -> bool:
        """approve callback for RobotInterface: every motion inside every skill."""
        src = source_var.get()
        ok = src == "operator" or self.lease_left() > 0
        self.audit({"event": "approve", "source": src, "motion": name, "args": args,
                    "ok": ok, "max_delta_deg": (preview or {}).get("max_delta_deg")})
        if ok and hasattr(self.c.robot, "tokens"):  # --fake SimRobot counts approvals
            self.c.robot.tokens += 1
        return ok

    def audit(self, row: dict) -> None:
        row = {"t": time.strftime("%H:%M:%S"), "lease_s_left": self.lease_left(), **row}
        with self.audit_path.open("a") as f:
            f.write(json.dumps(row, default=str) + "\n")

    # ---- auth ---------------------------------------------------------------
    def check_key(self, request) -> None:
        if is_local(request):
            return
        k = request.headers.get("X-Cockpit-Key") or request.query.get("k")
        if not k or not secrets.compare_digest(k, self.key):
            raise web.HTTPUnauthorized(text=json.dumps({"ok": False, "error": "bad cockpit key"}),
                                       content_type="application/json")

    # ---- handlers -------------------------------------------------------------
    async def cockpit(self, request):
        self.check_key(request)
        return web.FileResponse(ROOT / "console" / "static" / "cockpit.html")

    def skills_list(self) -> list[dict]:
        return [{"name": n, "label": lab, "needs": needs, "group": grp, "motion": mo}
                for n, (lab, needs, grp, mo, _t, _a) in WHITELIST.items()]

    async def scene(self, request):
        self.check_key(request)
        mode, online = "offline", False
        try:
            if not getattr(self.c, "connected", True):
                raise ConnectionError("offline")
            st = await self.c.robot.state()
            mode = str(st.mode)
            online = mode not in ("faulted", "disconnected") and not st.fault
        except Exception:
            pass
        return web.json_response({
            "ok": True, "mode": mode, "robot_online": online, "lease_s_left": self.lease_left(),
            "busy": self.c.busy, "holding": self.holding, "objects": self.objects + self.spot_objects(),
            "skills": self.skills_list(), "last_result": self.last_result,
            "survey_id": self.survey_id,
        })

    def spot_objects(self) -> list[dict]:
        try:
            from stacking.spots import taught_spots
            st = getattr(self.c.iface, "spot_state", {"count": {}})
            return [{"id": s, "kind": "spot", "colour": None, "px": 0, "py": 0,
                     "cups": st["count"].get(s, 0)} for s in taught_spots()]
        except Exception:
            return []

    async def frame(self, request):
        """Live frame; with overlay=labels and a survey: live on top, last survey (labelled) below."""
        self.check_key(request)
        live = self.c.frame
        if live is None:
            raise web.HTTPServiceUnavailable(text="no frame yet")
        side = getattr(self.c, "side_frame", None)
        if request.query.get("overlay") != "labels" or (self.survey_jpeg is None and side is None):
            return web.Response(body=live, content_type="image/jpeg",
                                headers={"Cache-Control": "no-store"})
        jpeg = await asyncio.to_thread(self._compose, live, side if self.survey_jpeg is None else None)
        return web.Response(body=jpeg, content_type="image/jpeg", headers={"Cache-Control": "no-store"})

    def _compose(self, live: bytes, side: bytes | None = None) -> bytes:
        def dec(b):
            return cv2.resize(cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR), (480, 360))
        a, b = dec(live), dec(side or self.survey_jpeg)
        if side is not None:
            for img, title in ((a, "WRIST CAMERA"), (b, "SIDE VIEW")):
                cv2.rectangle(img, (0, 0), (480, 30), (0, 0, 0), -1)
                cv2.putText(img, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            return cv2.imencode(".jpg", np.vstack([b, a]), [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        for o in self.objects:
            p = (int(o["px"] * 1.5), int(o["py"] * 1.5))
            cv2.circle(b, p, 6, (255, 255, 255), -1)
            for col, th in (((0, 0, 0), 6), ((255, 255, 255), 2)):
                cv2.putText(b, o["id"], (p[0] - 22, p[1] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, th)
        for img, title in ((a, "LIVE"), (b, f"LAST SURVEY #{self.survey_id}")):
            cv2.rectangle(img, (0, 0), (480, 30), (0, 0, 0), -1)
            cv2.putText(img, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        return cv2.imencode(".jpg", np.vstack([a, b]), [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()

    async def lease(self, request):
        if not is_local(request):
            raise web.HTTPForbidden(text="lease is operator-only (localhost)")
        secs = int((await request.json()).get("seconds", 0))
        self.lease_until = time.time() + min(max(secs, 0), MAX_LEASE_S) if secs > 0 else 0.0
        self.audit({"event": "lease", "seconds": secs})
        self.c.log_fn(f"LEASE {'armed ' + str(self.lease_left()) + ' s' if secs else 'revoked'}")
        return web.json_response({"ok": True, "lease_s_left": self.lease_left()})

    async def skill(self, request):
        self.check_key(request)
        name = request.match_info["name"]
        source = request.headers.get("X-Source") or ("cockpit" if not is_local(request) else "local")
        if name not in WHITELIST:
            raise web.HTTPForbidden(text=json.dumps({"ok": False, "error": f"skill {name!r} not allowed"}),
                                    content_type="application/json")
        label, needs, _grp, motion, tool, fixed = WHITELIST[name]
        body = await request.json() if request.can_read_body else {}
        args = {k: v for k, v in (body or {}).items() if k in ALLOWED_ARGS.get(name, set())}
        if motion and not getattr(self.c, "connected", True):
            return self._fail(name, args, source, 503, "Robot OFFLINE: wait for it to reconnect")
        if motion and self.lease_left() <= 0:
            return self._fail(name, args, source, 403, "Motion LOCKED: ask the operator")
        if name == "throw":
            preset = args.pop("preset", fixed["preset"])
            if preset not in THROW_PRESETS:
                return self._fail(name, args, source, 400, f"unknown preset {preset!r}")
            args, fixed = dict(THROW_PRESETS[preset]), {}
        if name == "say" and len(str(args.get("text", ""))) > 200:
            return self._fail(name, args, source, 400, "say text over 200 characters")
        call_args = {**fixed, **args}
        what = f"{name} {' '.join(str(v) for v in args.values())}".strip()
        t0 = time.time()

        async def run():
            token = source_var.set(source)
            try:
                return await self.c.iface.execute(tool, call_args)
            finally:
                source_var.reset(token)

        if motion:
            if self.c.motion.locked():
                return self._fail(name, args, source, 409, f"busy: {self.c.busy}")
            async with self.c.motion:
                self.c.busy = what
                self.c.log_fn(f"SKILL {what} (from {source})")
                try:
                    result = await run()
                finally:
                    self.c.busy = None
        else:
            result = await run()
        took = round(time.time() - t0, 1)
        self._after(name, call_args, result)
        text = self._sentence(what, result)
        self.result_n += 1
        self.last_result = {"n": self.result_n, "skill": name, "args": args, "ok": bool(result.get("ok")),
                            "text": text, "took_s": took}
        self.audit({"event": "skill", "source": source, "skill": name, "args": call_args,
                    "ok": result.get("ok"), "error": result.get("error"), "took_s": took})
        self.c.log_fn(f"{'DONE ' if result.get('ok') else 'FAIL '} {what}: {text}")
        status = 200 if result.get("ok") else 400
        return web.json_response({"ok": bool(result.get("ok")), "result": result, "text": text,
                                  "took_s": took, "error": result.get("error")}, status=status,
                                 dumps=lambda o: json.dumps(o, default=str))

    def _fail(self, name, args, source, status, error):
        self.audit({"event": "skill", "source": source, "skill": name, "args": args, "ok": False,
                    "error": error})
        self.result_n += 1
        self.last_result = {"n": self.result_n, "skill": name, "args": args, "ok": False, "text": error,
                            "took_s": 0}
        return web.json_response({"ok": False, "error": error}, status=status)

    def _after(self, name: str, args: dict, result: dict) -> None:
        if not result.get("ok"):
            return
        if name == "survey":
            self.objects = [{"id": c["id"], "kind": "cup", "colour": c.get("colour"),
                             "px": round(float(c["px"]), 1), "py": round(float(c["py"]), 1)}
                            for c in result.get("cups", [])]
            self.survey_jpeg = self.c.iface.last_jpeg
            self.survey_id += 1
        elif name == "pick_cup":
            self.holding = args.get("cup_id")
        elif name == "pick_spot":
            self.holding = f"cup from {args.get('spot')}"
        elif name in ("drop_on", "stack_spots"):
            self.holding = None
        elif name == "pick_cube":
            self.holding = "cube"
        elif name in ("place_into", "drop_shot", "throw", "run_stack_plan"):
            self.holding = None

    @staticmethod
    def _sentence(what: str, result: dict) -> str:
        if not result.get("ok"):
            return f"{what} failed: {result.get('error') or result.get('reason') or 'unknown error'}"
        extra = result.get("reason") or result.get("result") or result.get("detail") or ""
        if "cups" in result:
            extra = f"found {len(result['cups'])} cups: " + ", ".join(c["id"] for c in result["cups"])
        return f"{what} OK" + (f", {extra}" if extra else "")

    def routes(self) -> list:
        return [web.get("/cockpit", self.cockpit), web.get("/api/scene", self.scene),
                web.post("/api/skill/{name}", self.skill), web.post("/api/lease", self.lease)]
