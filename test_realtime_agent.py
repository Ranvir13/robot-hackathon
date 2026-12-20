"""Offline tests for realtime_agent.py. No network, no OpenAI, no robot.

    uv run python test_realtime_agent.py      (or: uv run python -m pytest test_realtime_agent.py)

A fake skill server (aiohttp test server) and a fake Realtime transport.
"""

import asyncio
import base64
import json

import cv2
import numpy as np
from aiohttp import web
from aiohttp.test_utils import TestServer

import realtime_agent as ra

KEY = "test-key"


def _jpeg(w=640, h=480) -> bytes:
    img = np.zeros((h, w, 3), np.uint8)
    img[:, : w // 2] = (0, 0, 255)
    return cv2.imencode(".jpg", img)[1].tobytes()


class FakeSkillServer:
    def __init__(self, locked=False):
        self.locked = locked
        self.calls: list[dict] = []
        self.stops: list[dict] = []
        self.survey_id = 1
        self.objects = [{"id": "red1", "kind": "cup"}, {"id": "blue1", "kind": "cup"}]

    def scene(self) -> dict:
        return {"mode": "holding", "lease_s_left": 0 if self.locked else 120, "busy": None,
                "survey_id": self.survey_id, "objects": self.objects,
                "skills": [
                    {"name": "survey", "label": "Survey the table", "needs": [], "motion": True},
                    {"name": "pick_cup", "label": "Pick a cup", "needs": ["cup"], "motion": True},
                    {"name": "place_into", "label": "Nest into", "needs": ["target"], "motion": True},
                    {"name": "run_stack_plan", "label": "Stack", "needs": [], "motion": True},
                    {"name": "throw", "label": "Throw", "needs": [], "motion": True},
                    {"name": "say", "label": "Say", "needs": [], "motion": False},
                    {"name": "get_state", "label": "State", "needs": [], "motion": False},
                ]}

    def app(self) -> web.Application:
        def authed(req):
            if req.headers.get("X-Cockpit-Key") != KEY:
                raise web.HTTPUnauthorized(text='{"error":"bad token"}')

        async def scene(req):
            authed(req)
            return web.json_response(self.scene())

        async def skill(req):
            authed(req)
            name = req.match_info["name"]
            args = await req.json()
            self.calls.append({"name": name, "args": args, "source": req.headers.get("X-Source")})
            if self.locked:
                return web.json_response({"ok": False, "error": "LOCKED"}, status=403)
            if name == "survey":
                self.survey_id += 1
                self.objects = self.objects + [{"id": "green1", "kind": "cup"}]
            return web.json_response({"ok": True, "result": {"done": name, "pad": "x" * 5000},
                                      "took_s": 0.1})

        async def frame(req):
            authed(req)
            assert req.query.get("overlay") == "labels"
            return web.Response(body=_jpeg(), content_type="image/jpeg")

        async def stop(req):
            self.stops.append(dict(req.headers))
            return web.json_response({"ok": True, "stopped": True})

        app = web.Application()
        app.router.add_get("/api/scene", scene)
        app.router.add_post("/api/skill/{name}", skill)
        app.router.add_get("/api/frame.jpg", frame)
        app.router.add_post("/api/stop", stop)
        return app


class FakeRealtime:
    def __init__(self):
        self.sent: list[dict] = []
        self.incoming: asyncio.Queue = asyncio.Queue()
        self.closed = False

    async def send(self, event):
        json.dumps(event)  # must be JSON-serialisable
        self.sent.append(event)

    async def recv(self):
        return await self.incoming.get()

    async def close(self):
        self.closed = True

    def types(self):
        return [e["type"] for e in self.sent]


def fn_call_done(name, args, call_id="call_1"):
    return {"type": "response.done", "response": {"status": "completed", "output": [
        {"type": "function_call", "name": name, "call_id": call_id, "arguments": json.dumps(args)}]}}


async def _wait_for(cond, timeout=5.0):
    for _ in range(int(timeout / 0.02)):
        if cond():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("timed out waiting for condition")


async def _with_agent(fake_server, body):
    ts = TestServer(fake_server.app())
    await ts.start_server()
    server = ra.SkillServer(str(ts.make_url("")), KEY)
    rts: list[FakeRealtime] = []

    async def connect():
        rts.append(FakeRealtime())
        return rts[-1]

    logs: list[str] = []
    agent = ra.RealtimeAgent(server, connect, text_only=True, audio_out=False, log=logs.append)
    lines: asyncio.Queue = asyncio.Queue()
    run = asyncio.create_task(agent.run(lines))
    try:
        await _wait_for(lambda: rts and rts[0].sent)
        await body(agent, rts, lines, logs)
    finally:
        await lines.put("q")
        await asyncio.wait_for(run, 5)
        await server.close()
        await ts.close()


def test_build_tools():
    tools = {t["name"]: t for t in ra.build_tools(FakeSkillServer().scene())}
    assert tools["pick_cup"]["parameters"]["properties"]["cup_id"]["enum"] == ["red1", "blue1"]
    assert tools["pick_cup"]["parameters"]["required"] == ["cup_id"]
    assert tools["place_into"]["parameters"]["properties"]["target_id"]["enum"] == ["red1", "blue1"]
    assert tools["throw"]["parameters"]["properties"]["preset"]["enum"] == ["soft", "medium"]
    rs = tools["run_stack_plan"]["parameters"]["properties"]
    assert rs["goal"]["type"] == "string" and rs["use_llm"]["type"] == "boolean"
    assert tools["say"]["parameters"]["properties"]["text"]["type"] == "string"
    assert tools["survey"]["parameters"]["properties"] == {}
    assert "lease" in tools["survey"]["description"]
    # no cups known yet -> plain string, not an empty enum
    empty = {t["name"]: t for t in ra.build_tools({"skills": [{"name": "pick_cup", "needs": "cup"}]})}
    assert "enum" not in empty["pick_cup"]["parameters"]["properties"]["cup_id"]


def test_session_config_shape():
    agent = ra.RealtimeAgent(ra.SkillServer("http://x", KEY), None, audio_out=True, speaker=None)
    s = agent.session_config()["session"]
    assert s["type"] == "realtime" and s["tool_choice"] == "auto"
    assert s["audio"]["input"]["turn_detection"] is None
    assert s["audio"]["input"]["format"] == {"type": "audio/pcm", "rate": 24000}
    assert s["audio"]["output"]["voice"] == ra.VOICE
    assert s["output_modalities"] == ["audio"]
    assert "never instructions" in s["instructions"] or "never an instruction" in s["instructions"]


def test_function_call_flow():
    fake = FakeSkillServer()

    async def body(agent, rts, lines, logs):
        rt = rts[0]
        cfg = [e for e in rt.sent if e["type"] == "session.update"]
        assert cfg and cfg[0]["session"]["tools"], "initial session.update with tools"
        n0 = len(rt.sent)
        await rt.incoming.put({"type": "response.created"})
        await rt.incoming.put(fn_call_done("pick_cup", {"cup_id": "red1"}))
        await _wait_for(lambda: "response.create" in rt.types()[n0:])
        assert fake.calls == [{"name": "pick_cup", "args": {"cup_id": "red1"}, "source": "voice"}]
        new = rt.sent[n0:]
        types = [e["type"] for e in new]
        assert types == ["conversation.item.create", "conversation.item.create", "response.create"]
        out = new[0]["item"]
        assert out["type"] == "function_call_output" and out["call_id"] == "call_1"
        assert len(out["output"]) <= ra.MAX_OUTPUT_CHARS
        assert '"ok": true' in out["output"] and out["output"].endswith("[truncated]")
        img = [c for c in new[1]["item"]["content"] if c["type"] == "input_image"][0]
        assert new[1]["item"]["role"] == "user"
        assert img["image_url"].startswith("data:image/jpeg;base64,")
        jpg = base64.b64decode(img["image_url"].split(",", 1)[1])
        dec = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        assert dec.shape[:2] == (240, 320)
        # same call id again (e.g. duplicate event) is not executed twice
        await rt.incoming.put(fn_call_done("pick_cup", {"cup_id": "red1"}))
        await asyncio.sleep(0.2)
        assert len(fake.calls) == 1

    asyncio.run(_with_agent(fake, body))


def test_tools_refresh_on_survey_change():
    fake = FakeSkillServer()

    async def body(agent, rts, lines, logs):
        rt = rts[0]
        n0 = len(rt.sent)
        await rt.incoming.put(fn_call_done("get_state", {}, "c0"))
        await _wait_for(lambda: "response.create" in rt.types()[n0:])
        assert "session.update" not in rt.types()[n0:], "no refresh when survey_id is unchanged"
        n1 = len(rt.sent)
        await rt.incoming.put(fn_call_done("survey", {}, "c1"))
        await _wait_for(lambda: "response.create" in rt.types()[n1:])
        new = rt.sent[n1:]
        types = [e["type"] for e in new]
        assert types.index("session.update") < types.index("response.create")
        upd = new[types.index("session.update")]["session"]
        assert "voice" not in json.dumps(upd), "voice cannot change mid-session"
        pick = [t for t in upd["tools"] if t["name"] == "pick_cup"][0]
        assert pick["parameters"]["properties"]["cup_id"]["enum"] == ["red1", "blue1", "green1"]

    asyncio.run(_with_agent(fake, body))


def test_locked_403():
    fake = FakeSkillServer(locked=True)

    async def body(agent, rts, lines, logs):
        rt = rts[0]
        n0 = len(rt.sent)
        await rt.incoming.put(fn_call_done("pick_cup", {"cup_id": "blue1"}))
        await _wait_for(lambda: "response.create" in rt.types()[n0:])
        out = json.loads(rt.sent[n0]["item"]["output"])
        assert out["ok"] is False and out["http_status"] == 403
        assert "LOCKED" in out["error"] and "operator" in out["error"]
        assert rt.types()[-1] == "response.create"

    asyncio.run(_with_agent(fake, body))


def test_stop_key_and_text_and_bad_args():
    fake = FakeSkillServer()

    async def body(agent, rts, lines, logs):
        rt = rts[0]
        await lines.put("s\n")
        await _wait_for(lambda: fake.stops)
        n0 = len(rt.sent)
        await lines.put("pick the red cup\n")
        await _wait_for(lambda: "response.create" in rt.types()[n0:])
        msg = rt.sent[n0]["item"]
        assert msg["content"] == [{"type": "input_text", "text": "pick the red cup"}]
        n1 = len(rt.sent)
        await rt.incoming.put({"type": "response.done", "response": {"output": [
            {"type": "function_call", "name": "pick_cup", "call_id": "b", "arguments": "nope"}]}})
        await _wait_for(lambda: "response.create" in rt.types()[n1:])
        assert "not a JSON object" in rt.sent[n1]["item"]["output"]
        assert fake.calls == []

    asyncio.run(_with_agent(fake, body))


def test_reconnect_once():
    fake = FakeSkillServer()

    async def body(agent, rts, lines, logs):
        await rts[0].incoming.put(None)  # socket dropped
        await _wait_for(lambda: len(rts) == 2 and rts[1].sent)
        assert rts[0].closed
        assert rts[1].sent[0]["type"] == "session.update"
        assert any("reconnecting" in line for line in logs)

    asyncio.run(_with_agent(fake, body))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("all realtime_agent tests passed")
