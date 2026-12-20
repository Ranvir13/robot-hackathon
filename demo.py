"""One-command stacking show: GPT plans and commentates, code does the motion.

    uv run demo.py                         # real arm: asks once "run the show? y/N"
    uv run demo.py --goal "stack everything on L"
    uv run demo.py --fake                  # rehearse offline (no robot, no motion)
    uv run demo.py --no-voice --no-verify

Flow: spot_status -> gpt-6.3-astra writes a plan (which spot onto which) + hype lines
-> validate (fallback: everything onto M) -> run pick_spot/drop_on with GPT grasp checks
from the side camera, commentary playing in parallel (never blocks the motion).
"""

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import rua_compat  # noqa: E402,F401
from agent import register_tracks  # noqa: E402
from robot_tools import RobotInterface  # noqa: E402

PLANNER = os.environ.get("OPENAI_AGENT_MODEL", "gpt-6.3-astra")
VOICE_STYLE = ("Energetic sports commentator calling a robot stacking final. Short, punchy, "
               "warm, never mean.")


def fallback_plan(status: dict, target: str = "M") -> dict:
    moves = [{"pick": s, "drop": target} for s in status["taught"]
             if s != target and status["cups"].get(s, 0) == 1]
    return {"target": target, "moves": moves, "intro": "Three cups. One tower. Let's go!",
            "outro": "And that is a perfect stack!"}


def validate(plan: dict, status: dict) -> str | None:
    cups = dict(status["cups"])
    taught = set(status["taught"])
    if not isinstance(plan.get("moves"), list) or not plan["moves"]:
        return "no moves"
    for m in plan["moves"]:
        p, d = str(m.get("pick", "")).upper(), str(m.get("drop", "")).upper()
        if p not in taught or d not in taught or p == d:
            return f"bad move {m}"
        if cups.get(p, 0) != 1:
            return f"{p} has {cups.get(p, 0)} cups (can only pick a single cup)"
        cups[p] -= 1
        cups[d] = cups.get(d, 0) + 1
        m["pick"], m["drop"] = p, d
    return None


async def llm_plan(status: dict, goal: str) -> dict:
    from openai import AsyncOpenAI

    prompt = (
        "You direct a robot arm stacking paper cups on taught table spots.\n"
        f"State: {json.dumps(status)}\nGoal: {goal}\n"
        "A move picks the single cup on one spot and drops it onto another spot (nesting). "
        "You can only pick from a spot holding exactly 1 cup. Reply with JSON only: "
        '{"target": "<spot>", "moves": [{"pick": "L", "drop": "M"}], '
        '"intro": "<one hype line, max 12 words>", "outro": "<one celebration line, max 12 words>"}'
    )
    async with AsyncOpenAI() as client:
        r = await client.responses.create(model=PLANNER, input=prompt)
    text = r.output_text.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
    return json.loads(text)


class Voice:
    """Commentary that never blocks the arm: one line at a time, newest wins."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled
        self.task: asyncio.Task | None = None

    def say(self, text: str) -> None:
        print(f"🎙  {text}")
        if not self.enabled or (self.task and not self.task.done()):
            return  # skip if still talking: motion first
        import say
        self.task = asyncio.create_task(say.speak_async(text, instructions=VOICE_STYLE))

    async def finish(self) -> None:
        if self.task:
            try:
                await asyncio.wait_for(self.task, 15)
            except Exception:
                pass


async def run(args) -> int:
    if args.fake:
        from fake_robot import FakeRobot
        robot = FakeRobot()
    else:
        from robot_skills import Robot
        robot = Robot()
    if args.no_verify or args.fake:
        os.environ["SPOTS_VERIFY"] = "0"
    voice = Voice(not args.no_voice)
    armed = {"ok": args.fake or args.yes}

    async def approve(name, args_, preview):
        return armed["ok"] and float(args_.get("speed", 0) or 0) <= 0.5

    async with robot:
        iface = RobotInterface(robot, approve=approve)
        register_tracks(iface)
        iface.narrate = voice.say
        status = (await iface.execute("spot_status"))
        print("spots:", status)
        plan, why = None, ""
        if not args.no_llm:
            t = time.time()
            try:
                plan = await llm_plan({k: status[k] for k in ("taught", "cups")}, args.goal)
                why = validate(plan, status)
                print(f"[plan] {PLANNER} in {time.time() - t:.1f}s: {plan}" + (f"  INVALID: {why}" if why else ""))
            except Exception as e:
                why = f"planner error: {e}"
                print("[plan]", why)
        if plan is None or why:
            plan = fallback_plan(status)
            print("[plan] fallback:", plan)
        moves = " then ".join(f"{m['pick']} onto {m['drop']}" for m in plan["moves"])
        print(f"\nPLAN: {moves}")
        if not armed["ok"]:
            ans = await asyncio.to_thread(input, "Run the show on the REAL arm? (everyone clear) y/N ")
            armed["ok"] = ans.strip().lower() == "y"
            if not armed["ok"]:
                print("cancelled, nothing moved")
                return 1
        await iface.execute("enable")
        voice.say(plan.get("intro") or "Let's stack!")
        t0 = time.time()
        for i, m in enumerate(plan["moves"], 1):
            print(f"\n--- move {i}/{len(plan['moves'])}: {m['pick']} -> {m['drop']}")
            r = await iface.execute("pick_spot", {"spot": m["pick"]})
            print("pick:", r)
            if not r["ok"]:
                voice.say("That one got away from me. Stopping safely.")
                await voice.finish()
                return 2
            r = await iface.execute("drop_on", {"spot": m["drop"]})
            print("drop:", r)
            if not r["ok"]:
                return 3
            if i < len(plan["moves"]):
                voice.say(f"Cup {i + 1}, coming up!")
        await iface.execute("move_to_pose", {"name": f"above_{plan['target']}", "speed": 0.3})
        voice.say(plan.get("outro") or "Stacked!")
        print(f"\nDONE in {time.time() - t0:.0f}s: {(await iface.execute('spot_status'))}")
        await voice.finish()
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--goal", default="stack all the cups into one tower on M")
    ap.add_argument("--fake", action="store_true", help="offline rehearsal, no robot")
    ap.add_argument("--yes", action="store_true", help="skip the single y/N (operator already cleared the area)")
    ap.add_argument("--no-voice", action="store_true")
    ap.add_argument("--no-verify", action="store_true", help="skip GPT grasp checks")
    ap.add_argument("--no-llm", action="store_true", help="fixed plan, no planner call")
    sys.exit(asyncio.run(run(ap.parse_args())))


if __name__ == "__main__":
    main()
