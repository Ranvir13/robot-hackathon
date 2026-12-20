"""Plans are lists of steps over DETECTED cup ids (never coordinates):

    [{"action": "pick", "cup_id": "red2", "target_id": None},
     {"action": "place_into", "cup_id": "red2", "target_id": "red1"}, ...]

deterministic_plan(): group by colour, nest each group into its biggest, most
central cup. llm_plan(): an OpenAI model (Responses API) turns a natural-language
goal into such a plan; it is validated and replaced by the deterministic plan if
it is invalid or the call fails.
"""

import base64
import json
import math
import os

MODEL = os.environ.get("OPENAI_AGENT_MODEL", "gpt-6.3-astra")
IMAGE_CENTRE = (160, 120)

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "steps": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["pick", "place_into"]},
                "cup_id": {"type": "string"},
                "target_id": {"type": ["string", "null"]},
            },
            "required": ["action", "cup_id", "target_id"],
            "additionalProperties": False,
        }},
        "comment": {"type": "string"},
    },
    "required": ["steps", "comment"],
    "additionalProperties": False,
}

INSTRUCTIONS = """You plan cup moves for a one-arm robot. Cups stand upright on a table and
are nested by dropping one cup into another (any colour fits into any cup). The robot holds
one cup at a time. Output steps as pairs: {"action":"pick","cup_id":A,"target_id":null}
then {"action":"place_into","cup_id":A,"target_id":B}. B is the BOTTOM cup of a stack
(the cup still standing on the table), never a cup that was already moved. A cup that other
cups were placed into must not be picked. The LAST cup placed into a stack ends up on top.
Use only the given cup ids. Never output coordinates."""


def _centrality(c: dict) -> float:
    return math.hypot(c["px"] - IMAGE_CENTRE[0], c["py"] - IMAGE_CENTRE[1])


def deterministic_plan(cups: list[dict]) -> list[dict]:
    groups: dict[str, list[dict]] = {}
    for c in cups:
        groups.setdefault(c["colour"], []).append(c)
    plan = []
    for colour in sorted(groups):
        group = groups[colour]
        if len(group) < 2:
            continue
        base = max(group, key=lambda c: (round(c["radius_px"] / 3), -_centrality(c)))
        for c in sorted(group, key=_centrality, reverse=True):  # outer cups first
            if c is base:
                continue
            plan += [{"action": "pick", "cup_id": c["id"], "target_id": None},
                     {"action": "place_into", "cup_id": c["id"], "target_id": base["id"]}]
    return plan


def validate_plan(plan, cups: list[dict]) -> str | None:
    """None if the plan is executable, else the reason it is not."""
    ids = {c["id"] for c in cups}
    if not isinstance(plan, list) or not plan:
        return "plan is empty or not a list"
    if len(plan) % 2:
        return "plan must be pick/place_into pairs"
    moved, bases = set(), set()
    for i in range(0, len(plan), 2):
        pick, place = plan[i], plan[i + 1]
        if not (isinstance(pick, dict) and isinstance(place, dict)):
            return f"step {i} is not an object"
        if pick.get("action") != "pick" or place.get("action") != "place_into":
            return f"steps {i},{i + 1} must be pick then place_into"
        cup, target = pick.get("cup_id"), place.get("target_id")
        if place.get("cup_id") != cup:
            return f"step {i + 1} places {place.get('cup_id')!r} but {cup!r} is held"
        if cup not in ids or target not in ids:
            return f"unknown cup id in steps {i},{i + 1}: {cup!r} -> {target!r}"
        if cup == target:
            return f"cannot place {cup} into itself"
        if cup in moved:
            return f"{cup} was already moved"
        if cup in bases:
            return f"{cup} has cups inside; cannot pick a stack"
        if target in moved:
            return f"{target} is already inside another cup; target the bottom cup"
        moved.add(cup)
        bases.add(target)
    return None


def cup_summary(cups: list[dict]) -> list[dict]:
    return [{"id": c["id"], "colour": c["colour"], "radius_px": c["radius_px"],
             "px": c["px"], "py": c["py"]} for c in cups]


async def llm_plan(cups: list[dict], goal: str, image_jpeg: bytes | None = None,
                   client=None, model: str = MODEL) -> list[dict]:
    """Ask the model for a plan. Raises on API / JSON errors; does not validate."""
    content = [{"type": "input_text", "text":
                f"Goal: {goal}\nDetected cups (image pixels, 320x240, for reference only):\n"
                + json.dumps(cup_summary(cups))}]
    if image_jpeg:
        content.append({"type": "input_image", "image_url":
                        "data:image/jpeg;base64," + base64.b64encode(image_jpeg).decode()})
    own = client is None
    if own:
        from openai import AsyncOpenAI

        client = AsyncOpenAI()
    try:
        r = await client.responses.create(
            model=model, instructions=INSTRUCTIONS,
            input=[{"role": "user", "content": content}],
            text={"format": {"type": "json_schema", "name": "cup_plan", "schema": PLAN_SCHEMA,
                             "strict": True}},
        )
    finally:
        if own:
            await client.close()
    return json.loads(r.output_text)["steps"]


async def make_plan(cups: list[dict], goal: str | None = None, use_llm: bool = False,
                    image_jpeg: bytes | None = None, client=None) -> dict:
    """-> {"plan", "source": "llm"|"deterministic", "note"}"""
    note = ""
    if use_llm and goal:
        try:
            plan = await llm_plan(cups, goal, image_jpeg, client)
            reason = validate_plan(plan, cups)
            if reason is None:
                return {"plan": plan, "source": "llm", "note": ""}
            note = f"LLM plan rejected: {reason}"
        except Exception as e:  # network, auth, JSON: fall back, never crash the run
            note = f"LLM planner failed: {type(e).__name__}: {e}"
    plan = deterministic_plan(cups)
    return {"plan": plan, "source": "deterministic", "note": note}
