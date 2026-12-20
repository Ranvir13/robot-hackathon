"""Tiny calibrated-adjustment loop: after a miss, change ONE knob by a bounded step.

Log: throwing/throw_log.json, a list of {"params": {...}, "result": {...}}.

Deterministic rule (always available, also the LLM fallback):
  miss-short / miss-long -> swing_speed +/- speed_step, kept in
                            [learn_min_speed, learn_max_speed] (and <= 2.5);
                            if speed is already at a bound, release_lead
                            by lead_step instead (sign: cfg["lead_longer_sign"])
  miss-left / miss-right -> pan_offset by pan_step (sign: cfg["pan_left_sign"])
  hit / no_cube / no_cup -> no change

Optional: an OpenAI model (Responses API, strict JSON schema) picks WHICH knob and
direction from the log; the step size and caps are still applied here in code.
"""

import json
import os
from pathlib import Path

from throwing.config import LOG_FILE
from throwing.throw_skill import HARD_MAX_SPEED, SAFE_SPEED

KNOBS = ("swing_speed", "release_lead", "pan_offset")
LLM_SCHEMA = {
    "type": "object",
    "properties": {
        "knob": {"type": "string", "enum": [*KNOBS, "none"]},
        "direction": {"type": "string", "enum": ["increase", "decrease"]},
        "reason": {"type": "string"},
    },
    "required": ["knob", "direction", "reason"],
    "additionalProperties": False,
}


def load_log(path: Path = LOG_FILE) -> list[dict]:
    return json.loads(path.read_text()) if path.exists() else []


def record(params: dict, result: dict, path: Path = LOG_FILE) -> list[dict]:
    log = load_log(path)
    keep = {k: v for k, v in result.items() if k != "jpeg"}
    log.append({"params": params, "result": keep})
    path.write_text(json.dumps(log, indent=2))
    return log


def speed_cap(cfg: dict) -> float:
    return min(float(cfg["learn_max_speed"]), HARD_MAX_SPEED)


def apply(params: dict, knob: str, direction: str, cfg: dict) -> tuple[dict, dict | None]:
    """Change one knob by its bounded step. Returns (new_params, change or None)."""
    if knob not in KNOBS:
        return dict(params), None
    sign = 1 if direction == "increase" else -1
    new = dict(params)
    old = float(params[knob])
    if knob == "swing_speed":
        cap = speed_cap(cfg)
        if not new.get("allow_fast"):
            cap = min(cap, SAFE_SPEED)
        val = min(max(old + sign * cfg["speed_step"], cfg["learn_min_speed"]), cap)
    elif knob == "release_lead":
        val = min(max(old + sign * cfg["lead_step"], 0.0), cfg["lead_max"])
    else:
        val = min(max(old + sign * cfg["pan_step"], -cfg["pan_max"]), cfg["pan_max"])
    val = round(val, 4)
    if abs(val - old) < 1e-9:
        return new, None
    new[knob] = val
    return new, {"knob": knob, "from": old, "to": val}


def rule(params: dict, result: str, cfg: dict) -> tuple[dict, dict | None]:
    if result in ("miss-short", "miss-long"):
        longer = result == "miss-short"
        new, change = apply(params, "swing_speed", "increase" if longer else "decrease", cfg)
        if change is None:  # speed at its bound: try the release timing
            up = (cfg["lead_longer_sign"] > 0) == longer
            new, change = apply(params, "release_lead", "increase" if up else "decrease", cfg)
        return new, change
    if result in ("miss-left", "miss-right"):
        up = (cfg["pan_left_sign"] > 0) == (result == "miss-right")
        return apply(params, "pan_offset", "increase" if up else "decrease", cfg)
    return dict(params), None


async def llm_choice(params: dict, result: dict, log: list[dict], cfg: dict) -> dict:
    from openai import AsyncOpenAI

    model = os.environ.get("OPENAI_AGENT_MODEL", "gpt-6.3-astra")
    brief = (
        "A robot arm lobs a cube at a cup. After each throw you choose ONE knob to nudge "
        "by a fixed small step: swing_speed (rad/s, faster = farther), release_lead "
        f"(0..1, {'larger' if cfg['lead_longer_sign'] > 0 else 'smaller'} = farther), "
        f"pan_offset (rad, {'larger' if cfg['pan_left_sign'] > 0 else 'smaller'} = more left). "
        "Or 'none' if it was a hit. Use the history to avoid oscillating."
    )
    history = [{"params": {k: e["params"].get(k) for k in KNOBS}, "result": e["result"]}
               for e in log[-12:]]
    async with AsyncOpenAI() as client:
        r = await client.responses.create(
            model=model,
            input=[{"role": "system", "content": brief},
                   {"role": "user", "content": json.dumps(
                       {"current": {k: params.get(k) for k in KNOBS},
                        "last_result": result, "history": history})}],
            text={"format": {"type": "json_schema", "name": "throw_adjustment",
                             "schema": LLM_SCHEMA, "strict": True}},
        )
    return json.loads(r.output_text)


async def suggest(params: dict, result: dict, cfg: dict, *, log: list[dict] | None = None,
                  use_llm: bool = False) -> dict:
    """Next params after `result` (dict with "result"). Never exceeds the caps."""
    outcome = result.get("result")
    if use_llm and outcome not in ("hit", "no_cup", "no_cube"):
        try:
            choice = await llm_choice(params, result, log or [], cfg)
            new, change = apply(params, choice["knob"], choice["direction"], cfg)
            return {"params": new, "change": change, "source": "llm", "reason": choice["reason"]}
        except Exception as e:  # noqa: BLE001  network, schema, no key: fall back
            fallback = f"llm failed ({type(e).__name__}: {e}); rule used"
    else:
        fallback = "rule"
    new, change = rule(params, outcome, cfg)
    return {"params": new, "change": change, "source": "rule", "reason": fallback}
