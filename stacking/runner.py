"""Execute a validated plan step by step.

After every place the arm returns to the survey pose and re-detects; plan ids
are re-matched to the fresh detection (same colour, nearest pixel), so the next
pick uses an up-to-date position. A failed grasp is retried once (after a fresh
survey); a second failure, a failed place, a lost cup or a refused approval
stops the run. Every motion goes through `approve` (robot_tools.ask_terminal shape).
"""

from stacking import cups as cupslib
from stacking import skills
from stacking.planner import validate_plan


async def run_plan(robot, plan: list[dict], detected: list[dict], cfg: dict, approve,
                   cal: dict | None = None, log=print) -> dict:
    reason = validate_plan(plan, detected)
    if reason:
        return {"ok": False, "reason": f"invalid plan: {reason}", "done": 0}
    by_id = {c["id"]: dict(c) for c in detected}
    stack_n = {cid: 1 for cid in by_id}   # cups in the stack standing at this id
    nested: set[str] = set()
    done, history = 0, []

    def stop(why: str, holding: str | None = None) -> dict:
        log(f"[runner] STOP: {why}")
        return {"ok": False, "reason": why, "done": done, "history": history,
                "holding": holding}

    async def resurvey() -> str | None:
        seen, _ = await skills.survey(robot, cfg, approve, cal)
        expected = [by_id[i] for i in by_id if i not in nested]
        matched = cupslib.match_cups(expected, seen, cfg["match_px"])
        for cid, det in matched.items():
            by_id[cid].update(px=det["px"], py=det["py"], radius_px=det["radius_px"],
                              table_xy_mm=det["table_xy_mm"])
        lost = [c["id"] for c in expected if c["id"] not in matched]
        return f"lost track of {', '.join(lost)}" if lost else None

    try:
        for i in range(0, len(plan), 2):
            cid, tid = plan[i]["cup_id"], plan[i + 1]["target_id"]
            cup = by_id[cid]
            log(f"[runner] step {i // 2 + 1}/{len(plan) // 2}: {cid} -> {tid}")
            for attempt in (1, 2):
                r = await skills.pick_cup(robot, cup, cfg, approve)
                history.append({"pick": cid, "attempt": attempt, **r})
                if r["ok"]:
                    break
                log(f"[runner] pick {cid} failed ({r['reason']}), attempt {attempt}")
                if attempt == 2:
                    return stop(f"pick {cid} failed twice: {r['reason']}")
                lost = await resurvey()
                if lost:
                    return stop(lost)
            pr = await skills.place_into(robot, by_id[tid], cfg, approve, cup["colour"],
                                         stack_n[tid])
            history.append({"place_into": tid, **pr})
            if r.get("dry_run"):
                done += 1
                continue  # dry run: nothing changed on the table
            if not pr["ok"]:
                return stop(f"place {cid} into {tid} failed: {pr['reason']}", holding=cid)
            nested.add(cid)
            stack_n[tid] += stack_n[cid]
            by_id[tid]["colour"] = cup["colour"]  # the stack now looks like its top cup
            done += 1
            lost = await resurvey()
            if lost and i + 2 < len(plan):
                return stop(lost)
    except skills.NotApproved as e:
        return stop(str(e))
    log(f"[runner] plan finished: {done} moves")
    return {"ok": True, "done": done, "history": history,
            "stacks": {t: n for t, n in stack_n.items() if t not in nested and n > 1}}


# ---- human-run CLI (connects to the real robot; every motion asks y/N) --------
async def _cli(a) -> None:
    import json

    from robot_skills import Robot
    from robot_tools import ask_terminal

    from stacking import calibrate, planner

    cfg = skills.load_cfg(dry_run=a.dry_run)
    cal = calibrate.load()
    if cal is None:
        raise SystemExit("no stacking/calibration.json: run `python -m stacking.calibrate` first")
    async with Robot() as robot:
        await robot.enable()
        found, jpeg = await skills.survey(robot, cfg, ask_terminal, cal)
        (calibrate.CAL_FILE.parent / "last_survey.jpg").write_bytes(cupslib.annotate(jpeg, found))
        print(json.dumps(found, indent=1))
        if a.detect_only:
            return
        if a.gains:
            cup = next(c for c in found if c["colour"] == a.gains)
            x, y = (cup["table_xy_mm"][k] + cfg["rim_offset_mm"][k] for k in (0, 1))
            await skills.move_xyz(robot, ask_terminal, [x, y, cfg["z_carry_mm"]], cfg, "above cup")
            z = skills.rim_z(cfg) + cfg["z_hover_mm"]
            await skills.move_xyz(robot, ask_terminal, [x, y, z], cfg, "hover")
            print(await skills.calibrate_gains(robot, ask_terminal, cfg, a.gains, skills.rim_z(cfg)))
            return
        made = await planner.make_plan(found, a.goal, a.llm, image_jpeg=jpeg)
        print(f"plan ({made['source']}) {made['note']}")
        for s in made["plan"]:
            print("  ", s)
        if input("run this plan? [y/N] ").strip().lower() == "y":
            print(await run_plan(robot, made["plan"], found, cfg, ask_terminal, cal))


def main() -> None:
    import argparse
    import asyncio

    ap = argparse.ArgumentParser(description="Sort and nest cups (MOVES THE ARM, asks y/N per move)")
    ap.add_argument("--dry-run", action="store_true", help="hover + re-centre only, no grasp")
    ap.add_argument("--detect-only", action="store_true", help="survey and print cups, then stop")
    ap.add_argument("--gains", metavar="COLOUR", help="hover over a cup of COLOUR and measure px_to_mm")
    ap.add_argument("--goal", default="", help="natural-language goal for the LLM planner")
    ap.add_argument("--llm", action="store_true", help="plan with OpenAI (falls back if invalid)")
    asyncio.run(_cli(ap.parse_args()))


if __name__ == "__main__":
    main()
