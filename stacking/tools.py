"""Plug the stacking skills into robot_tools.RobotInterface (one import):

    from stacking import tools as stacking_tools
    stacking_tools.register(iface)     # adds detect_cups, pick_cup, place_into, run_stack_plan

Specs are appended to robot_tools.SPECS (== robot_tools.TOOLS) so agent.py and
robot_cli.py see them. Motion goes through iface.approve.
"""

import robot_tools
from robot_tools import _fn
from stacking import calibrate, cups, planner, runner, skills

SPECS = [
    _fn("detect_cups", "Go to the survey pose (motion, approved) and detect upright paper cups "
        "with code (colour + rim circle). Returns cup ids, colours, pixels and table XY in mm.",
        {"go_to_survey": {"type": "boolean",
                          "description": "move to the survey pose first (needed for table XY)"}},
        ["go_to_survey"]),
    _fn("pick_cup", "Pick a detected cup by pinching its rim (visual re-centre, grasp checked "
        "by camera). Call detect_cups first.", {"cup_id": {"type": "string"}}, ["cup_id"]),
    _fn("place_into", "Drop the held cup into another detected cup or stack (nesting). "
        "target_id is the bottom cup of the stack.", {"target_id": {"type": "string"}},
        ["target_id"]),
    _fn("run_stack_plan", "Survey, plan and run a whole sort-and-nest job. The plan uses cup "
        "ids only; code finds positions. Without use_llm: nest each colour into its biggest cup.",
        {"goal": {"type": "string", "description": "e.g. 'stack all cups into one tower, red on top'"},
         "use_llm": {"type": "boolean"}},
        ["goal", "use_llm"]),
]
NAMES = {s["name"] for s in SPECS}


def register(iface: robot_tools.RobotInterface, cfg: dict | None = None) -> None:
    cfg = cfg or skills.load_cfg()
    st = {"cups": {}, "stack_n": {}, "holding": None}
    known = {s["name"] for s in robot_tools.SPECS}
    robot_tools.SPECS.extend(s for s in SPECS if s["name"] not in known)
    robot_tools.MOTION |= NAMES

    async def tool_detect_cups(go_to_survey: bool = True) -> dict:
        cal = calibrate.load()
        if go_to_survey:
            found, jpeg = await skills.survey(iface.robot, cfg, iface.approve, cal)
        else:  # current view: pixels only, the homography is only valid at the survey pose
            jpeg = await iface.robot.get_wrist_jpeg()
            found = cups.detect_cups(jpeg, None)
        iface.last_jpeg = jpeg
        st["cups"] = {c["id"]: c for c in found}
        st["stack_n"] = {c["id"]: 1 for c in found}
        return {"cups": found, "calibrated": cal is not None}

    def _cup(cup_id: str) -> dict:
        if cup_id not in st["cups"]:
            raise skills.SkillError(f"unknown cup {cup_id!r}; known: {', '.join(st['cups']) or '-'}"
                                    " (call detect_cups)")
        return st["cups"][cup_id]

    async def tool_pick_cup(cup_id: str) -> dict:
        if st["holding"]:
            raise skills.SkillError(f"already holding {st['holding']}")
        r = await skills.pick_cup(iface.robot, _cup(cup_id), cfg, iface.approve)
        if r["ok"] and not r.get("dry_run"):
            st["holding"] = cup_id
        return r

    async def tool_place_into(target_id: str) -> dict:
        held = st["holding"]
        if not held:
            raise skills.SkillError("not holding a cup (call pick_cup)")
        r = await skills.place_into(iface.robot, _cup(target_id), cfg, iface.approve,
                                    st["cups"][held]["colour"], st["stack_n"].get(target_id, 1))
        if r["ok"] and not r.get("dry_run"):
            st["holding"] = None
            st["stack_n"][target_id] = st["stack_n"].get(target_id, 1) + 1
            st["cups"][target_id]["colour"] = st["cups"][held]["colour"]
            st["cups"].pop(held)
        return r

    async def tool_run_stack_plan(goal: str = "", use_llm: bool = False) -> dict:
        cal = calibrate.load()
        found, jpeg = await skills.survey(iface.robot, cfg, iface.approve, cal)
        made = await planner.make_plan(found, goal, use_llm, image_jpeg=jpeg)
        if not made["plan"]:
            return {"ok": False, "reason": "nothing to do", **made}
        result = await runner.run_plan(iface.robot, made["plan"], found, cfg, iface.approve, cal)
        return {**result, "plan": made["plan"], "plan_source": made["source"],
                "plan_note": made["note"]}

    for fn in (tool_detect_cups, tool_pick_cup, tool_place_into, tool_run_stack_plan):
        setattr(iface, fn.__name__, fn)
