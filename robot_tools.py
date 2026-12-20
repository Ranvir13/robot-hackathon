"""The robot interface: one set of skills shared by tests, the CLI and the OpenAI agent.

Every tool:  async execute(name, args) -> dict   (JSON-safe, always has "ok")
OpenAI:      TOOLS  (Responses API function-tool schemas)
CLI:         uv run robot_cli.py <tool> [key=value ...]

Read-only tools: get_state, list_poses, look, check_grasp, say
Motion tools:    enable, move_to_pose, move_relative, gripper, stop
Motion tools only run when an `approve(name, args, preview)` callback says yes.
Add idea-specific skills (pick_cup, dunk, lift_cup...) by adding to SPECS and
a method named tool_<name>.
"""

import asyncio
import base64
import math
import os
from collections.abc import Awaitable, Callable

import robot_skills
import say
import vision
from robot_skills import Robot, SkillError

VISION_MODEL = os.environ.get("OPENAI_VISION_MODEL", "gpt-6.1-terra")
SIDE_CAMERA = os.environ.get("RUA_SIDE_CAMERA", "")  # phone streamed via RUA; "" = auto


def side_camera(cameras) -> str | None:
    """The phone camera: $RUA_SIDE_CAMERA, else any camera with 'phone' in its name."""
    cams = list(cameras or [])
    if SIDE_CAMERA in cams:
        return SIDE_CAMERA
    return next((c for c in cams if "phone" in c.lower()), None)
MAX_RELATIVE_MM = 40.0  # biggest single Cartesian nudge
MOTION = {"enable", "move_to_pose", "move_relative", "gripper"}

Approve = Callable[[str, dict, dict | None], Awaitable[bool]]


def _fn(name: str, description: str, props: dict | None = None, required: list | None = None):
    return {
        "type": "function",
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": props or {},
            "required": required or [],
            "additionalProperties": False,
        },
    }


SPECS = [
    _fn("get_state", "Read arm mode, joint angles (deg), tool position (mm, world: +X forward, "
        "+Y left, +Z up), gripper opening (0 closed..1 open). No motion."),
    _fn("list_poses", "List the named joint poses taught by hand (e.g. home, survey)."),
    _fn("look", "Capture the wrist camera (mounted above the gripper, looking toward the fingers) "
        "and run code-based detection. Positions are image pixels (320x240, centre 160,120).",
        {"detector": {"type": "string", "enum": ["colour", "aruco", "none"],
                      "description": "colour blobs, ArUco markers, or just the image"}},
        ["detector"]),
    _fn("check_grasp", "Ask vision whether an object is held between the gripper fingers. "
        "The gripper itself cannot sense a grasp."),
    _fn("enable", "Power the motors, holding the current pose. Needed before motion."),
    _fn("move_to_pose", "Move to a taught joint pose. Previewed and speed-limited.",
        {"name": {"type": "string"},
         "speed": {"type": "number", "description": "rad/s, max 0.5"}},
        ["name", "speed"]),
    _fn("move_relative", f"Nudge the tool in world millimetres from where it is now "
        f"(max {MAX_RELATIVE_MM:.0f} mm per axis). Use small steps to centre on things.",
        {"dx_mm": {"type": "number"}, "dy_mm": {"type": "number"}, "dz_mm": {"type": "number"}},
        ["dx_mm", "dy_mm", "dz_mm"]),
    _fn("gripper", "Set the gripper opening, 0 = closed, 1 = fully open.",
        {"opening": {"type": "number"}}, ["opening"]),
    _fn("stop", "Brake and hold immediately."),
    _fn("say", "Speak a short line aloud through the laptop speaker (OpenAI TTS).",
        {"text": {"type": "string"}, "style": {"type": "string",
                                               "description": "tone, e.g. calm, hype commentator"}},
        ["text", "style"]),
]
TOOLS = SPECS  # Responses API format: client.responses.create(..., tools=TOOLS)


async def deny_all(name: str, args: dict, preview: dict | None) -> bool:
    return False


async def ask_terminal(name: str, args: dict, preview: dict | None) -> bool:
    """Default approver for scripts: show what will move, wait for y/N."""
    print(f"\n[approve] {name} {args}")
    if preview:
        for t in preview.get("travel", []):
            print(f"   {t['joint']:14s} {t['from_deg']:+7.1f} -> {t['to_deg']:+7.1f} (Δ {t['delta_deg']:+.1f})")
        if "target_mm" in preview:
            print(f"   tool {preview['from_mm']} -> {preview['target_mm']} mm")
    answer = await asyncio.to_thread(input, "   run it? [y/N] ")
    return answer.strip().lower() == "y"


class RobotInterface:
    def __init__(self, robot: Robot, approve: Approve = ask_terminal) -> None:
        self.robot = robot
        self.approve = approve
        self.last_jpeg: bytes | None = None

    async def execute(self, name: str, args: dict | None = None) -> dict:
        args = args or {}
        fn = getattr(self, f"tool_{name}", None)
        if fn is None:
            return {"ok": False, "error": f"unknown tool {name!r}"}
        try:
            return {"ok": True, **(await fn(**args))}
        except (SkillError, ValueError, TypeError) as e:
            return {"ok": False, "error": str(e)}

    async def _approved(self, name: str, args: dict, preview: dict | None = None) -> None:
        if not await self.approve(name, args, preview):
            raise SkillError(f"{name} not approved by the operator")

    # ---- read-only ----------------------------------------------------
    async def tool_get_state(self) -> dict:
        st = await self.robot.state()
        return {
            "mode": str(st.mode), "fault": st.fault,
            "joints_deg": dict(zip(robot_skills.JOINT_NAMES,
                                   [round(math.degrees(j), 1) for j in st.measured_joints or []])),
            "tool_mm": [round(v * 1000) for v in st.tool.position] if st.tool else None,
            "gripper": None if st.gripper_opening is None else round(st.gripper_opening, 2),
        }

    async def tool_list_poses(self) -> dict:
        return {"poses": list(robot_skills.load_poses())}

    async def tool_look(self, detector: str = "colour") -> dict:
        self.last_jpeg = await self.robot.get_wrist_jpeg()
        _, dets = await asyncio.to_thread(vision.detect, self.last_jpeg, detector)
        return {"image_size": [320, 240], "detections": dets[:12]}

    async def tool_check_grasp(self) -> dict:
        """GPT vision: is a cup held in the gripper and off the table? Uses the side camera
        (phone) when RUA lists it, plus the wrist camera."""
        from openai import AsyncOpenAI

        images, names = [], []
        cam = side_camera(getattr(self.robot, "cameras", None))
        if cam:
            try:
                images.append(await self.robot.get_jpeg(cam))
                names.append("side view of the robot arm")
            except Exception:
                pass
        images.append(await self.robot.get_wrist_jpeg())
        names.append("wrist camera above the gripper, looking at its fingers")
        content = [{"type": "input_text", "text":
                    "Robot arm with a two-finger gripper. Images: " + "; ".join(
                        f"#{i + 1} {n}" for i, n in enumerate(names)) +
                    ". Is a paper cup held by the gripper AND lifted off the table (not resting "
                    "on it)? Answer 'yes' or 'no' first, then a few words."}]
        content += [{"type": "input_image", "image_url": "data:image/jpeg;base64," +
                     base64.b64encode(j).decode()} for j in images]
        async with AsyncOpenAI() as client:
            r = await client.responses.create(model=VISION_MODEL,
                                              input=[{"role": "user", "content": content}])
        text = r.output_text.strip()
        self.last_jpeg = images[0]
        return {"holding": text.lower().startswith("yes"), "detail": text,
                "used_side_camera": len(images) > 1}

    async def tool_say(self, text: str, style: str = "") -> dict:
        await say.speak_async(text, instructions=style or None)
        return {"said": text}

    async def tool_stop(self) -> dict:
        await self.robot.stop()
        return {"stopped": True}

    # ---- motion (approval required) -----------------------------------
    async def tool_enable(self) -> dict:
        await self._approved("enable", {})
        await self.robot.enable()
        return {"mode": "holding"}

    async def tool_move_to_pose(self, name: str, speed: float = 0.3) -> dict:
        preview = await self.robot.preview_pose(name, speed)
        await self._approved("move_to_pose", {"name": name, "speed": preview["speed"]}, preview)
        await self.robot.move_to_pose(name, preview["speed"], expected_revision=preview["revision"])
        return {"arrived": name}

    async def tool_move_relative(self, dx_mm: float, dy_mm: float, dz_mm: float) -> dict:
        for v in (dx_mm, dy_mm, dz_mm):
            if abs(v) > MAX_RELATIVE_MM:
                raise SkillError(f"step {v} mm exceeds {MAX_RELATIVE_MM} mm; use smaller steps")
        st = await self.robot.state()
        if st.tool is None:
            raise SkillError("no tool pose available")
        cur = [v * 1000 for v in st.tool.position]
        target = [cur[0] + dx_mm, cur[1] + dy_mm, cur[2] + dz_mm]
        await self._approved("move_relative", {"dx_mm": dx_mm, "dy_mm": dy_mm, "dz_mm": dz_mm},
                             {"from_mm": [round(v) for v in cur],
                              "target_mm": [round(v) for v in target]})
        await self.robot.move_to_xyz([v / 1000 for v in target], speed=0.25)
        return {"tool_mm": [round(v) for v in target]}

    async def tool_gripper(self, opening: float) -> dict:
        await self._approved("gripper", {"opening": opening})
        await self.robot.gripper(opening)
        return {"gripper": opening, "note": "use check_grasp to confirm a grasp"}
