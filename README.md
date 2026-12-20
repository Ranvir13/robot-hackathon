# Robot Hackathon: SO-101 + OpenAI via Hebbian RUA

Built at the Physical AI Hackathon by Hebbian Robotics & OpenAI (Singapore, 20 Dec 2026).
An SO-101 arm with a wrist camera, controlled through the
[Hebbian RUA SDK](https://github.com/hebbian-robotics). The AI side uses OpenAI models only.

## Setup

```sh
uv sync
rua auth login
export OPENAI_API_KEY=...          # never commit this
```

## Scripts

| Script | What it does | Moves the arm? |
| --- | --- | --- |
| `check.py` | Prints arm mode, joints, tool pose and cameras, and saves a wrist JPEG to `snapshots/` | No |
| `teach.py` | Saves joint poses to `poses.json` while you move the arm by hand (Manual / "Disable in place") | No |
| `robot_skills.py` | `Robot` helpers: `enable`, `move_to_pose`, `move_to_xyz`, `gripper`, `get_wrist_jpeg`, `stop` | Yes, if you call them |
| `console/server.py` | Operator web console: live wrist cam + overlays, state, STOP, preview→go pose moves, gripper, teach, TTS, ask-GPT | Only when you click Enable/Go/Gripper |
| `robot_tools.py` | **The robot interface**: 10 tools (`get_state`, `look`, `move_to_pose`, `move_relative`, `gripper`, `check_grasp`, `say`, `stop`…) as `execute(name, args) -> dict` + OpenAI tool schemas. Motion needs operator approval | Only when approved |
| `robot_cli.py` | Call any tool from the terminal: `uv run robot_cli.py look detector=aruco` | Asks y/N first |
| `agent.py` | OpenAI Responses agent that drives the robot through those tools | Asks y/N per motion |
| `vision.py` | ArUco + HSV colour-blob detection on wrist frames | No |
| `say.py` | OpenAI TTS playback with an `on_level(t, level)` hook for gripper "mouth" sync | No |

```sh
uv run check.py
uv run teach.py
uv run say.py --meter "Hello judges"
uv run console/server.py           # open http://127.0.0.1:8800
```

## Safety

- All moves are capped at `SPEED_LIMIT = 0.5 rad/s` in `robot_skills.py` while testing.
- Joint moves are compiled on the server first (no motion), and the per-joint travel is printed.
  Cartesian moves use `preview_poses`.
- Code finds positions (OpenCV/ArUco). The LLM only decides what to do.

## Known SDK issue

The `hebbian-rua` 0.3.0 wheel on PyPI fails on `import hebbian_rua`
(`_native` has no `NativeInteractiveJob`). `rua_compat.py` patches this, so import it first.

RUA tokens last ~30 min; `rua_auth.py` fetches them from the native `rua` CLI and `robot_skills.Robot` reconnects before expiry. The cloud server requires session recording.

## Skydive / voice control (docs/PLAN_skydive.md)

```sh
uv run console/server.py --lan          # real arm; prints the cockpit URL (with key) for Skydive
uv run console/server.py --fake --lan   # simulated table, rehearse with no robot
uv run realtime_agent.py --server http://127.0.0.1:8800   # voice agent (needs libportaudio2)
```
- The Skydive laptop opens the printed `/cockpit?k=...` URL. One button = one whole skill.
- Motion is LOCKED until the operator clicks "Allow motion 2 min / 5 min" on http://127.0.0.1:8800 (localhost only).
- Remote clients can only reach the cockpit, scene, frame, skill and stop endpoints. Every call is logged in `logs/skills.jsonl`.
- Tests: `console/test_skill_server.py` (25 safety checks), `test_realtime_agent.py`.

## Stacking show (the demo)

```sh
uv run demo.py --fake          # rehearse offline
uv run demo.py                 # real arm: GPT plans + commentates, asks y/N once
```
- 3 taught table spots **L, M, R** (`stacking/spots.py`): `grip_X` (rim pinch) and `above_X` (carry height)
  in `poses.json`; L and R are M rotated ±40° at the base.
- `pick_spot` → GPT (`gpt-6.1-terra`) checks the side camera (iPhone streamed via RUA, `RUA_SIDE_CAMERA`)
  that the cup is off the table, re-grips once if not. `drop_on` releases over the target so it nests.
- `gpt-6.3-astra` plans the order and writes the hype lines; commentary never blocks the motion.
- Skydive cockpit shows the side view + wrist camera and has PICK FROM / DROP ONTO / STACK ALL buttons.
