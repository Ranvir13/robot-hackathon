# Rules for coding agents (Codex, Claude, any other)

Project: SO-101 arm (5 joints + gripper) on Hebbian RUA Cloud, one wrist camera
(320x240, above the gripper, looking at the fingers). World frame: +X forward,
+Y left, +Z up, metres in the SDK. Table surface z=0 (guard at +10 mm).

## Safety (hard rules)
- NEVER run code that connects to the real robot (`Robot()`, `RuaClient`,
  `robot_cli.py`, `agent.py`, `console/server.py`, `check.py`, `teach.py`).
  A human runs those. Test offline with `fake_robot.FakeRobot` and the JPEGs in
  `snapshots/` or `testdata/`.
- All motion goes through `robot_skills.Robot` methods (speed-clamped). Never
  call the RUA SDK motion APIs directly from new code.
- Default speeds <= 0.5 rad/s. Anything faster must be an explicit parameter,
  clearly named (e.g. `throw_speed`) and documented, never a default.
- Before any motion, code must preview (`preview_joints`/`preview_pose`, or
  `move_to_xyz` which previews) and pass `expected_revision` where available.
- The robot's AI must use OpenAI models only. No Anthropic models in project code.
- Never put API keys or tokens in code, tests or git.

## Architecture
- Code finds positions (OpenCV, colour, ArUco). The LLM decides WHAT to do.
- Keep the LLM out of fast loops. Skills are deterministic Python.
- `robot_tools.RobotInterface.execute(name, args) -> dict` is the tool layer
  the OpenAI agent calls. Motion tools require the `approve` callback.
- `rua_compat` must be imported before `hebbian_rua` (SDK 0.3.0 bug).
- Python 3.12 via uv. Run tests with `uv run python -m pytest` or plain scripts.

## Working in parallel
- Each track owns one folder (`stacking/`, `throwing/`). Do not edit shared
  files (`robot_skills.py`, `robot_tools.py`, `vision.py`, `console/`) — if you
  need a change there, put it in your folder and note it in your README.
- Expose your skills as `register(iface: RobotInterface)` adding tool specs
  and handlers, so integration is one import.
