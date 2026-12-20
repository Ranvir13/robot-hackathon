# Throwing track: lob a cube into a cup

Everything lives in `throwing/`. No shared files were changed.

```python
from throwing import tools as throwing_tools
throwing_tools.register(iface)   # adds pick_cube, throw, drop_shot, score_shot
```

## How it works

| file | what |
|---|---|
| `config.py` | all settings (placeholders), overridden by `throwing/config.json` |
| `throw_skill.py` | `ThrowParams`, `build_throw_job`, `throw`, `drop_shot` |
| `pick_cube.py` | go to `pick_view`, centre on the cube with the camera, grasp, lift, verify |
| `score.py` | from `cup_view`: hit / miss-short / miss-long / miss-left / miss-right |
| `learn.py` | JSON log + "change one knob by one bounded step" (optional OpenAI pick) |
| `tools.py` | `register(iface)` for the OpenAI agent / CLI |
| `test_offline.py` | offline tests on FakeRobot (run: `.venv/bin/python -m throwing.test_offline`) |

**The throw.** It is one RUA job with one `JobMove`: start, then an optional
"hold closed" waypoint, then a release waypoint with `gripper_opening`, then the
follow-through goal. The server times the jaw opening on the robot, so network
latency does not move the release point. Before anything moves, `throw()`:
1. checks the params (see Safety),
2. moves slowly to `throw_start` (previewed and approved),
3. checks that the measured joints match the start,
4. compiles the job on the server,
5. prints the joint travel for start, release and end, plus the timing,
6. asks `approve("throw", ...)`,
7. runs the job with `expected_revisions={arm: revision}`.

On FakeRobot, which has no `.server`, it logs the planned job instead.

The swing is given as `release_delta` / `end_delta` (rad per joint, from the
start pose) in `config.py`. `pan_offset` rotates the whole throw left or right.
`release_lead` (0..1) puts the "hold closed" waypoint at `(1 - lead)` of the way
to release, so the jaw opens over the last `lead` fraction.

**Pick.** A proportional controller works on the pixel error: `d_mm = px_to_mm @ (cube_px - centre_px)`.
Each step is at most 15 mm and it gives up after 8 steps. After that it descends to
`grasp_z_mm`, closes, lifts, and checks the grasp by camera: the cube colour blob
must be big, low in the image and near the centre.

**Score.** The cup is found by colour (`cup_colour`, using the rim circle) or by an
ArUco tag (`cup_aruco_id`, and cup centre = tag centre + `aruco_offset_px`). The cube
offset is projected onto `far_dir_px` / `left_dir_px`. A hit means the cube is within
`hit_radius_frac` cup radii of the centre. If the cube is not visible, the result is
`no_cube`, which can mean it is deep in the cup or out of view: a human decides.

**Learn.** A short or long miss changes `swing_speed` by +/-0.1. When speed is
at a bound, `release_lead` changes instead. A left or right miss changes
`pan_offset` by +/-0.03 rad. Only one knob changes per throw. Speed is never
raised above `learn_max_speed`, which defaults to 0.5. Without `allow_fast` it
also stays at or below 0.5. Hard cap: 2.5. If `use_llm=True`, the OpenAI model
(`OPENAI_AGENT_MODEL`) picks the knob and the direction, but the step and the caps
are still applied in code. If the call fails, the deterministic rule is used.

## Safety

- `ThrowParams.swing_speed` has no default. It is refused above 2.5 rad/s, and
  above 0.5 it needs `allow_fast=True` (`config.json: "allow_fast": true`, set by
  a human after a good dry run). `ThrowParams.dry_run(...)` is always 0.5 or less.
- Release and end joints must stay within 0.6 rad of the start, per joint,
  unless `allow_large_delta=True`.
- Every motion is previewed and goes through `approve`, including every
  centring nudge. All non-throw moves are at 0.5 rad/s or less.

## Poses a human must teach (teach.py)

- `pick_view`: gripper pointing down about 10-15 cm above where the cube sits, with the cube in view.
- `throw_start`: the wound-up start of the swing, holding the cube, clear of the table.
  Leave room for the follow-through (`end_delta`, up to 0.6 rad per joint).
- `cup_view`: camera looking down at the cup and the area around it.
- `cup_drop`: gripper right above the cup opening, for the `drop_shot` fallback.

## Calibrate (write the results into throwing/config.json)

1. **Colours**: check that `cube_colour` / `cup_colour` are detected under the venue light
   (`robot_cli.py look detector=colour`), and pick a cube colour that differs from the cup.
2. **Pick gains**: at `pick_view`, note the cube pixel, nudge +10 mm X, note it again,
   nudge back, then do the same for +10 mm Y. That gives J (px per mm), and
   `px_to_mm = inverse(J)`. Then set `centre_px` to the cube pixel when the
   fingers are exactly around the cube.
   Use `pick_dry_run: true` until centring converges.
3. **Grasp**: `grasp_z_mm` (20 mm floor), `gripper_open/closed`, and the `held_*` checks:
   look at a wrist image while holding the cube.
4. **Throw direction**: check the SIGNS of `release_delta` / `end_delta`. They
   are guesses. Find out which way `pan_offset` moves the aim and set `pan_left_sign`.
5. **cup_view directions**: `far_dir_px` / `left_dir_px` = which way "farther" and "left" point in
   the cup_view image.
6. **Release timing**: during the dry run, watch whether the jaw opens gradually from
   the hold waypoint (interpolated) or at once at the release waypoint (stepped).

## Safe test order on the real arm

Do these in order. Keep a hand on Stop and keep the area clear.

1. Offline: `.venv/bin/python -m throwing.test_offline` passes.
2. Teach the four poses. Check `robot_cli.py move_to_pose` for each at 0.3 rad/s.
3. Pick, dry: set `pick_dry_run: true` and check that centring converges. Then
   set it to false and check that the grasp check passes.
4. **Throw, dry, no cube, at swing_speed 0.5.** Read the travel table in the
   approval prompt before saying yes. Watch the direction, the follow-through
   clearance and when the jaw opens.
5. The same dry run at 0.5 with a cube: it drops a short way, which shows where
   the release happens.
6. Only then set `"allow_fast": true`. Raise `swing_speed` by hand in steps of
   0.2 rad/s or less (0.7, 0.9, ...). Do a dry run without the cube at each new
   speed first.
7. Turn on learning: raise `learn_max_speed` to the highest speed you have
   tested, then loop pick -> throw -> score_shot.
8. If throwing will not land, use `drop_shot`.
