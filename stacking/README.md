# Cup stacking track: sort paper cups by colour and nest them

## Move the nested pair into the third cup

[Watch the simulated transfer](results/nested-transfer.mp4). The arm places L into M,
then lifts both into R. The cups are 50 mm tall, with 70 mm rims and 58 mm bases.
The measured two-cup height is 66 mm. The simulation assumes a secure grip on
both walls during the second lift. MuJoCo models the drops and settling after
release. This replay cannot verify gripper function, grip strength or slip.

With the simulation dependencies below installed, run
`MUJOCO_GL=egl python -m stacking.sim_replay --nested` on Linux to write
`logs/nested-transfer.mp4`. This uses the simulated 45° layout only and leaves
the robot's saved poses unchanged.

## Skydive on a second computer

[Download the three-cup replay](results/cup-stack-simulation.mp4) · [Trial results](results/cup-results.csv) · [Full simulation data](results/cup-stress.json)

For the **three yellow rims**, use the MuJoCo instructions below. For a **cockpit
rehearsal**, the existing fake server has a separate five-cup colour scene.
The saved 30° layout failed the three-cup clearance check. The matched-angle
candidate runs only in MuJoCo. Keep the physical arm out of this rehearsal.

Install Git and uv on the host. The locked RUA package has Linux x86-64,
Linux ARM64 and Apple Silicon macOS wheels. A Windows laptop can use the
browser as the Skydive client with a compatible host on the same private network.

```sh
git clone https://github.com/Ranvir13/robot-hackathon.git
cd robot-hackathon
uv sync --frozen --python 3.12
```

For an existing clone, run `git pull --ff-only origin main` on main and repeat
the sync. The fake rehearsal needs no robot login or OpenAI key on the host.

1. On the host, run `uv run --frozen console/server.py --fake --port 8801`.
   Append `--lan` if the Skydive browser is on a different laptop.
2. Open `http://127.0.0.1:8801` on the host. Verify the **[FAKE]** label
   before clicking **Allow motion 2 min** for the simulated robot.
3. In the Skydive browser, open the cockpit URL printed by that host. On the
   same computer this is `http://127.0.0.1:8801/cockpit`. For LAN use the
   full private URL including the key. Keep it out of recordings and Git.
4. Give Skydive this instruction with the verified fake cockpit open.

   > Click SURVEY TABLE once. Wait for success. If red1 and red2 appear, click
   > PICK red1 once. Wait for success, then click NEST INTO red2 once. Report
   > the result and stop. If a button is missing, a step fails, or the panel
   > is locked, stop and tell me what you see.

5. Revoke the simulated lease on the operator page and press Ctrl+C in the
   host terminal when finished.

## Two cups on taped squares

[Watch the two-cup simulation](results/pair-simulation.mp4). The arm starts
at a measured 150 mm tool height. The left cup moves into the cup on the right.
The model assumes a secure grasp, estimated cup positions and 7 mm of carry sag.
It uses the same cup dimensions and contact model as the three-cup test below.
The right cup occupies slot M in the physics model. The unused third cup is
parked outside the work area.

With the local RUA model files described below, run these offline commands.

```sh
uv run --frozen --with mujoco==3.5.0 python -m stacking.sim_pair
MUJOCO_GL=egl uv run --frozen --with mujoco==3.5.0 --with imageio-ffmpeg python -m stacking.sim_replay --pair
```

The nominal run gave 14.6 mm of clearance over the receiving rim and a
66 mm settled stack. The inner finger cleared the source wall by only 3 mm.
Moving either cup by 5 mm in any one of four directions failed the simulation
checks. Camera alignment, slip and real clearance still need physical verification.
These commands do not write poses or connect to the robot.

## Colour sorting

One SO-101 arm, one wrist camera. **MVP:** upright paper cups of a few colours stand on the
table. The arm sorts them by colour and nests each colour into one cup. Allowable
placement error depends on the taper and rim thickness. **Stretch:** a 2+1 pyramid
of upside-down cups (not built yet: it needs ~5 mm accuracy and a different grasp).

## Offline test for three yellow-rim cups

The spot routine runs on `FakeRobot` and sends its recorded steps to a local MuJoCo
scene. The left cup goes into the middle cup, then the right cup goes into the pair.
The model uses a 70 mm rim, 58 mm base and 50 mm height. The measured pair is 66 mm
tall, giving a 16 mm nesting increment and an estimated 82 mm triple.

Run from the repository root with the SO-101 soft-gripper URDF and meshes in
`rua-docs/robots/so101/` or its `model/` subdirectory. The optional packages can run
in a temporary uv environment. No credentials or server are needed.

On a new clone, fetch the matching public RUA model files once. Skip this
step if you already have the checkout.

```sh
git clone https://github.com/Hebbian-Robotics/rua.git rua-docs
git -C rua-docs switch --detach e355e7e63ba29861c4d5cf6b7386dd0fd6083b11
```

To run the three-cup candidate, use the second command. The last command
renders an updated video on Linux with EGL. On macOS omit `MUJOCO_GL=egl`.

```sh
uv run --frozen --with mujoco==3.5.0 python -m stacking.sim_cups
uv run --frozen --with mujoco==3.5.0 python -m stacking.sim_cups --candidate
uv run --frozen --with mujoco==3.5.0 python -m unittest stacking.test_sim_cups
mkdir -p logs
uv run --frozen --with mujoco==3.5.0 python -m stacking.sim_cups --stress > logs/cup-stress.json
MUJOCO_GL=egl uv run --frozen --with mujoco==3.5.0 --with imageio-ffmpeg python -m stacking.sim_replay
```

The first command checks saved poses and exits with code 1 on a failed trial. The
30° layout showed finger interference near the middle stack. The candidate uses
45° spacing, opening 0.30 and equal 16° tool tilt at pickup and release, with a
210 mm reach and tool heights of 25 and 116 mm. The cup centre is modelled 33.5 mm
from the grip point. All changes stay in memory. The replay is written to
`logs/cup-stack-simulation.mp4`. The stress study reports each trial separately
and exits normally even when individual placements fail.

The model checks sampled finger clearance and cup clearance during transport.
It assumes the rim stays clamped, with a downward carry error that grows during
the lift. After release the cups fall and collide under gravity. Mass (5 g), friction
and the effective rim profile are estimates. A pass requires both cups to settle
within 3 mm of their expected heights, within 4 mm of the base cup's centre,
within 5° of upright and below 10 mm/s. The simulated grip, camera check and
assumed spot positions cannot validate real grip force, slip, vision, cables or
full arm collision clearance. The candidate has no hardware execution path.

## How the colour-based runner works

```
survey pose --(wrist JPEG)--> cups.py: colour blob + Hough rim circle -> pixel centres
            --(homography)--> calibrate.py: pixel -> table XY mm (+ rim-height parallax)
planner.py: deterministic sort-and-nest plan, or OpenAI plan from a goal sentence
            (model only sees cup ids/colours/pixels, never outputs coordinates; validated,
             falls back to the deterministic plan)
runner.py:  per step: pick_cup -> place_into -> back to survey -> re-detect -> re-match ids
skills.py:  move above the cup at carry height -> hover -> close-up visual re-centre
            (P-control on pixel error, <= 10 mm/step, <= 6 steps) -> descend to rim ->
            pinch -> lift -> check the camera sees the cup colour in the lower image
tools.py:   register(iface) adds detect_cups / pick_cup / place_into / run_stack_plan
```

Code finds positions; the LLM only chooses order. Every motion is a `robot_skills.Robot`
call (`move_to_pose` previews, `move_to_xyz` previews, `gripper`), each first sent to an
`approve(name, args, preview)` callback (`robot_tools.ask_terminal` = y/N per move).
Speeds default to 0.3 rad/s (0.15 for final descents), never above 0.5. z never below 20 mm.

**Grasp:** pinch the rim from above, one finger inside the cup and one outside, at
`rim_offset_mm` from the cup centre (default 38 mm toward the robot = the near rim),
`grasp_depth_mm` below the rim top.

## Files

| File | What |
| --- | --- |
| `calibrate.py` | homography from 4 ArUco markers; `pixel_to_table`, `parallax_correct`, save/load `calibration.json`; human CLI |
| `cups.py` | `detect_cups`, `nearest_blob` (close-up), `colour_fill` (grasp check), `match_cups` |
| `skills.py` | `DEFAULT_CFG`, `survey`, `pick_cup`, `place_into`, `recentre`, `calibrate_gains` |
| `planner.py` | `deterministic_plan`, `validate_plan`, `llm_plan`, `make_plan` |
| `runner.py` | `run_plan` + human CLI (`--detect-only`, `--gains`, `--dry-run`, `--llm`) |
| `tools.py` | `register(iface)` for `robot_tools.RobotInterface` / `agent.py` |
| `test_offline.py` | synthetic images + a simulated FakeRobot (no robot, no network) |

```sh
.venv/bin/python -m stacking.test_offline        # from the repo root
```

## Settings a human must choose (`stacking/config.json` overrides `skills.DEFAULT_CFG`)

```json
{"cup_height_mm": 95, "nest_step_mm": 12, "rim_offset_mm": [-38, 0], "grasp_depth_mm": 12,
 "z_hover_mm": 60, "z_carry_mm": 240, "place_clearance_mm": 15,
 "gripper_open": 0.7, "gripper_closed": 0.05,
 "centre_px": [160, 140], "place_centre_px": [160, 100], "px_to_mm": [[0, -0.5], [-0.5, 0]],
 "grasp_region": [0.2, 0.6, 0.8, 1.0], "grasp_fill_min": 0.5}
```

- **Cups:** measure the real cup: height (`cup_height_mm`), rim radius (-> `rim_offset_mm`),
  how much each nested cup raises the rim (`nest_step_mm`). Pick cup colours that match
  `vision.COLOURS` (red/orange/yellow/green/blue) and tune those HSV ranges under venue light.
  Keep cups >= 2 cm apart: touching same-colour cups merge into one blob.
- **Heights:** `z_carry_mm` must clear every rim with a cup hanging from the gripper:
  `z_carry >= tallest rim + cup_height - grasp_depth + clearance` (a 5-cup tower needs ~300).
  Check that height is reachable over the whole work area.
- **Gripper:** `gripper_open` must fit the rim wall between the fingers; `gripper_closed`
  should pinch the paper without crushing it.
- **Gains / pixels** (`centre_px`, `place_centre_px`, `px_to_mm`, `grasp_region`): see below.

## Poses to teach (`uv run teach.py`)

- `survey`: camera looking straight down at the cup area from ~35-45 cm, whole area in view,
  no part of the arm in the picture. All detection happens here, so keep it fixed after
  calibrating (re-teaching = re-calibrating).
- Everything else is Cartesian from the config heights (carry / hover / rim). `move_to_xyz`
  does not let us choose the gripper orientation (the server's projection picks it):
  check in the dry run that the fingers point down and the jaw line crosses the rim.

## Calibration (human, at the robot)

1. **Homography.** Print ArUco DICT_4X4_50 markers 0-3 (~3-4 cm), tape them flat near the
   corners of the cup area. Run `uv run python -m stacking.calibrate` (approve the move to
   `survey`). It photographs the markers, then for each marker asks you to put the arm in
   Manual ("Disable in place" in the console), guide the gripper tip onto the marker centre
   and press Enter (it reads `tool_mm`). Use `--typed` to type XY instead. It prints the
   reprojection error per marker: aim for < 3 mm; > 5 mm means a bad reading, redo it.
   `--camera-offset x,y,z` (default 0,0,50 mm) is the camera position relative to the tool
   point at survey; it is used to correct the rim-height parallax (rims are ~95 mm above
   the plane the homography was made on). Residual error is removed by the close-up re-centre.
2. **Detection check:** `uv run python -m stacking.runner --detect-only` -> prints cups and
   writes `stacking/last_survey.jpg` with circles and ids. Each cup must appear exactly once.
3. **Pinch pixel (`centre_px`).** By hand, put the gripper in the exact pinch spot on one
   cup's rim at hover height (rim + `z_hover_mm`), look at the wrist image (console), and
   write down the pixel of the cup centre. Do the same at carry height above a cup for
   `place_centre_px` (it must be above the grasp region, which the held cup covers).
4. **Gains.** `uv run python -m stacking.runner --gains red` hovers over a red cup, nudges
   +8 mm X and +8 mm Y, measures how the cup moves in the image and prints `px_to_mm`.
   Copy it into `config.json`. If re-centring oscillates, scale the matrix down (x0.7).
5. **Grasp check.** Hold a cup in the gripper at carry height, look at the image: the cup
   must fill `grasp_region`; set `grasp_fill_min` a bit below the measured fill and well
   above what an empty gripper sees (a cup on the table below must not count).

## Safe first-test order

1. `test_offline` passes on your laptop.
2. `--detect-only` with cups on the table (survey move only).
3. **Dry run** with no grasp: `uv run python -m stacking.runner --dry-run`. The arm goes
   above each cup at carry height, down to hover (60 mm above the rims), re-centres and goes
   back up; the gripper never moves and it never descends to the rim. Watch the re-centre
   converge (2-3 steps) and the fingers line up with the rim.
4. One real pick and place, at the robot, approving each move, via the agent tools or
   `python -m stacking.runner` with two cups of one colour.
5. Full sort-and-nest with the deterministic plan, then `--llm --goal "..."`.

Keep a hand on STOP. A failed place stops the run with `holding` set: take the cup by hand.

## Integration

Shared files are not edited. To give the OpenAI agent these tools, after creating the
interface in `agent.py`: `from stacking import tools; tools.register(iface)` (it appends
the specs to `robot_tools.TOOLS` and the names to `robot_tools.MOTION`).

## Supervised fixed sequence on the SO-101

`python -m stacking.fixed_stack` checks the saved positions offline. It never
connects unless a human explicitly selects real mode. The fixed order is L into M,
then the nested pair from M into R. No camera or model selects a target.

**Hardware prerequisites**. Have the organiser resolve the stopped jaw and
verify empty jaw travel before attempting any pickup. The assigned operator
must validate the grip on both walls, placement, carry clearance, and the full
swept path separately. A completed jaw command does not prove that a cup is
held. Do not use the old generated poses or copy coordinates from the replay.

The operator must record five measured positions in the unchanged workspace
with the console's Teach feature. Use the organiser's supervised teaching procedure.

| Position | Purpose |
|---|---|
| `carry_L` | Start and lift above the first rim |
| `pinch_L` | First rim pinch |
| `carry_M` | First release and lift of the pair |
| `pinch_pair_M` | Pinch both nested walls at M |
| `carry_R` | Release above the third cup |

Use a single operator and controller. The runner starts with the empty arm
already holding at `carry_L` at the tested opening. After the offline check and
hardware prerequisites, the operator can use the following template with
the assigned arm ID and the two tested jaw fractions.

```sh
python -m stacking.fixed_stack --real --arm "$ARM_ID" --opened "$TESTED_OPEN" --closed "$TESTED_CLOSE"
```

Review each preview and inspect the grip from outside the sweep before approving
a lift or transfer. Keep RUA Stop accessible. A refusal, stale feedback, changed
revision or stopped jaw halts the sequence. The script never enables, retries,
releases on failure or performs automatic recovery. The operator must check
the actual state with the organiser after any interruption.
