"""Offline three-cup rehearsal. The spot skill drives FakeRobot. Never connects.

The arm and grasp are kinematic. After release, MuJoCo simulates the free cups
and table. A separate sampled check flags fingers passing through nearby cups.
"""
import argparse
import asyncio
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import json
import math
from unittest.mock import AsyncMock, patch

import mujoco as mj
import numpy as np

from fake_robot import FakeRobot
from robot_tools import RobotInterface
from stacking import spots
from stacking.sim_scene import BASE, HEIGHT, ROOT, SPOTS, STEP, TOP, scene, urdf_path


@dataclass(frozen=True)
class Setup:
    spread: float = 0    # zero preserves the saved shoulder pans
    opening: float = spots.OPEN
    sag: float = 7       # assumed downward carry error, mm
    offset: float = 0    # M cup centre adjustment in +X, mm
    error: float = 0     # independent placement jitter per axis, mm
    seed: int = 0
    carry: float = 0     # 0 uses the saved poses, otherwise solve in simulation only
    tilt: float = 16
    reach: float = 205
    match: bool = False  # match gripper angles at pickup and release
    inset: float = 0     # reduce distance from cup centre to tool, mm


async def trace(cfg):
    """Record the actual spot routine without the network, audio or sleeps."""
    class Recorder(FakeRobot):
        def _log(self, *call):
            self.calls.append(call)
            self.revision += 1

    fake = Recorder()
    await fake.enable()
    fake.calls.clear()
    iface = RobotInterface(fake, approve=AsyncMock(return_value=True))
    spots.register(iface)
    iface.tool_check_grasp = AsyncMock(return_value={"holding": True, "detail": "assumed grip"})
    with patch.object(spots, "OPEN", cfg.opening), patch.object(spots.asyncio, "sleep", AsyncMock()):
        result = await iface.execute("stack_spots", {"target": "M"})
    if result.get("moves") != ["L->M", "R->M"] or iface.approve.await_count != len(fake.calls):
        raise RuntimeError(f"Unexpected spot plan or approval count: {result}")
    return fake.calls


@lru_cache
def finger_meshes():
    folder = urdf_path().parent / 'soft-gripper-camera'
    meshes = {}
    for link, finger in [('gripper_link', 'fixed'), ('moving_jaw_so101_v1_link', 'moving')]:
        records = np.fromfile(folder / (finger+'_finger.stl'), offset=84,
                              dtype=[('n', '<3f'), ('v', '<9f'), ('flags', '<u2')])
        vertices = np.unique(records['v'].reshape(-1, 3), axis=0)
        meshes[link] = vertices.astype(float) * 1000
    return meshes


def transform(body):
    return body.xpos.copy()*1000, body.xmat.copy().reshape(3, 3)


def rot(r):
    q = np.empty(4)
    mj.mju_mat2Quat(q, np.ascontiguousarray(r).ravel())
    return q


@lru_cache
def model(visuals):
    return scene(visuals)


class Trial:
    def __init__(self, cfg, frame=None):
        if cfg.match and not cfg.carry:
            raise ValueError("A matched pickup needs a carry height")
        if not spots.CLOSED < cfg.opening <= 1 or cfg.sag < 0 or cfg.error < 0:
            raise ValueError("Invalid opening, sag or placement error")
        self.cfg, self.frame = cfg, frame
        self.m = model(frame is not None)
        self.d = mj.MjData(self.m)
        self.poses = {k: np.array(v['joints']) for k, v in
                      json.loads((ROOT/'poses.json').read_text()).items() if k.startswith(('above_', 'grip_'))}
        if cfg.carry:
            candidate = self.solve_pose(cfg.carry)
            for spot in SPOTS:
                self.poses['above_'+spot] = candidate.copy()
            if cfg.match:
                grip = self.solve_pose(25)
                for spot in SPOTS:
                    self.poses['grip_'+spot] = grip.copy()
        if cfg.carry and not cfg.spread:
            raise ValueError("Specify the angular spread when solving new poses")
        if cfg.spread:
            for kind in ('grip', 'above'):
                for side, sign in [('L', 1), ('R', -1)]:
                    self.poses[f'{kind}_{side}'][0] = self.poses[kind+'_M'][0] + sign*math.radians(cfg.spread)
        self.issues, self.drops, self.centres = set(), [], {}
        self.held = None
        self.passenger = None  # nested inner cup travelling with its outer cup
        self.destination = 'M'
        self.lowest = math.inf
        self.inner_margin = math.inf
        self.released = ['M']
        rng = np.random.default_rng(cfg.seed)
        for s in SPOTS:
            p, r = self.arm(self.poses['grip_'+s], cfg.opening)
            # Fixed finger inside, moving finger outside (as in the tape test).
            xy = (p + (TOP-cfg.inset)*r[:, 0])[:2] + rng.uniform(-cfg.error, cfg.error, 2)
            if s == 'M':
                xy[0] += cfg.offset
            self.centres[s] = xy.copy()
            self.cup(s).qpos[:3] = np.r_[xy, 0]/1000
        self.joints, self.jaw = self.poses['above_M'], cfg.opening
        self.arm(self.joints, self.jaw)
        self.draw('Start')

    def solve_pose(self, height):
        """Local forward-kinematic search. No pose is written to the arm or disk."""
        def xza(q):
            p, r = self.arm(q, self.cfg.opening)
            return np.array([p[0], p[2], math.degrees(math.atan2(r[0, 2], -r[2, 2]))])

        q = self.poses['above_M'].copy()
        target = np.array([self.cfg.reach, height, self.cfg.tilt])
        for _ in range(12):
            here = xza(q)
            if max(abs(here-target)) < .001:
                break
            jac = np.column_stack([(xza(q+row*1e-5)-here)*1e5 for row in np.eye(5)[1:4]])
            q[1:4] += np.linalg.solve(jac, target-here)
        if max(abs(xza(q)-target)) > .01 or np.any(abs(q[1:4]) > [1.74533, 1.69, 1.65806]):
            raise ValueError("Carry candidate outside nominal SO-101 model")
        return q

    def arm(self, joints, opening):
        self.d.qpos[:5] = joints
        self.d.qpos[5] = 1.5*opening
        mj.mj_kinematics(self.m, self.d)
        return transform(self.d.body('gripper_frame_link'))

    def cup(self, spot):
        return self.d.joint('cup_'+spot)

    def draw(self, label):
        if self.frame:
            mj.mj_forward(self.m, self.d)
            self.frame(self.m, self.d, label)

    def check_fingers(self, src):
        # Unloaded mesh samples in each cup's frame. The fixed finger
        # should enter the source and stay clear of its inner surface.
        for link, vertices in finger_meshes().items():
            p, r = transform(self.d.body(link))
            points = vertices @ r.T + p
            self.lowest = min(self.lowest, points[:, 2].min())
            for s in SPOTS:
                if s == self.held:
                    continue
                c, axes = transform(self.d.body(s))
                q = (points - c) @ axes
                q = q[(q[:, 2] >= -1) & (q[:, 2] <= HEIGHT+1)]
                if not len(q):
                    continue
                radius = BASE + (TOP-BASE)*q[:, 2]/HEIGHT
                thickness = np.where(q[:, 2] > HEIGHT-5, STEP*(TOP-BASE)/HEIGHT, .55)
                diff = np.hypot(q[:, 0], q[:, 1]) - radius
                if s == src or s == self.passenger:
                    if link == 'gripper_link':
                        margin = float((-diff-thickness).min())
                        self.inner_margin = min(self.inner_margin, margin)
                        if margin < 0:
                            self.issues.add(f'{src} pickup: fixed finger clips the source rim')
                    continue
                # 1 mm sampling allowance around neighbouring walls.
                if np.any((diff >= -thickness-1) & (diff <= 1)):
                    finger = 'fixed' if link == 'gripper_link' else 'moving'
                    self.issues.add(f'{src} pickup: {finger} finger overlaps {s} cup')

    def follow(self, p, r):
        # Rigid attachment at the sampled grip. Sag is ramped in with lift.
        origin, rotation, cup_pos = self.attachment
        delta = r @ rotation.T
        centre = p + delta @ (cup_pos-origin)
        centre[2] -= self.cfg.sag * np.clip((p[2]-origin[2])/78, 0, 1)
        self.cup(self.held).qpos[:] = np.r_[centre/1000, rot(delta)]
        if self.passenger:
            offset, axes = self.nested_transform
            self.cup(self.passenger).qpos[:] = np.r_[(centre + delta @ offset)/1000,
                                                    rot(delta @ axes)]
        # Conservative lowest edge vs highest stationary rim during transfer.
        tilt = math.sqrt(max(0, 1-delta[2, 2]**2))
        low = centre[2] - BASE*tilt
        for other in SPOTS:
            if other == self.held or other == self.passenger:
                continue
            base, axes = transform(self.d.body(other))
            top = base + axes[:, 2]*HEIGHT
            if np.linalg.norm(centre[:2]-top[:2]) <= TOP+BASE+1:
                high = top[2] + TOP*np.linalg.norm(axes[2, :2])
                self.clearance = min(self.clearance, low-high)

    def path(self, end, jaw, src, label, speed):
        n = max(1, math.ceil(max(abs(end-self.joints).max(), abs(self.jaw-jaw)*1.5)
                             / math.radians(1)))
        seconds = max(abs(end-self.joints).max(), abs(self.jaw-jaw)*1.5)/speed
        stride = max(1, round(n/max(1, seconds*12)))
        for i in range(1, n+1):
            u = i/n
            p, r = self.arm(self.joints*(1-u)+end*u, self.jaw*(1-u)+jaw*u)
            if p[2] < 78:
                self.check_fingers(src)
            if self.held:
                self.follow(p, r)
            if i == n or i % stride == 0:
                self.draw(label)
        self.joints, self.jaw = end, jaw

    def release(self):
        src, self.held = self.held, None
        delta = (self.cup(src).qpos[:2]-self.cup(self.destination).qpos[:2])*1000
        if self.clearance <= 0:
            self.issues.add(f'{src} transfer: insufficient rim clearance')
        # Free fall and contact settling. Arm links are visual only, and do
        # not impart an artificial centering force or guide the cup down.
        self.d.qvel[:] = 0
        for i in range(36):
            self.d.qpos[:5] = self.joints
            self.d.qpos[5] = 1.5*min(self.cfg.opening, self.jaw + .5*(i+1)/50/1.5)
            self.d.qvel[:6] = 0
            mj.mj_step(self.m, self.d, nstep=40)
            if i % 2 == 0:
                self.draw(f'{src} release')
        mj.mj_kinematics(self.m, self.d)
        self.released.append(src)
        if self.passenger:
            self.released.append(self.passenger)
            self.passenger = None
        for level, s in enumerate(self.released):
            c, axes = transform(self.d.body(s))
            base = self.cup(self.destination).qpos[:3]*1000
            if (abs(c[2] - level*STEP) > 3 or np.linalg.norm(c[:2]-base[:2]) > 4
                    or axes[2, 2] < math.cos(math.radians(5))
                    or np.linalg.norm(self.cup(s).qvel[:3]) > .01):
                self.issues.add(f'{src} release: {s} did not settle in stack')
        self.drops.append(dict(source=src, clearance_mm=round(float(self.clearance), 2),
                               offset_mm=round(float(np.linalg.norm(delta)), 2),
                               height_mm=round(float(self.cup(self.released[-1]).qpos[2]*1000+HEIGHT), 2)))
        self.jaw = min(self.cfg.opening, self.jaw + .24)

    def run(self, calls, *, sources=('L', 'R')):
        src = None
        for action, param, *speeds in calls:
            if action == 'move_to_pose':
                if param.startswith('grip_'):
                    src = param[-1]
                self.path(self.poses[param], self.jaw, src, param, speeds[0])
            elif action == 'gripper':
                if param == spots.CLOSED:
                    self.path(self.joints, param, src, f'Pinch {src}', .5)
                    p, r = transform(self.d.body('gripper_frame_link'))
                    cup = self.cup(src).qpos[:3].copy()*1000
                    if abs(np.linalg.norm(cup[:2]-p[:2])-TOP) > 5 or not 20 <= p[2] < HEIGHT-5:
                        self.issues.add(f'{src}: outside assumed grip window')
                    self.held, self.attachment, self.clearance = src, (p, r, cup), math.inf
                    if self.passenger:
                        inner, axes = transform(self.d.body(self.passenger))
                        self.nested_transform = (inner - cup, axes)
                else:
                    if self.held:
                        self.release()
                    self.path(self.joints, param, src, 'Open', .5)
            else:
                raise ValueError(action)
        if self.lowest < 10:
            self.issues.add('Fingertip below 10 mm table guard')
        if self.held or tuple(drop["source"] for drop in self.drops) != sources:
            self.issues.add('Incomplete plan')
        return dict(ok=not self.issues, issues=sorted(self.issues), drops=self.drops,
                    lowest_finger_mm=round(float(self.lowest), 1),
                    inner_margin_mm=round(self.inner_margin, 2),
                    centres_mm={s: c.round(1).tolist() for s, c in self.centres.items()})


def simulate(cfg, frame=None):
    return Trial(cfg, frame).run(asyncio.run(trace(cfg)))


def simulate_nested_transfer(frame=None, cfg=None):
    """Offline only. Pinch both walls for transfer two, assuming no slip."""
    t = Trial(cfg or CANDIDATE, frame)

    def transfer(src, dst):
        return [('move_to_pose', 'above_'+src, .25),
                ('move_to_pose', 'grip_'+src, .20), ('gripper', spots.CLOSED),
                ('move_to_pose', 'above_'+src, .20),
                ('move_to_pose', 'above_'+dst, .25), ('gripper', t.cfg.opening)]

    first = t.run(transfer('L', 'M'), sources=('L',))
    if not first['ok']:
        return first
    t.destination, t.released, t.passenger = 'R', ['R'], 'L'
    result = t.run(transfer('M', 'R'), sources=('L', 'M'))
    result['order_bottom_to_top'] = t.released.copy()
    result['assumptions'] = 'Rigid grip during transport, both walls held on second pick'
    return result


CANDIDATE = Setup(spread=45, opening=.30, carry=116, tilt=16, reach=210, match=True, inset=1.5)


def stress_set():
    """Repeat each layout at three assumed sags, then try unseen placements."""
    for error in (0, 1, 2, 3):
        for sag in (4, 7, 10):
            for seed in range(10 if error else 1):
                yield replace(CANDIDATE, sag=sag, error=error, seed=seed)
    for i in range(60):
        yield replace(CANDIDATE, sag=4+3*(i % 3), error=2, seed=100+i)


def check(cfg):
    return dict(config=asdict(cfg), **simulate(cfg))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--candidate', action='store_true', help='use the matched-angle candidate')
    ap.add_argument('--stress', action='store_true', help='run the fixed candidate sensitivity study')
    for field in Setup.__dataclass_fields__.values():
        if field.type is bool:
            ap.add_argument('--'+field.name, action='store_true', default=None)
        else:
            ap.add_argument('--'+field.name, type=field.type)
    args = vars(ap.parse_args())
    base = CANDIDATE if args.pop('candidate') else Setup()
    stress = args.pop('stress')
    overrides = {k: v for k, v in args.items() if v is not None}
    if stress:
        if overrides:
            ap.error("--stress uses fixed settings")
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(4) as pool:
            results = list(pool.map(check, stress_set()))
        print(json.dumps(results, indent=2))
        return
    result = check(replace(base, **overrides))
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['ok'] else 1)


if __name__ == '__main__':
    main()
