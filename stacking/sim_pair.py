"""Rehearse the measured two-cup layout in MuJoCo only. No robot commands."""
import json
import numpy as np

from stacking.sim_cups import Setup, Trial, spots

# Estimated rim centres in the arm's frame, mm. No calibrated homography.
LEFT = (236., -106.)
RIGHT = (254., 62.)
START = (32.7, -23.4, -2.3, 85.4, -87.)  # measured at 150 mm
CFG = Setup(45, .30, carry=110, tilt=16, reach=233, match=True, inset=1.5)


def solve(trial, xy, z):
    """Solve tool height and pitch with the fixed jaw just inside the rim."""
    q = trial.solve_pose(z)
    q[0] = np.arctan2(-xy[1], xy[0] - 38.84) + .16

    def measure(joints):
        p, r = trial.arm(joints, CFG.opening)
        centre = p + r[:, 0] * (35 - CFG.inset)
        return np.array([*centre[:2], p[2], np.degrees(np.arccos(-r[2, 2]))])

    target = np.array([*xy, z, CFG.tilt])
    for _ in range(15):
        actual = measure(q)
        if max(abs(actual - target)) < .01:
            break
        jac = np.column_stack([(measure(q + d*1e-5) - actual)*1e5 for d in np.eye(5)[:4]])
        q[:4] += np.linalg.solve(jac, target - actual)
    if (not np.all(abs(measure(q) - target) < .01)
            or not np.all(abs(q) < [1.919, 1.745, 1.69, 1.658, 2.74])):
        raise ValueError('Pair outside nominal model')
    return q


def simulate_pair(frame=None, *, source_error=(0., 0.), target_error=(0., 0.)):
    # M is the receiving cup on the right. Park the third body outside the scene.
    # Delay the first rendered frame until the two cups are in place.
    t = Trial(CFG, (lambda *_: None) if frame else None)
    t.cup('R').qpos[:2] = [.95, .95]
    t.centres.clear()
    for name, xy, err in [('L', LEFT, source_error), ('M', RIGHT, target_error)]:
        t.centres[name] = np.add(xy, err)
        t.cup(name).qpos[:2] = t.centres[name]/1000
        t.poses['above_'+name] = solve(t, xy, CFG.carry)
    t.poses['grip_L'] = solve(t, LEFT, 39)
    t.joints, t.jaw = np.radians(START), .295
    t.arm(t.joints, t.jaw)
    if frame:
        t.frame = frame
        t.draw('Start')
    return t.run([
        ('move_to_pose', 'above_L', .15), ('move_to_pose', 'grip_L', .15),
        ('gripper', spots.CLOSED), ('move_to_pose', 'above_L', .15),
        ('move_to_pose', 'above_M', .15), ('gripper', .30)
    ], sources=('L',))


if __name__ == '__main__':
    result = simulate_pair()
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['ok'] else 1)
