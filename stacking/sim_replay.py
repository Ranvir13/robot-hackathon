"""Render the offline matched-angle candidate with MuJoCo. No hardware or camera."""

import cv2
import imageio_ffmpeg
import mujoco as mj
import numpy as np

from stacking.sim_cups import CANDIDATE, simulate
from stacking.sim_scene import ROOT


def replay(path, *, pair=False, nested=False):
    path.parent.mkdir(exist_ok=True, parents=True)
    width, height, fps = 960, 544, 15
    writer = imageio_ffmpeg.write_frames(
        str(path), (width, height + 96), fps=fps, codec="libx264", quality=8,
        macro_block_size=1, output_params=["-movflags", "+faststart"])
    writer.send(None)
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:] = (.15, .024, .118)
    cam.distance, cam.azimuth, cam.elevation = .68, 177, -21
    renderer, source, previous = None, None, None

    def draw(m, d, label):
        nonlocal renderer, source, previous
        if renderer is None:
            renderer = mj.Renderer(m, height=height, width=width)
        if label in ("above_L", "above_R", "grip_L", "grip_R"):
            source = label[-1]
        last_release = "M release" if nested else "L release" if pair else "R release"
        if label == "Open" and previous == last_release:
            label = "Final stack"
        if label == "Open" and previous == "Final stack":
            label = previous
        part = "Left" if source == "L" else "Right"
        text = {
            "Start": "Two yellow rims" if pair else "Three yellow rims",
            "Open": "Open gripper",
            "above_M": "Carry to right cup" if pair else f"{part} cup to centre",
            "Final stack": "Two nested cups" if pair else "Three nested cups",
        }.get(label, label)
        if label == f"above_{source}":
            text = f"Lift {part.lower()} cup" if d.qpos[5] < .12 else f"Approach {part.lower()} cup"
        elif label == f"grip_{source}":
            text = "Lower to rim"
        elif label.endswith("release"):
            text = f"Release {part.lower()} cup  /  slow motion"
        elif label.startswith("Pinch"):
            text = "Close on rim"
        if nested:
            if label == "grip_M":
                source = "M"
            text = {
                "above_M": ("Lift both cups" if source == "M" else
                            "Carry first cup to centre" if d.qpos[5] < .12 else "Approach nested pair"),
                "L release": "Nest first cup into second  /  slow motion",
                "Open": "Two nested cups",
                "grip_M": "Lower to nested pair",
                "Pinch M": "Pinch both cup walls",
                "above_R": "Carry both cups to the third",
                "M release": "Nest pair into third cup  /  slow motion",
            }.get(label, text)
        renderer.update_scene(d, camera=cam)
        canvas = np.full((height+96, width, 3), [19, 27, 39], dtype=np.uint8)
        canvas[52:52+height] = renderer.render()
        for pos, msg, colour, scale in (
                ((22, 34), "SIMULATION", (255, 197, 56), .68),
                ((196, 34), text, (247, 249, 251), .68),
                ((770, 33), f"SO-101    /    {2 if pair else 3} cups", (157, 183, 206), .58),
                ((22, height+80), ("50 mm cups   /   70 mm rims   /   7 mm assumed sag" if pair else
                                   "Matched angles   /   45 deg spacing   /   7 mm assumed sag"),
                 (198, 215, 230), .52),
                ((740, height+80), "Pair grip assumed" if nested else "Grip is assumed", (255, 197, 56), .55)):
            cv2.putText(canvas, msg, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv2.LINE_AA)
        n = 1
        if label != previous and label in ("Start", "Final stack"):
            n = fps if label == "Start" else 2*fps
        for _ in range(n):
            writer.send(canvas)
        previous = label

    try:
        if nested:
            from stacking.sim_cups import simulate_nested_transfer
            result = simulate_nested_transfer(draw)
        elif pair:
            from stacking.sim_pair import simulate_pair
            result = simulate_pair(draw)
        else:
            result = simulate(CANDIDATE, draw)
        if not result["ok"]:
            raise RuntimeError(result["issues"])
        print(result)
    finally:
        if renderer is not None:
            renderer.close()
        writer.close()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--pair", action="store_true", help="use the two taped squares")
    modes.add_argument("--nested", action="store_true", help="nest L into M, then carry both into R")
    args = parser.parse_args()
    name = "nested-transfer.mp4" if args.nested else "pair-simulation.mp4" if args.pair else "cup-stack-simulation.mp4"
    replay(ROOT / "logs" / name, pair=args.pair, nested=args.nested)
