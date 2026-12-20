"""Render the offline matched-angle candidate with MuJoCo. No hardware or camera."""

import cv2
import imageio_ffmpeg
import mujoco as mj
import numpy as np

from stacking.sim_cups import CANDIDATE, simulate
from stacking.sim_scene import ROOT


def replay(path):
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
        if label == "Open" and previous == "R release":
            label = "Final stack"
        if label == "Open" and previous == "Final stack":
            label = previous
        part = "Left" if source == "L" else "Right"
        text = {
            "Start": "Three yellow rims",
            "Open": "Open gripper",
            "above_M": f"{part} cup to centre",
            "Final stack": "Three nested cups",
        }.get(label, label)
        if label == f"above_{source}":
            text = f"Lift {part.lower()} cup" if d.qpos[5] < .12 else f"Approach {part.lower()} cup"
        elif label == f"grip_{source}":
            text = "Lower to rim"
        elif label.endswith("release"):
            text = f"Release {part.lower()} cup  /  slow motion"
        elif label.startswith("Pinch"):
            text = "Close on rim"
        renderer.update_scene(d, camera=cam)
        canvas = np.full((height+96, width, 3), [19, 27, 39], dtype=np.uint8)
        canvas[52:52+height] = renderer.render()
        for pos, msg, colour, scale in (
                ((22, 34), "SIMULATION", (255, 197, 56), .68),
                ((196, 34), text, (247, 249, 251), .68),
                ((770, 33), "SO-101    /    3 cups", (157, 183, 206), .58),
                ((22, height+80), "Matched angles   /   45 deg spacing   /   7 mm assumed sag",
                 (198, 215, 230), .52),
                ((740, height+80), "Grip is assumed", (255, 197, 56), .55)):
            cv2.putText(canvas, msg, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv2.LINE_AA)
        n = 1
        if label != previous and label in ("Start", "Final stack"):
            n = fps if label == "Start" else 2*fps
        for _ in range(n):
            writer.send(canvas)
        previous = label

    try:
        result = simulate(CANDIDATE, draw)
        if not result["ok"]:
            raise RuntimeError(result["issues"])
        print(result)
    finally:
        if renderer is not None:
            renderer.close()
        writer.close()


if __name__ == "__main__":
    replay(ROOT / "logs" / "cup-stack-simulation.mp4")
