"""Read-only robot check. Does NOT connect a session, enable, or move anything.

Prints the arm name, mode, measured joints, tool pose and camera names,
then saves one wrist-camera JPEG to ./snapshots/.
"""

import asyncio
import math
import os
import time
from pathlib import Path

import rua_auth
import rua_compat  # noqa: F401  (must precede hebbian_rua; see file)
from hebbian_rua import RuaClient
from hebbian_rua.client.environment import load_environment

JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
SNAPSHOT_DIR = Path(__file__).parent / "snapshots"


async def main() -> None:
    load_environment()
    async with RuaClient(bearer_token=rua_auth.fetch_token()[0]) as server:
        state = await server.state()
        for arm in state.arms:
            print(f"arm:   {arm.arm}")
            print(f"mode:  {arm.mode}")
            if arm.fault:
                print(f"fault: {arm.fault}")
            if arm.measured_joints:
                for name, rad in zip(JOINT_NAMES, arm.measured_joints):
                    print(f"  {name:14s} {rad:+.3f} rad  {math.degrees(rad):+7.1f} deg")
            if arm.tool is not None:
                x, y, z = arm.tool.position
                print(f"tool:  x={x*1000:.0f} y={y*1000:.0f} z={z*1000:.0f} mm")
            print(f"gripper_opening: {arm.gripper_opening}")

        cameras = await server.camera_names()
        print(f"cameras: {cameras}")

        wrist = next((c for c in cameras if "wrist" in c), None)
        if wrist is None:
            print("No wrist camera found; skipping snapshot.")
            return
        frame = await server.camera_jpeg(wrist)
        SNAPSHOT_DIR.mkdir(exist_ok=True)
        path = SNAPSHOT_DIR / f"{wrist}_{time.strftime('%H%M%S')}.jpg"
        path.write_bytes(frame.jpeg)
        print(f"saved {len(frame.jpeg)} bytes from {wrist!r} -> {path}")


if __name__ == "__main__":
    asyncio.run(main())
