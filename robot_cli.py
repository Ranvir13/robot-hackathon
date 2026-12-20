"""Call any robot tool from the terminal. Motion tools ask y/N first.

    uv run robot_cli.py                       # list tools
    uv run robot_cli.py get_state
    uv run robot_cli.py look detector=aruco
    uv run robot_cli.py move_to_pose name=home speed=0.25
    uv run robot_cli.py gripper opening=0.8
"""

import asyncio
import json
import sys

from robot_skills import Robot
import robot_tools
from agent import register_tracks
from robot_tools import RobotInterface
from fake_robot import FakeRobot


def parse(pairs: list[str]) -> dict:
    out = {}
    for p in pairs:
        k, _, v = p.partition("=")
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


async def main() -> None:
    if len(sys.argv) < 2:
        register_tracks(RobotInterface(FakeRobot()))  # only to list the specs
        for s in robot_tools.SPECS:
            args = " ".join(f"{k}=…" for k in s["parameters"]["properties"])
            print(f"  {s['name']:14s} {args:28s} {s['description'][:70]}")
        return
    async with Robot() as robot:
        iface = RobotInterface(robot)
        register_tracks(iface)
        result = await iface.execute(sys.argv[1], parse(sys.argv[2:]))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
