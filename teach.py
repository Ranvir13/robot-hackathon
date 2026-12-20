"""Teach joint poses by hand. READ ONLY: never enables or moves the arm.

1. In the RUA viewer, put the arm in Manual mode / "Disable in place".
2. Run:  uv run teach.py
3. Move the arm by hand, type a name, press Enter -> joints saved to poses.json.
   Empty name = just print the current joints. 'q' to quit.

The gripper opening at teach time is stored too, but move_to_pose ignores it
unless you ask for it.
"""

import asyncio
import json
import math
import os
from pathlib import Path

import rua_auth
import rua_compat  # noqa: F401  (must precede hebbian_rua; see file)
from hebbian_rua import RuaClient
from hebbian_rua.client.environment import load_environment

POSES_FILE = Path(__file__).parent / "poses.json"


def load_poses() -> dict:
    return json.loads(POSES_FILE.read_text()) if POSES_FILE.exists() else {}


async def main() -> None:
    load_environment()
    poses = load_poses()
    print(f"{len(poses)} poses in {POSES_FILE.name}: {', '.join(poses) or '-'}")
    async with RuaClient(bearer_token=rua_auth.fetch_token()[0]) as server:
        arm_name = await server.resolve_arm_name()
        arm = server.arm(arm_name)
        while True:
            name = (await asyncio.to_thread(input, "pose name (Enter=show, q=quit) > ")).strip()
            if name == "q":
                break
            st = await arm.state()
            if not st.measured_joints:
                print(f"no joint feedback (mode={st.mode})")
                continue
            joints = list(st.measured_joints)
            degs = " ".join(f"{math.degrees(j):+6.1f}" for j in joints)
            print(f"  mode={st.mode} joints(deg)=[{degs}] gripper={st.gripper_opening}")
            if not name:
                continue
            if name in poses:
                ok = await asyncio.to_thread(input, f"  '{name}' exists, overwrite? [y/N] ")
                if ok.strip().lower() != "y":
                    continue
            poses[name] = {
                "joints": joints,
                "gripper": st.gripper_opening,
                "tool_position": list(st.tool.position) if st.tool else None,
            }
            POSES_FILE.write_text(json.dumps(poses, indent=2))
            print(f"  saved '{name}'")


if __name__ == "__main__":
    asyncio.run(main())
