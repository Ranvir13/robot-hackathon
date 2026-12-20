"""RUA cloud defaults and short-lived tokens.

`rua auth token` tokens last ~30 min, so long-running programs (the console)
must fetch a new one and reconnect before expiry. Nothing is written to disk.
"""

import json
import os
import shutil
import subprocess
import sys
import time

DEFAULT_API_URL = "https://api.hebbianrobotics.com/"
DEFAULT_ROBOT = "b427f13b-ccc8-451c-8ef2-3902298912d2"  # host11-robot13 (not a secret)

os.environ.setdefault("RUA_API_URL", DEFAULT_API_URL)
os.environ.setdefault("RUA_ROBOT", DEFAULT_ROBOT)


def rua_cli() -> str | None:
    """The native `rua` CLI. Skips the venv's Python `rua` wrapper, which hits the
    same 0.3.0 import bug rua_compat.py patches (it runs in its own process)."""
    venv = os.path.realpath(sys.prefix)
    for d in os.environ.get("PATH", "").split(os.pathsep):
        if d and os.path.realpath(d).startswith(venv):
            continue
        exe = shutil.which("rua", path=d)
        if exe:
            return exe
    return None


def fetch_token() -> tuple[str | None, float]:
    """Return (token, unix expiry). Uses the `rua` CLI login; falls back to $RUA_API_TOKEN."""
    cli = rua_cli()
    if cli:
        err = ""
        for attempt in range(4):
            p = subprocess.run([cli, "auth", "token", "--api-url", os.environ["RUA_API_URL"]],
                               capture_output=True, text=True)
            if p.returncode == 0:
                data = json.loads(p.stdout)
                return data["access_token"], float(data.get("expires_at", time.time() + 600))
            err = (p.stderr or p.stdout).strip()
            time.sleep(1 + attempt)
        raise RuntimeError(f"`rua auth token` failed: {err} (try `rua auth login`)")
    token = os.environ.get("RUA_API_TOKEN")
    return token, time.time() + 600 if token else float("inf")
