# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["livekit==1.4.0", "av==19.1.0", "numpy>=2,<3"]
# ///
"""uv run record_iphone.py [--seconds 30]. Video only, no robot session."""
import argparse
import asyncio
import json
import logging
import os
from datetime import datetime
from fractions import Fraction
from pathlib import Path
import signal
import subprocess
import time

import av
from livekit import rtc
import numpy as np

API = "https://api.hebbianrobotics.com/"
ROBOT = "b427f13b-ccc8-451c-8ef2-3902298912d2"
OUT = Path(__file__).resolve().parent / "recordings"


def viewer():
    cli = Path.home() / ".local/bin/rua"
    cmd = [str(cli) if cli.exists() else "rua", "auth", "token", "--api-url", API]
    token = json.loads(subprocess.check_output(cmd))["access_token"]
    # Pass the secret on stdin, never on the command line.
    response = subprocess.check_output(
        ["curl", "-q", "-fsS", "--max-time", "15", "-H", "@-",
         "-H", "X-Rua-Client-Version: 0.3.0",
         f"{API}v1/robots/{ROBOT}/media/access-token"],
        input=f"Authorization: Bearer {token}\n".encode())
    return json.loads(response)


async def video_track(room, camera):
    requested = None
    while True:
        participant = room.remote_participants.get(camera)
        if participant:
            for pub in participant.track_publications.values():
                if pub.kind != rtc.TrackKind.KIND_VIDEO:
                    continue
                if pub.track:
                    return pub.track
                if pub.sid != requested:
                    pub.set_subscribed(True)
                    requested = pub.sid
        await asyncio.sleep(0.1)


def pixels(event):
    frame = event.frame
    rgb = np.frombuffer(frame.data, dtype=np.uint8).reshape(frame.height, frame.width, 3)
    return np.ascontiguousarray(np.rot90(rgb, -int(event.rotation)))


async def capture(stream, seconds, stop):
    OUT.mkdir(mode=0o700, exist_ok=True)
    path = OUT / datetime.now().strftime("iphone_%Y%m%d_%H%M%S_%f.mp4")
    try:
        event = await asyncio.wait_for(anext(stream), 12)
    except (TimeoutError, StopAsyncIteration):
        raise SystemExit("No video frames. Keep the iPhone unlocked and streaming.")
    if stop.is_set():
        return
    image = pixels(event)
    h, w = image.shape[:2]
    start = time.monotonic()
    count = 0
    clock = Fraction(1, 90000)
    print(f"Recording {w}x{h} to {path}\nPress Ctrl+C to finish.", flush=True)
    with av.open(str(path), "w", options={"movflags": "+faststart"}) as output:
        video = output.add_stream("libx264", rate=30)
        codec = video.codec_context
        codec.width, codec.height = w - w % 2, h - h % 2
        codec.pix_fmt = "yuv420p"
        codec.time_base = clock
        codec.options = {"preset": "veryfast", "crf": "20", "tune": "zerolatency"}
        last = -1
        try:
            while not stop.is_set():
                frame = av.VideoFrame.from_ndarray(image, format="rgb24")
                frame.pts = max(last + 1, round((time.monotonic() - start) / clock)) if count else 0
                frame.time_base = clock
                last = frame.pts
                output.mux(video.encode(frame))
                count += 1
                remaining = seconds - (time.monotonic() - start) if seconds else 10
                if remaining <= 0:
                    break
                try:
                    event = await asyncio.wait_for(anext(stream), min(10, remaining))
                except (TimeoutError, StopAsyncIteration):
                    if not seconds or time.monotonic() - start < seconds - 0.1:
                        print("Video feed interrupted. Saving received frames.")
                    break
                image = pixels(event)
                if image.shape[:2] != (h, w):
                    if abs(image.shape[1]/image.shape[0] - w/h) > 0.05:
                        print("Phone orientation changed. Restart to record the new orientation.")
                        break
                    image = av.VideoFrame.from_ndarray(image, format="rgb24").reformat(
                        width=w, height=h).to_ndarray(format="rgb24")
        finally:
            output.mux(video.encode(None))
    print(f"Saved {count} frames to {path}")


async def main(args):
    stop = asyncio.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        asyncio.get_running_loop().add_signal_handler(sig, stop.set)
    access = viewer()
    room = rtc.Room()
    await room.connect(access["server_url"], access["token"],
                       options=rtc.RoomOptions(auto_subscribe=False, connect_timeout=15))
    try:
        try:
            track = await asyncio.wait_for(video_track(room, args.camera), 12)
        except TimeoutError:
            raise SystemExit(f"No video track for {args.camera}. Check the phone stream.")
        stream = rtc.VideoStream(track, capacity=2, format=rtc.VideoBufferType.RGB24)
        try:
            await capture(stream, args.seconds, stop)
        finally:
            await stream.aclose()
    finally:
        await room.disconnect()


if __name__ == "__main__":
    # Native WebRTC diagnostics can contain private connection details.
    logging.getLogger("livekit").addFilter(lambda record: "libwebrtc" not in record.getMessage())
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, help="Stop after this many seconds")
    parser.add_argument("--camera", default="iphone_overhead_13")
    args = parser.parse_args()
    if args.seconds is not None and args.seconds <= 0:
        parser.error("--seconds must be positive")
    asyncio.run(main(args))
