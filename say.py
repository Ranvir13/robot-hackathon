"""OpenAI text-to-speech with a mouth-sync hook.

    uv run say.py "Hello judges"            # speak
    uv run say.py --voice ash "Hello"       # different voice

From code:
    from say import speak
    speak("Hello!", on_level=lambda t, level: ...)   # level 0..1 at ~20 Hz

`on_level(t_seconds, level)` is called in step with playback, so it can drive
the gripper as a "mouth" later. `speak_async` is the asyncio version whose hook
may be an async function (e.g. one that sends gripper jobs).

Plays with the first available of: pw-play, paplay, ffplay, aplay.
"""

import argparse
import asyncio
import io
import os
import shutil
import subprocess
import tempfile
import threading
import time
import wave
from collections.abc import Awaitable, Callable

import numpy as np
from openai import OpenAI

TTS_MODEL = os.environ.get("TTS_MODEL", "gpt-4o-mini-tts")
SAMPLE_RATE = 24_000  # OpenAI "pcm" format: 24 kHz, 16-bit, mono
FRAME_HZ = 20

LevelHook = Callable[[float, float], None]


def synthesize(text: str, voice: str = "ash", instructions: str | None = None) -> np.ndarray:
    """Return int16 mono samples at SAMPLE_RATE."""
    kwargs = {"instructions": instructions} if instructions else {}
    with OpenAI().audio.speech.with_streaming_response.create(
        model=TTS_MODEL, voice=voice, input=text, response_format="pcm", **kwargs
    ) as response:
        pcm = response.read()
    return np.frombuffer(pcm, dtype=np.int16)


def envelope(samples: np.ndarray, frame_hz: int = FRAME_HZ) -> np.ndarray:
    """Loudness per frame, normalised to 0..1."""
    hop = SAMPLE_RATE // frame_hz
    n = len(samples) // hop
    if n == 0:
        return np.zeros(0)
    frames = samples[: n * hop].astype(np.float32).reshape(n, hop)
    rms = np.sqrt((frames**2).mean(axis=1))
    peak = np.percentile(rms, 95) or 1.0
    return np.clip(rms / peak, 0.0, 1.0)


def _wav_bytes(samples: np.ndarray) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(samples.tobytes())
    return buf.getvalue()


def _player_cmd(path: str) -> list[str]:
    for cmd in (["pw-play", path], ["paplay", path],
                ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", path],
                ["aplay", "-q", path]):
        if shutil.which(cmd[0]):
            return cmd
    raise RuntimeError("No audio player found (install pipewire-bin, pulseaudio-utils or ffmpeg)")


def play(samples: np.ndarray, on_level: LevelHook | None = None, latency_s: float = 0.05) -> None:
    """Play samples (blocking). Calls on_level(t, level) in sync with the audio."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        f.write(_wav_bytes(samples))
        path = f.name
    try:
        proc = subprocess.Popen(_player_cmd(path))
        if on_level is not None:
            levels = envelope(samples)
            start = time.monotonic() + latency_s
            for i, level in enumerate(levels):
                t = i / FRAME_HZ
                delay = start + t - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                on_level(t, float(level))
            on_level(len(levels) / FRAME_HZ, 0.0)  # close the mouth at the end
        proc.wait()
    finally:
        os.unlink(path)


def speak(text: str, voice: str = "ash", instructions: str | None = None,
          on_level: LevelHook | None = None) -> None:
    play(synthesize(text, voice, instructions), on_level)


async def speak_async(text: str, voice: str = "ash", instructions: str | None = None,
                      on_level: Callable[[float, float], Awaitable[None] | None] | None = None
                      ) -> None:
    """Asyncio version. The hook runs on the event loop (may be async)."""
    samples = await asyncio.to_thread(synthesize, text, voice, instructions)
    if on_level is None:
        await asyncio.to_thread(play, samples)
        return
    loop = asyncio.get_running_loop()

    def bridge(t: float, level: float) -> None:
        result = on_level(t, level)
        if asyncio.iscoroutine(result):
            asyncio.run_coroutine_threadsafe(result, loop)

    def threadsafe(t: float, level: float) -> None:
        loop.call_soon_threadsafe(bridge, t, level)

    await asyncio.to_thread(play, samples, threadsafe)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("text")
    parser.add_argument("--voice", default="ash")
    parser.add_argument("--style", default=None, help="tone instructions, e.g. 'hype sports commentator'")
    parser.add_argument("--meter", action="store_true", help="print a text mouth meter while speaking")
    args = parser.parse_args()
    hook = (lambda t, lv: print(f"{t:5.2f}s {'#' * int(lv * 30)}", flush=True)) if args.meter else None
    speak(args.text, args.voice, args.style, hook)
