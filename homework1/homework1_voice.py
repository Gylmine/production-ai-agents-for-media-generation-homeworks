"""Homework 1: generate 10 voice lines in one Endpoint run, time them, and project the cost.

Put this file in 01-consistent-media-generation-on-serverless-gpus/code/ and run it
from that folder, right after the Kokoro Endpoint turns RUNNING:

    uv run python homework1_voice.py
"""
from __future__ import annotations

import json
import statistics
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

from common import asset_record, calculate_cost, setup_endpoint, wait_ready

VOICE = "bf_isabella"
LINES = [  
    "The Road Goes Ever On",
    "A poem by J.R.R. Tolkien",
    "The road goes ever on and on",
    "Down from the door where it began",
    "Now far ahead the road has gone",
    "And I must follow if I can",
    "Pursuing it with eager feet",
    "Until it joins some larger way",
    "Where many paths and errands meet",
    "And whither then, I cannot say",
]
GPU = "L40S"
PRICE_PER_HOUR = 1.5484  

assert len(LINES) == 10, "The homework asks for exactly 10 assets"


def ask_clock(label: str) -> datetime:
    raw = input(f"{label} (HH:MM:SS, today, your local time): ").strip()
    t = datetime.strptime(raw, "%H:%M:%S").time()
    when = datetime.combine(datetime.now().date(), t)
    if when > datetime.now(): 
        when -= timedelta(days=1)
    return when


def speak(base_url: str, token: str, text: str, voice: str) -> tuple[bytes, float]:
    """POST /v1/audio/speech (OpenAI-style). Returns the MP3 bytes and the seconds it took."""
    body = {"model": "kokoro", "input": text, "voice": voice, "response_format": "mp3"}
    req = urllib.request.Request(
        f"{base_url}/v1/audio/speech",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
        method="POST",
    )
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            audio = resp.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read(500).decode(errors="replace") if exc.fp else ""
        raise RuntimeError(f"HTTP {exc.code} from /v1/audio/speech: {detail}") from exc
    seconds = time.perf_counter() - start
    if len(audio) < 1000:
        raise RuntimeError(f"Suspiciously small audio ({len(audio)} bytes); check the Endpoint logs")
    return audio, seconds


base_url, token = setup_endpoint()
create_time = ask_clock("Time you clicked Create")
running_time = ask_clock("Time the console first showed RUNNING")
startup_s = (running_time - create_time).total_seconds()
assert startup_s >= 0, "RUNNING must be after Create"

print("Waiting for the model to load (502s are normal for a few minutes)...")
models = wait_ready(base_url, token, deadline_s=900)
ready_time = datetime.now()
load_s = max(0.0, (ready_time - running_time).total_seconds())
print(f"Startup {startup_s:.0f} s, model load {load_s:.0f} s")
print("Served models:", [m.get("id") for m in models["data"]])

run_dir = Path("runs") / ("hw1-voice-" + ready_time.strftime("%Y%m%dT%H%M%S"))
run_dir.mkdir(parents=True)

latencies, assets = [], []
for i, text in enumerate(LINES):
    audio, seconds = speak(base_url, token, text, VOICE)
    path = run_dir / f"line-{i:02d}.mp3"
    path.write_bytes(audio)
    latencies.append(round(seconds, 3))
    assets.append({**asset_record(path), "text": text, "voice": VOICE, "latency_s": seconds})
    print(f"[{i + 1}/10] {seconds:.2f} s  {path.name}")

print("\nDONE GENERATING. Stop the Endpoint in the console NOW.\n")

median_s = statistics.median(latencies)
cost = calculate_cost(startup_s, load_s, latencies, PRICE_PER_HOUR, counts=(1, 10, 1000))

metrics = {
    "model": "hexgrad/Kokoro-82M",
    "voice": VOICE,
    "gpu": GPU,
    "mode": "endpoint",
    "price_per_hour_usd": PRICE_PER_HOUR,
    "startup_s": startup_s,
    "load_s": load_s,
    "latency_s": latencies,
    "median_s": median_s,
    "cost": cost,
    "assets": assets,
}
(run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

per = cost["projected_compute_usd_per_asset"]
print(f"Fixed cost F per run     : ${cost['fixed_run_usd']:.4f}")
print(f"Cost per asset c         : ${cost['marginal_compute_usd']:.6f}")
print(f"Q6 median seconds/asset  : {median_s:.2f}")
print(f"Cost per asset at N=1    : ${per['1']:.4f}")
print(f"Cost per asset at N=10   : ${per['10']:.4f}")
print(f"Q7 cost per asset N=1000 : ${per['1000']:.6f}")
print(f"Saved lines and metrics to {run_dir.resolve()}")
