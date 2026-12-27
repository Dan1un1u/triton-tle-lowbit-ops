"""Read-only, optional board telemetry for the life of a single experiment."""

from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import threading
import time

QUERY = "index,memory.used,utilization.gpu,clocks.sm,clocks.mem,temperature.gpu,gpu.power.draw,board.power.draw,temperature.slowdown"


def read(devices):
    got = subprocess.check_output(
        [
            "ixsmi",
            "--query-gpu=" + QUERY,
            "--format=csv,noheader,nounits",
            "-i",
            devices,
        ],
        text=True,
        timeout=4,
    )
    observations = {}
    for line in got.strip().splitlines():
        values = line.strip().split(",")
        if len(values) != len(QUERY.split(",")):
            continue
        if values[0].strip() in devices.split(","):
            observations[values[0].strip()] = {
                k: float(v) for k, v in zip(QUERY.split(",")[1:], values[1:])
            }
    if set(observations) != set(devices.split(",")):
        raise ValueError("missing selected device")
    return observations


def sample(done, devices, job, interval, rows):
    log = job.parent.parent / job.name / "requests.json"
    start = time.monotonic()
    while not done.is_set():
        record = {"elapsed": round(time.monotonic() - start, 3)}
        try:
            record["devices"] = read(devices)
            if log.exists():
                data = json.loads(log.read_bytes())
                record["warmup"] = len(data["warmup"])
                record["completed"] = len(data["samples"])
        except (OSError, subprocess.SubprocessError, KeyError, ValueError) as exc:
            record["error"] = type(exc).__name__
        rows.append(record)
        if done.wait(interval):
            break


@contextmanager
def telemetry(job, devices, interval):
    if not interval:
        yield
        return
    assert interval >= 4
    done = threading.Event()
    records = []
    thread = threading.Thread(
        target=sample, args=(done, devices, Path(job), interval, records)
    )
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()
        (job / "telemetry.json").write_text(json.dumps(records))
