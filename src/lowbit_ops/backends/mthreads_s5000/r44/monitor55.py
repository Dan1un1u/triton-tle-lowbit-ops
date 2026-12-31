"""Read-only board telemetry confined to one diagnostic launch."""
import datetime
import json
import os
from pathlib import Path
import subprocess


def observe(name,card,command,repo,env):
    dest=Path(os.environ["PV_SCRATCH"])/(name+"-monitor")
    stamp=datetime.datetime.now().astimezone().utcoffset().total_seconds()
    stream=["stdbuf","-oL","mthreads-gmi","-i",str(card),"-mm",
            "GpuId,Temp,Power,Freq,SlowdownCnt,TotalSlowdownTimeMs,Time","-l","120"]
    with dest.with_suffix(".csv").open("x") as f:
        proc=subprocess.Popen(stream,stdout=f)
        try:
            result=subprocess.run(command,cwd=repo,env=env)
            if proc.poll() is not None:
                raise RuntimeError("telemetry interrupted")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    with dest.with_suffix(".json").open("x") as f:
        json.dump(dict(utc_offset_seconds=stamp,loop_ms=120,gpu=str(card)),f)
    return result.returncode
