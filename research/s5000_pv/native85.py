"""Probe the locked image directly, with only /models mounted.

Run this on an idle board via replay44.sh native-check. The result is a
compatibility receipt. It never contains task scores or speed measurements.
"""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

HERE=Path(__file__).resolve().parent
LOCK=HERE.parents[1]/"backends/mthreads_s5000/baselines/qwen3-30b-20261206/runtime-lock.json"
OPTIONS = dict(model="/models/int8", tokenizer="/models/float", tensor_parallel_size=1,
    dtype="bfloat16", enforce_eager=False, max_model_len=32896, max_num_batched_tokens=8192,
    max_num_seqs=1, block_size=64, enable_chunked_prefill=True, enable_prefix_caching=False,
    gpu_memory_utilization=.95, num_gpu_blocks_override=515, disable_log_stats=False,
    async_scheduling=True, compilation_config=dict(mode=0, cudagraph_mode="FULL_DECODE_ONLY",
    cudagraph_capture_sizes=[1]), attention_config=dict(backend="FLASH_ATTN"))

# No checkout, third-party overlay, vLLM worker extension, scheduler patches or
# benchmark code imported in this process. Report versions before initialization.
PROBE = """
import json, sys
import vllm, torch, triton
print("PROBE85",json.dumps([vllm.__version__,torch.__version__,triton.__version__]),flush=True)
if __name__=="__main__":
    model=vllm.LLM(**json.loads(sys.argv[1]))
    print("PROBE85_READY",flush=True)
"""
REJECT = ("The quantization method compressed-tensors is not supported for the current GPU. "
          "Minimum capability: 70. Current capability: 31.")


def inspect_failure(text,code):
    if code==0 and "PROBE85_READY" in text:
        return "loaded-needs-full-evaluation"
    if code!=0 and REJECT in text and "PROBE85_READY" not in text:
        return "rejected-at-config"
    raise RuntimeError("Unexpected launch result. Inspect the private log, do not classify as unsupported.")


def main(gpu,dest):
    if not __debug__ or not re.fullmatch("[0-7]",gpu):
        raise ValueError("Select one idle board with Python assertions enabled")
    assert dest.is_dir() and not (dest/"native85.json").exists()
    lock=json.loads(LOCK.read_bytes())
    models=Path(os.environ["FLAGOS_S5000_ROOT"])/"models"
    weights=lock["checkpoints"]["int8"]
    for name,digest in weights["metadata"].items():
        assert hashlib.sha256((models/"int8"/name).read_bytes()).hexdigest()==digest
    image=lock["image"]
    physical=subprocess.check_output(["mthreads-gmi","-i",gpu,"-cf"],text=True)
    match=re.search(r"(?m)^"+gpu+r"\s+MTT S5000\s+\|([a-fA-F0-9:.]+)\s*\|0%\s+0MiB",physical)
    if not match:
        raise RuntimeError("Board busy or unknown")
    env = dict(MTHREADS_VISIBLE_DEVICES=gpu, MUSA_VISIBLE_DEVICES="0",
               MTHREADS_DRIVER_CAPABILITIES="compute,utility", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", VLLM_NO_USAGE_STATS="1", VLLM_HOST_IP="127.0.0.1",
               GLOO_SOCKET_IFNAME="lo",VLLM_WORKER_MULTIPROC_METHOD="spawn")
    cmd=["docker","run","--rm","--pull=never","--runtime=mthreads","--network","none",
         "--ipc","private","--shm-size","8g","--ulimit","core=0:0",
         "--name",f'flagos-s5000-{os.environ["PV_RUN"]}-native85',
         "--mount",f"type=bind,src={models},dst=/models,readonly"]
    for key,value in env.items():
        cmd.extend(["-e",f"{key}={value}"])
    cmd.extend(["--entrypoint","python3",image["id"],"-c",PROBE,json.dumps(OPTIONS)])
    start=datetime.now(timezone.utc).isoformat()
    log=dest/"native85.log"
    with log.open("xb") as stream:
        process=subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT)
    raw=log.read_bytes()
    text=raw.decode(errors="replace")
    status=inspect_failure(text,process.returncode)
    versions=json.loads(next(line[8:] for line in text.splitlines() if line.startswith("PROBE85 ")))
    assert versions[:2]==[image["vllm"],image["torch"]]
    result=dict(started=start,finished=datetime.now(timezone.utc).isoformat(),
                status=status,exit=process.returncode,versions=versions,
                board=gpu,bus=match[1],image=image,checkpoint=weights,
                requested=OPTIONS,completed_requests=0,log_sha256=hashlib.sha256(raw).hexdigest(),
                error=REJECT if status=="rejected-at-config" else None,
                probe_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with (dest/"native85.json").open("x") as file:
        json.dump(result,file,indent=2,allow_nan=False)
    print("Vendor INT8:",status,"completed requests: 0, no quality result")


if __name__=="__main__":
    main(sys.argv[1],Path(sys.argv[2]))
