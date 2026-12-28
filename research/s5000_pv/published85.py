"""Probe a second vendor build from the same published tag, without moving the tag.

The original manifest stays authoritative for the four performance engines.
Reuse the direct vLLM probe from native85 with a model-only mount. If the host
driver library lacks the specific symbol, an optional, *separate* diagnostic
can bind the official userspace library from the pinned image. Never install a
driver or modify the host. Neither probe produces task scores.
"""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from alerts85 import write_new
import native85 as probe
from proof_chain import sha

REPO="registry.mthreads.com/mcconline/vllm-openai"
DIGEST=REPO+"@sha256:0498b1e0d387fcb241861efb47f113e24cb90cd3ded3696d57b0838d45510c84"
IMAGE_ID="sha256:971084d5bc03c50b90f616664d9714a4e564fa433f5c9270567016836523a9a6"


def image_check(spec):
    text=subprocess.check_output(["docker","image","inspect",spec["digest"],"--format",
        "{{.Id}} {{.Created}} {{json .RepoDigests}}"],text=True)
    ident,date,digests=text.strip().split(" ",2)
    if ident!=spec["id"] or spec["digest"] not in json.loads(digests):
        raise RuntimeError("The locally cached image does not match the selected manifest")
    return date


MISSING="libmublas.so.1: undefined symbol: muThreadExchangeStreamCaptureMode"
DRIVER_FILE="/usr/lib/x86_64-linux-gnu/libmusa.so.5.2.0"
DRIVER_DIGEST="e88434d9f12f4223ac6c967c612c54d65e212b615723400997c19ff7e8608fa8"
SRC="/vllm-workspace/third_party/vllm/vllm/"
CT=SRC+"model_executor/layers/quantization/compressed_tensors/"


def inspect_files(image):
    # No accelerator, repository or weights in this container.
    names=[SRC+"config/vllm.py",CT+"compressed_tensors.py",
           CT+"schemes/compressed_tensors_w8a8_int8.py","/usr/local/musa/lib/libmublas.so.1"]
    out=subprocess.check_output(["docker","run","--rm","--runtime=runc","--pull=never",
        "--network=none","--read-only","--cap-drop=ALL","--entrypoint","sha256sum",
        image["id"],*names],text=True)
    lines=[r.split() for r in out.splitlines()]
    assert [name for _,name in lines]==names
    return {Path(name).name:digest for digest,name in lines}


def driver_copy(baseline,folder):
    path=folder/"libmusa.so.1"
    with path.open("xb") as f:
        subprocess.run(["docker","run","--rm","--runtime=runc","--pull=never",
            "--network=none","--read-only","--cap-drop=ALL","--entrypoint","cat",
            baseline["id"],DRIVER_FILE],stdout=f,check=True)
    assert sha(path)==DRIVER_DIGEST
    return path


def classify(text,rc):
    if rc!=0 and MISSING in text and "PROBE85_READY" not in text and probe.REJECT not in text:
        return "blocked-at-import",MISSING
    status=probe.inspect_failure(text,rc)
    return status,probe.REJECT if status=="rejected-at-config" else None


def main(gpu,dest,diagnose=False):
    if not __debug__ or not re.fullmatch("[0-7]",gpu) or not dest.is_dir():
        raise ValueError("Choose an idle S5000 and existing private scratch")
    run=os.environ["PV_RUN"]
    if not re.fullmatch("[a-z0-9][a-z0-9-]{1,22}",run):
        raise ValueError("PV_RUN must identify a private run")
    case="driver85" if diagnose else "published85"
    result=dest/(case+".json")
    log=dest/(case+".log")
    if result.exists() or log.exists():
        raise FileExistsError("Keep earlier evidence and use an empty scratch")
    if diagnose:
        direct=json.loads((dest/"published85.json").read_bytes())
        assert direct["status"]=="blocked-at-import" and direct["error"]==MISSING
        assert direct["board"]==gpu and direct["image"]["id"]==IMAGE_ID
    shared=json.loads(probe.LOCK.read_bytes())
    baseline=shared["image"]
    assert baseline["tag"].startswith(REPO+":") and baseline["digest"]!=DIGEST
    other=dict(baseline,digest=DIGEST,id=IMAGE_ID)
    dates={k:image_check(v) for k,v in (("pinned",baseline),("alternate",other))}
    sources={k:inspect_files(v) for k,v in (("pinned",baseline),("alternate",other))}
    models=Path(os.environ["FLAGOS_S5000_ROOT"])/"models"
    weights=shared["checkpoints"]["int8"]
    for name,digest in weights["metadata"].items():
        assert sha(models/"int8"/name)==digest
    env=dict(MTHREADS_VISIBLE_DEVICES=gpu,MUSA_VISIBLE_DEVICES="0",
             MTHREADS_DRIVER_CAPABILITIES="compute,utility",HF_HUB_OFFLINE="1",
             TRANSFORMERS_OFFLINE="1",VLLM_NO_USAGE_STATS="1",VLLM_HOST_IP="127.0.0.1",
             GLOO_SOCKET_IFNAME="lo",VLLM_WORKER_MULTIPROC_METHOD="spawn")
    cmd=["docker","run","--rm","--pull=never","--runtime=mthreads","--network","none",
         "--ipc","private","--shm-size","8g","--ulimit","core=0:0",
         "--name",f"flagos-s5000-{run}-{case}",
         "--mount",f"type=bind,src={models},dst=/models,readonly"]
    with TemporaryDirectory(dir=dest) as tmp:
        if diagnose:
            driver=driver_copy(baseline,Path(tmp))
            # muBLAS links the SONAME, torch_musa also opens the unversioned
            # filename at device init. Point both at the very same read-only file.
            for lib in ("libmusa.so.1","libmusa.so"):
                cmd.extend(["--mount",f"type=bind,src={driver},dst=/probe85/{lib},readonly"])
            env["LD_LIBRARY_PATH"]="/probe85:/usr/local/mtshmem/lib:/usr/local/musa/lib:/usr/local/musa/mudnn/lib:/usr/local/lib"
        for key,value in env.items():
            cmd.extend(["-e",f"{key}={value}"])
        cmd.extend(["--entrypoint","python3",IMAGE_ID,"-c",probe.PROBE,json.dumps(probe.OPTIONS)])
        state=subprocess.check_output(["mthreads-gmi","-i",gpu,"-cf"],text=True)
        match=re.search(r"(?m)^"+gpu+r"\s+MTT S5000\s+\|([a-fA-F0-9:.]+)\s*\|0%\s+0MiB",state)
        if not match:
            raise RuntimeError("Board busy or unknown")
        if diagnose:
            assert direct["bus"]==match[1]
        start=datetime.now(timezone.utc).isoformat()
        with log.open("xb") as f:
            rc=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT).returncode
    text=log.read_text(errors="replace")
    status,error=classify(text,rc)
    versions=[json.loads(l[8:]) for l in text.splitlines() if l.startswith("PROBE85 ")]
    if status!="blocked-at-import":
        assert len(versions)==1
    for spec in (baseline,other):
        image_check(spec)
    write_new(result,dict(pinned=baseline,created=dates,image=other,files=sources,
        diagnostic=diagnose,extra_userspace_lib=DRIVER_DIGEST if diagnose else None,
        started=start,finished=datetime.now(timezone.utc).isoformat(),
        status=status,exit=rc,error=error,versions=versions[0] if versions else None,
        board=gpu,bus=match[1],checkpoint=weights,requested=probe.OPTIONS,completed_requests=0,
        log_sha256=sha(log),probe_sha256=sha(Path(probe.__file__)),wrapper_sha256=sha(Path(__file__))))
    print(case,status,"no speed or quality result")


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("gpu")
    p.add_argument("dest",type=Path)
    p.add_argument("--compare-driver",action="store_true")
    a=p.parse_args()
    main(a.gpu,a.dest,a.compare_driver)
