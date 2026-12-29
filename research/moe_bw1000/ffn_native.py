"""Compile in a private replay folder, then require the very same ELF for vLLM."""
import ctypes as ct
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import subprocess
import time

import torch


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=None)
def library(name):
    host=Path(name+".so")
    source=Path(name+".hip")
    plan=json.loads(Path("ffn-plan.json").read_bytes())
    assert sha(source)==plan["overlay"][source.name]
    if plan["task"]=="lab":
        assert not host.exists()
        t=time.perf_counter()
        subprocess.run(["bash","build.sh",str(source)],check=True)
        elapsed=time.perf_counter()-t
        Path(name+"-build.json").write_text(json.dumps(dict(source=sha(source),binary=sha(host),
              seconds_with_isa=elapsed,isa=sha(Path(name+".s")),size=host.stat().st_size))+"\n")
    else:
        assert plan["proof"]["libraries"][name]==sha(host)
    return ct.CDLL(str(host.resolve())),sha(host)


@lru_cache(maxsize=1)
def bucket_call():
    lib,digest=library("ffn_route")
    fn=lib.ffn_bucket
    fn.restype=ct.c_int
    fn.argtypes=[ct.c_void_p]*9+[ct.c_int]
    return fn,digest


def bucket(ids,maps):
    assert ids.shape==(8192,8) and ids.is_cuda
    ids=ids.to(torch.int32).contiguous()
    fn,_=bucket_call()
    with torch.cuda.device(ids.device):
        arena=ids.new_empty((81920,))
        meta=ids.new_empty((3,128))
        counts,ends,tile_ends=meta.unbind()
        assert maps in (0,1,2,3)
        owner=ids.new_empty((1279 if maps==3 else 639,))
        order=ids.new_empty((65536,),dtype=torch.int64)
        inverse=ids.new_empty((65536,))
        data=ids,arena,counts,ends,tile_ends,owner,order,inverse
        rc=fn(torch.cuda.current_stream().cuda_stream,*(z.data_ptr() for z in data),int(maps))
        if rc: raise RuntimeError(f"bucket launch error {rc}")
        return (order,counts,inverse,ends,tile_ends,owner) if maps else (order,counts,inverse)
