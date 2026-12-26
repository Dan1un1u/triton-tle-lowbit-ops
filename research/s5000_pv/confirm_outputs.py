"""Supplement the projected replay with output digests, without exporting inputs."""
from pathlib import Path
import argparse
import hashlib
import json
import torch


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("saved",type=Path)
    p.add_argument("timing",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    doc=json.loads(a.timing.read_bytes())
    assert doc["measurements"][0]["from_projection"]["writer_bit_exact"]
    proofs={v["variant"]:v for v in (doc["proof"],doc["guard"])}
    results={}
    for ref in sorted(a.saved.rglob("*.32heads.json")):
        r=json.loads(ref.read_bytes())
        proof=proofs[r["name"]]
        arr=torch.load(ref.with_name(r["name"]+".pt"),weights_only=True,map_location="cpu")
        assert arr.shape==(8192,32,128) and arr.dtype==torch.bfloat16
        assert arr.numel()==r["elements"] and torch.isfinite(arr).all()
        assert r["context"]==32768 and r["layer"]==47 and 0<=r["pytorch_l2"]<0.01
        digest=hashlib.sha256(arr.contiguous().view(torch.uint8).numpy()).hexdigest()
        assert digest==r["output_sha256"]
        results[ref.relative_to(a.saved).as_posix()]=dict(
            ref_sha256=hashlib.sha256(ref.read_bytes()).hexdigest(),output_sha256=digest,
            hashes=[item["candidate.so"] for item in proof["builds"]])
    assert len(results)==3
    stamp=dict(timing_sha256=hashlib.sha256(a.timing.read_bytes()).hexdigest(),refs=results)
    a.out.write_bytes((json.dumps(stamp,indent=2)+"\n").encode())
