"""M65. Replay a real FlagTree TTIR control and remove existing pointer hints independently."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import warnings
from offline import compile_one


def main():
    warnings.filterwarnings("ignore",message="Skipping triton backend.*")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache",type=Path)
    p.add_argument("proof",type=Path)
    p.add_argument("arm")
    p.add_argument("out",type=Path)
    args=p.parse_args()
    proof=json.loads(args.proof.read_bytes())
    assert proof["verified"]
    r={"arm":args.arm,"study":proof["study"],"sha256":sha256(args.proof.read_bytes()).hexdigest(),
       "scope":"offline compilation, no launches","tests":{}}
    for selector in ("gate","down"):
        digest=proof["binaries"][args.arm][selector]["sha256"]
        unique={p.read_bytes():p for p in args.cache.glob("*/*.ttir")
                if p.with_suffix(".hsaco").is_file() and sha256(p.with_suffix(".hsaco").read_bytes()).hexdigest()==digest}
        f,=unique.values()
        tests=r["tests"][selector]={}
        for mode in ("control","range_none","range_x","range_w","range_out"):
            x=tests[mode]=compile_one(f,mode)
            if mode=="control": assert x["match"],"need identical machine code for the control"
            print(selector,mode,x["NumVgprs"],x.get("ScratchSize"),x["count"],flush=True)
    with args.out.open("x") as o:
        json.dump(r,o,allow_nan=False)


if __name__=="__main__":
    main()
