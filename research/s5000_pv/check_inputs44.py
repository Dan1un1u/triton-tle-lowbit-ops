"""Check the authorized task pack using only Python. Never print any prompt."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

from cases import MANIFEST,TOKENIZER
from retrieval57 import PIN,verify


def check(folder):
    source=folder/"fresh1/inputs"
    raw=(source/"manifest.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest()==MANIFEST
    info=json.loads(raw)
    assert info["tokenizer_sha256"]==TOKENIZER
    root=Path(__file__).parent
    first=set((root/"request_ids.txt").read_text().splitlines())
    extra=set((root/"extended44.txt").read_text().splitlines())
    tables=set(verify(PIN.read_text().splitlines()).values())
    assert len(first)==384 and len(extra)==832 and not first.intersection(extra)
    assert len(tables.intersection(first))==len(tables.intersection(extra))==96
    seen=set()
    prompts=set()
    for i in range(16):
        name=f"block{i:02d}.json"
        part=info["batches"][i]
        buf=(source/name).read_bytes()
        assert part["file"]==name and hashlib.sha256(buf).hexdigest()==part["sha256"],name
        b=json.loads(buf)
        assert len(b)==64
        for row in b:
            domain=row["domain"]
            assert row["answer"] and domain==("squad" if i<8 else "hotpot")
            key=(domain,row["id"])
            assert key not in seen
            seen.add(key)
            assert len(row["input"])==32768
            sig=hashlib.sha256(struct.pack("<32768I",*row["input"])).hexdigest()
            assert sig==row["request_sha256"] and sig not in prompts
            prompts.add(sig)
    assert prompts==(first|extra)-tables and not tables.intersection(prompts)
    return dict(manifest=MANIFEST,tokenizer=TOKENIZER,shards=16,unique_qa_ids=len(seen),
                unique_qa_inputs=len(prompts),lookup_primary=96,lookup_additional=96,
                lookup_replication=len(tables-first-extra))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path,help="Directory containing fresh1/inputs")
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    if not __debug__:
        raise RuntimeError("requires Python assertions")
    result=check(args.root)
    print(result)
    if args.out:
        with args.out.open("x") as f:
            json.dump(result,f,indent=2)
            f.write("\n")
