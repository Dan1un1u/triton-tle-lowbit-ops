"""Freeze an input-only panel. Keep the answer key and scorer outside the model."""
import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path
import shutil


def write(dest, data):
    with dest.open("xb") as stream:
        buf = json.dumps(data, separators=(",", ":")).encode()
        stream.write(buf)
    return sha256(buf).hexdigest()


def build(a):
    sys.path.insert(0, str(a.fusion))
    import campaign
    import tasks
    from native import verify
    from workload import FOLLOWUP
    start, size = a.start, a.per_task
    assert size >= 1 and start >= 0 and size+start <= 216
    a.root.mkdir()
    raw = {}
    seen = set()
    for label, (kind, _, counts, first) in campaign.SETS.items():
        rows = raw[label] = []
        for block, n in enumerate(counts, first):
            for row in tasks.select(a.assets, [(kind, block, 0, n)]):
                meta = row["meta"]
                if kind == "fresh":
                    assert meta["domain"] == label
                h = meta["input_token_sha256"]
                assert h not in seen and row["target"] and len(row["ids"]) == 32768
                seen.add(h)
                rows.append((label,h,row["ids"],meta["kind"],row["target"]))
        rows.sort(key=lambda v:v[1])
    assert len(seen) == 1627
    def select(start, size):
        return [group[i] for i in range(start,start+size) for group in raw.values()]

    original = [r[:3] for r in select(16,64)]
    assert sha256(json.dumps(original,separators=(",",":")).encode()).hexdigest()==FOLLOWUP["forward"]
    chosen = select(start,size)
    for kind in ("short", "long", "lookup"):
        src = a.assets / "native1" / kind
        verify(src, kind)
        shutil.copyfile(src/"paired_tasks.py", a.root/f"score_{kind}.py")
    inputs = write(a.root/"questions.json", [r[:3] for r in chosen])
    answer = write(a.root/"key.json",{r[1]:[r[0],r[3],r[4]] for r in chosen})
    write(a.root/"panel.json",dict(questions=inputs, key=answer, tokenizer=tasks.TOKENIZER,
         start=start, per_task=size, total=len(chosen), historical=FOLLOWUP["forward"],
         domains=list(raw), population={k:len(v) for k,v in raw.items()}))
    print("PANEL",len(chosen),inputs, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets",type=Path)
    p.add_argument("fusion",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--start",type=int,default=16)
    p.add_argument("--per-task",type=int,default=96)
    build(p.parse_args())
