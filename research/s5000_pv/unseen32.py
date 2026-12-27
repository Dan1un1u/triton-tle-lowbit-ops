"""Separate from the 384 stage inputs. Never used for candidate selection."""
import hashlib
import json
from pathlib import Path
import random
import struct


def generate(tok, folder):
    from .cases import MANIFEST
    from .lookup import example
    source=Path(folder)/"fresh1/inputs"
    data=(source/"manifest.json").read_bytes()
    assert hashlib.sha256(data).hexdigest()==MANIFEST
    want=json.loads(data)["batches"][1]
    data=(source/"block01.json").read_bytes()
    assert hashlib.sha256(data).hexdigest()==want["sha256"]
    records=json.loads(data)[32:]
    assert len(records)==32
    items=[]
    for r in records:
        assert r["domain"]=="squad" and r["answer"]
        assert sha(r["input"])==r["request_sha256"]
        items.append(["squad",r["input"],r["answer"]])
    # Preserve the old generator and mix of 3 formats. No new QA prompt
    # construction, no change to the primary set or performance distribution.
    items.extend(["lookup", *example(tok,i)] for i in range(376,472))
    random.Random(261227).shuffle(items)
    past=Path(__file__).with_name("request_ids.txt").read_text().splitlines()
    ids=[sha(x[1]) for x in items]
    assert len(set(past+ids))==512
    return items,ids


def sha(prompt):
    return hashlib.sha256(struct.pack("<32768I",*prompt)).hexdigest()


def reserve(tok,folder,first,count):
    assert 0<=first<128 and 1<=count<=128-first
    items,ids=generate(tok,folder)
    assert ids==Path(__file__).with_name("unseen32.txt").read_text().splitlines()
    return items[first:first+count]


if __name__=="__main__":
    from .cases import TOKENIZER
    from transformers import AutoTokenizer
    model=Path("/models/float")
    assert hashlib.sha256((model/"tokenizer.json").read_bytes()).hexdigest()==TOKENIZER
    tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
    _,ids=generate(tok,Path("/tasks"))
    print("\n".join(ids))
