"""Select a low-cost screen by task, prior shard and page slot, without scores."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]/"baselines/kunlun_p800/qwen3-30b-20261229/independent.json"
SEED="p800-dev48-v1"


def read(p):
    return json.loads(p.read_bytes())


def rank(i):
    return sha256(f"{SEED}/{i}".encode()).digest()


def select():
    domains=read(BASE)["domain_order"]
    assert Counter(domains)==dict(H=192,S=96,L=96)
    parts=[]
    for shard in (1,2):
        ids=read(HERE/f"subset{shard}.json")
        slots=[]
        for pos in range(4):
            pick=[]
            for task in "HSL":
                options=[i for i in ids if i%4==pos and domains[i]==task]
                pick.extend(sorted(options,key=rank)[:2])
            assert len(pick)==6
            slots.append(sorted(pick,key=lambda i:rank(i+384)))
        ordered=[i for quartet in zip(*slots) for i in quartet]
        assert Counter(domains[i] for i in ordered)==dict(H=8,S=8,L=8)
        parts.append(ordered)
    full=parts[0]+parts[1]
    assert len(set(full))==len(full)==48 and all(i%4==j%4 for j,i in enumerate(full))
    return full,parts[0],parts[1]


def ids(slot="aw"):
    full,a,b=select()
    return {"a1":a,"a2":b,"aw":full}[slot]


def check():
    for name,items in zip(("dev48","dev24a","dev24b"),select()):
        assert read(HERE/f"{name}.json")==items


if __name__=="__main__":
    assert __debug__
    check()
    print("48 screening cases, 3 tasks x 4 page slots x 2 shards x 2 cases")
