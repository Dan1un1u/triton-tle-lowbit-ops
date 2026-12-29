"""Split 384 diagnostic prompts by task and physical slot, without reading scores."""
import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path


def split(tasks):
    assert set(tasks)==set(range(384)) and Counter(tasks.values())==dict(hotpot=192,squad=96,lookup=96)
    cells=defaultdict(list)
    def key(i):
        return hashlib.sha256(f"p800-stable-20261229/{i}".encode()).digest()
    for i in sorted(tasks,key=key):
        cells[(tasks[i],i%4)].append(i)
    # Half the odd cells are rounded up. Both totals and slots are exact.
    odd=sorted(k for k,v in cells.items() if len(v)%2)
    for bits in range(1 << len(odd)):
        picked=[]
        for k,ids in cells.items():
            n=len(ids)//2 + (k in odd and bool((bits>>odd.index(k))&1))
            picked.extend(ids[:n])
        if Counter(tasks[i] for i in picked)!=dict(hotpot=96,squad=48,lookup=48):
            continue
        if Counter(i%4 for i in picked)!=dict.fromkeys(range(4),48):
            continue
        def arrange(group):
            slots=[sorted((i for i in group if i%4==j),key=key) for j in range(4)]
            assert all(len(s)==48 for s in slots)
            return [i for batch in zip(*slots) for i in batch]
        return arrange(picked),arrange(set(tasks)-set(picked))
    raise ValueError("Incompatible allocation")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("requests",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    with a.requests.open(encoding="utf-8",newline="") as f:
        tasks={int(row["case"]):row["task"] for row in csv.DictReader(f) if row["phase"]=="main"}
    for j,indices in enumerate(split(tasks),1):
        assert all(k % 4 == i % 4 for k,i in enumerate(indices))
        (a.out/f"subset{j}.json").write_bytes((json.dumps(indices)+"\n").encode("utf-8"))
