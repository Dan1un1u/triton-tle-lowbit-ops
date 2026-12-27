"""Pre-declared retrieval replication; never a source of performance claims.

280..375 = the 96 original prompts; 376..471 = the 96 supplemental prompts.
472..1239 are independent seeds. No changes to templates, positions or scoring.
No actual values or text are saved. All indices are zero based.
"""
import argparse
import hashlib
from pathlib import Path
import random

if __package__:
    from .cases import TOKENIZER
    from .lookup import example,score
    from .unseen32 import sha
else:  # Offline review in this folder, without a model dependency
    from cases import TOKENIZER
    from lookup import example,score
    from unseen32 import sha

SOURCE=Path(__file__).parent
PIN=SOURCE/"retrieval57.txt"
GROUPS=dict(recheck=(280,472),fresh=(472,1240))


def tokenizer():
    from transformers import AutoTokenizer
    model=Path("/models/float")
    assert hashlib.sha256((model/"tokenizer.json").read_bytes()).hexdigest()==TOKENIZER
    return AutoTokenizer.from_pretrained(model,local_files_only=True)


def schedule(group):
    start,stop=GROUPS[group]
    # Preserve all formats in each six-prompt block and rotate the assigned
    # trial order. Each format also sees each order equally over 18 prompts
    # except for the final residual blocks.
    buckets=[[i for i in range(start,stop) if i%3==f] for f in range(3)]
    rng=random.Random(5701227+start)
    for b in buckets:
        rng.shuffle(b)
    out=[]
    for row in range((stop-start)//6):
        for x in range(6):
            out.append(buckets[(row+x)%3].pop())
    assert sorted(out)==list(range(start,stop))
    return out


def verify(ids):
    initial=set((SOURCE/"request_ids.txt").read_text().splitlines())
    extra=set((SOURCE/"extended44.txt").read_text().splitlines())
    assert len(ids)==len(set(ids))==960
    assert set(ids[:96])<=initial and set(ids[96:192])<=extra
    assert not (initial|extra).intersection(ids[192:])
    return {i:v for i,v in enumerate(ids,280)}


def prepare(group):
    token=tokenizer()
    pins=verify(PIN.read_text().splitlines())
    rows=[]
    for seed in schedule(group):
        ids,gold,pos=example(token,seed)
        assert len(ids)==32768 and sha(ids)==pins[seed]
        rows.append(["lookup",ids,gold,pos,seed])
    return token,rows


def details(tok,item,ids):
    seed=item[4]
    s=score(tok,ids,item[2],item[3])
    # For a wrong key, report whether the answer came from a nearby table
    # row. Do not serialize the eight values or model output.
    values=random.Random(81934062+seed).sample(range(100000,1000000),3000)
    reverse={str(v):i for i,v in enumerate(values)}
    pred=s["predicted"]
    offset=[None if j>=len(pred) or pred[j] not in reverse else reverse[pred[j]]-reverse[v]
            for j,v in enumerate(s["gold"])]
    return dict(seed=seed,template=seed%3,band=[p//4096 for p in item[3]],
                hit=s["ordered"],parsed=len(pred),offset=offset,unordered=s["retrieved"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    a=p.parse_args()
    tok=tokenizer()
    pins=[]
    for i in range(280,1240):
        pins.append(sha(example(tok,i)[0]))
        if i%96==87:
            print("pinned",len(pins),flush=True)
    verify(pins)
    with a.out.open("x") as f:
        f.write("\n".join(pins)+"\n")
