"""Nested short contexts, preserving every source paragraph and question.

Keep the T150 panel and its scorer. Subsample distractors without seeing
answer text. For a shorter table, keep all eight retrieval bands occupied.
No prompts, questions, documents, gold answers or tokens are exported.
"""
import hashlib
import json
from pathlib import Path
from random import Random
import struct

CONTEXTS=(8192,16384,24576,32768)
MANIFEST="f31fb37af48c505bb51f086097686d5f8476fac662d4acad3acd209939ae67c8"
TOKENIZER="aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"


def digest(b):
    return hashlib.sha256(b).hexdigest()


def read(p,pin):
    data=p.read_bytes()
    assert digest(data)==pin
    return json.loads(data)


def ids_hash(ids):
    return digest(struct.pack(f"<{len(ids)}I",*ids))


def shorten(row,vocab,n):
    """Preserve original passage order and prompt bytes. Never crop a source."""
    assert n in CONTEXTS
    ids=row["input"]
    assert len(ids)==row["tokens"]==32768
    assert ids_hash(ids)==row["request_sha256"]
    boundaries,question,colon=vocab
    # Inputs are encoded strings of title, LF, body, LF LF. A final
    # distractor may be clipped. The original suffix starts with a separate
    # LF LF and Question:. Inspect both the metadata and token boundaries.
    boundaries=[i+1 for i,x in enumerate(ids) if x in boundaries]
    start=boundaries[0]
    stop=boundaries[-1]-1
    assert start==33 and ids[stop+1:stop+3]==[question,colon]
    points=boundaries[:row["docs"]+1]
    assert len(boundaries) in [row["docs"]+2,row["docs"]+3]
    if len(boundaries)==row["docs"]+3:
        assert boundaries[-2]==stop
    assert points[-1]<=stop
    required=set(row["starts"])
    assert len(required)==row["difficulty"] and required<=set(points[:-1])
    assert len(required) in ((1,) if row["domain"]=="squad" else (3,5,10))
    docs=dict(zip(points[:-1],points[1:]))
    first=ids[:start]
    suffix=ids[stop:]
    # Assign a deterministic random priority per document. This keeps all
    # already-chosen distractors when context grows. Partial filler at the end.
    order=sorted(set(docs)-required)
    Random("P800-prefix-20261227/"+row["id"]).shuffle(order)
    kept=set(required)
    left=n-len(first)-len(suffix)-sum(docs[a]-a for a in kept)
    assert left>=0
    tail=ids[points[-1]:stop]
    for a in order:
        size=docs[a]-a
        if size>left:
            tail=ids[a:a+left]
            break
        kept.add(a)
        left-=size
    tail=tail[:left]
    assert len(tail)==left
    seq=list(first)
    lengths=[]
    for a in sorted(kept):
        pos=len(seq)
        seq.extend(ids[a:docs[a]])
        if a in required:
            assert seq[pos:]==ids[a:docs[a]]
            lengths.append(len(seq)-pos)
    seq.extend(tail)
    seq.extend(suffix)
    assert len(seq)==n and len(lengths)==len(required)
    assert seq[:start]==first and seq[-len(suffix):]==suffix
    if n==32768:
        assert seq==ids
    return seq,len(required),sum(lengths)


def panel(root,tokenizer,size):
    assert size in (48,96,192,240,384)
    vocab=read(tokenizer,TOKENIZER)["model"]["vocab"]
    spec=({x for k,x in vocab.items() if k.endswith("\u010a\u010a")},vocab["Question"],vocab[":"])
    folder=root/"fresh1"/"inputs"
    m=read(folder/"manifest.json",MANIFEST)
    assert m["tokenizer_sha256"]==TOKENIZER
    tasks=[]
    for domain,blocks,count in [("hotpot",[8,9,10],size//2),("squad",[0,1],size//4)]:
        allrows=[]
        for index in blocks:
            s=m["batches"][index]
            assert Path(s["file"]).name==s["file"]
            allrows.extend(read(folder/s["file"],s["sha256"]))
        # One deterministic permutation within each of the six original
        # shards; stratify without inspecting answers or past model outputs.
        # Only 16 of the SQuAD rows per shard belong to the T150 cohort.
        width=32 if domain=="hotpot" else 16
        allrows=allrows[:6*width]
        assert len(allrows)==6*width
        for group in range(6):
            a=group*width
            items=sorted(allrows[a:a+width],key=lambda r:digest(("prefix."+r["id"]).encode()))
            for row in items[:count//6]:
                assert row["domain"]==domain
                tasks.append((domain,row))
    for i in range(280,280+size//4):
        tasks.append(("lookup",i))
    assert len(tasks)==size
    Random(357901).shuffle(tasks)
    return tasks,spec


def cases(root,model,size,previous):
    from transformers import AutoTokenizer
    from stage_lookup import example
    tasks,spec=panel(root,model/"tokenizer.json",size)
    tok=AutoTokenizer.from_pretrained(str(model),local_files_only=True)
    seen=set()
    for i,(domain,row) in enumerate(tasks):
        group=[]
        for n in CONTEXTS:
            if domain=="lookup":
                seq,gold,pos=example(tok,row,n)
                item=[domain,seq,gold,pos]
                count,size_=8,0
            else:
                seq,count,size_=shorten(row,spec,n)
                item=[domain,seq,row["answer"]]
            identity=ids_hash(seq)
            assert identity not in seen and (identity in previous)==(n==32768),(i,domain,n)
            seen.add(identity)
            group.append((item,identity,count,size_))
        pair=group[-1][1]
        # Paired order alternates the lengths, compensating for drift.
        for shift in (0,1,3,2):
            yield tok,i,pair,*group[(i+shift)%4]
