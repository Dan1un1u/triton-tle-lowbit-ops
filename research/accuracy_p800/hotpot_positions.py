"""Locate the two complete HotpotQA support documents in the actual 32K input.

Run only in the offline evaluation container. Emit anonymous categories,
not question titles, answers, token strings or source identifiers.
"""
import argparse
from collections import Counter
from pathlib import Path
import struct
import sys

from transformers import AutoTokenizer
from components import MODEL
from export import load, dump

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"benchmarks/kunlun_p800/evaluation"))
from holdout_prepare import PINS, TOKENIZER, digest, fingerprint
from scoring import canonical


def groups(panel,qa,model):
    assert digest(model/"tokenizer.json")==TOKENIZER
    manifest=load(panel/"manifest.json")
    assert digest(qa/"hotpot.json")==manifest["data"]["hotpot"]==PINS["hotpot"]
    assert digest(panel/"questions.jsonl")==manifest["file_sha256"]
    questions={q["_id"]:q for q in load(qa/"hotpot.json")}
    tok=AutoTokenizer.from_pretrained(str(model),local_files_only=True).backend_tokenizer
    records={}
    with (panel/"questions.jsonl").open(encoding="utf8") as f:
        import json
        for i,(meta,line) in enumerate(zip(manifest["cases"],f,strict=True)):
            if meta[0]!="hotpot":
                continue
            domain,ids,answers,_=json.loads(line)
            raw=questions[meta[1]]
            assert domain=="hotpot" and len(ids)==32768 and meta[2]==fingerprint(ids)
            assert answers==[raw["answer"]] and raw["type"] in ("bridge","comparison")
            blob=struct.pack("<32768I",*ids)
            titles={name for name,_ in raw["supporting_facts"]}
            chunks=[]
            for name,parts in raw["context"]:
                if name not in titles:
                    continue
                paragraph=name+"\n"+"".join(parts).strip()+"\n\n"
                words=tok.encode(paragraph,add_special_tokens=False).ids
                needle=struct.pack(f"<{len(words)}I",*words)
                p=blob.find(needle)
                assert p>=0 and p%4==0 and blob.count(needle)==1
                midpoint=p//4+len(words)//2
                chunks.append(midpoint//8192)
            assert len(titles)==len(chunks)==2
            chunks.sort()
            category=("early" if chunks[1]<2 else "late" if chunks[0]>=2 else "split")
            records[i]=dict(kind=raw["type"],form="binary" if canonical(answers[0]) in ("yes","no") else "span",
                            halves=category,chunks=chunks,input_sha256=meta[2])
    assert len(records) in (192,240)
    return records


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("destination","models","panel","assets"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    data=groups(a.panel,a.assets,a.models/MODEL)
    assert not a.destination.exists()
    dump(a.destination,data)
    for k in ("kind","form","halves"):
        print(k,dict(Counter(r[k] for r in data.values())))
