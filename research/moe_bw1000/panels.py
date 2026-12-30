"""Reserve new question-disjoint evaluation sets without reading any model prediction.

Use exactly the handoff prompt builder and grading script. The original SQuAD
passage pool has been exhausted. Select other questions and disclose passage reuse.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
import types

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"bw1000_pv"))
import unseen as u


def reserve(a,series):
    from transformers import AutoTokenizer
    from tokenizers import Tokenizer
    assert __debug__ and series in (3,4,5)
    base,fresh=u.load_builders(a.source)
    primary=json.loads((a.cases/"source.json").read_bytes())
    assert sha256(json.dumps(primary,sort_keys=True).encode()).hexdigest()==u.PRIMARY
    assert u.digest(a.tokenizer/"tokenizer.json")==fresh.TOKENIZER
    prior=[u.verify(a.old1),u.verify(a.old2)]
    assert [u.digest(x/"panel.json") for x in (a.old1,a.old2)]==[u.SEAL,u.SEAL2]
    for earlier in range(3,series):
        folder=a.out/("panel"+str(earlier))
        assert u.digest(folder/"panel.json")=={3:u.SEAL3,4:u.SEAL4}[earlier]
        prior.append(u.verify(folder))
    start=13000+(series-3)*96
    meta=dict(protocol=f"bw-moe-reserve-v{series}",parent=u.PRIMARY,builders=u.BUILDERS,
              source=base.PINS,lookup=u.LOOKUP,tokenizer=fresh.TOKENIZER,lookup_seeds=[start,start+96],
              earlier=[u.SEAL,u.SEAL2],excluded_qa_per_domain=1024,squad_secondary=96,
              inputs={},identities={},files={})
    if series==5:
        meta["earlier"].extend([u.SEAL3,u.SEAL4])
    panels=[[] for _ in range(6)]
    def add(i,item,identity,group):
        h=u.token_hash(item[1])
        assert h not in primary["inputs"] and h not in meta["inputs"]
        assert identity not in meta["identities"]
        assert all(h not in v["inputs"] and identity not in v["identities"] for v in prior)
        meta["inputs"][h]=item[0]
        meta["identities"][identity]=[h,group]
        panels[i].append(item)
    raw=Tokenizer.from_file(str(a.tokenizer/"tokenizer.json"))
    for domain,n in (("squad",16),("hotpot",32)):
        path=a.source/(domain+".json")
        assert u.digest(path)==base.PINS[domain]
        doc=json.loads(path.read_bytes())
        texts,pool=getattr(base,domain)(doc)
        if domain=="squad":
            items=u.squad_supplement(doc,pool,base,fresh,count=12+(series-2)*96)
            chosen=items[-96:]
            assert len({x[3][0] for x in chosen})==96
            old=pool+items[:-96]
        else:
            items=u.questions(pool,domain,series*192,base,fresh)
            chosen=items[-192:]
            old=sum(list(fresh.select(pool,domain)[:2]),[])+items[:-192]
        for key in (lambda x:x[0],lambda x:fresh.normalize(x[1])):
            ids=set(map(key,chosen))
            assert len(ids)==6*n and ids.isdisjoint(map(key,old))
        random.Random(29100+series).shuffle(chosen)
        for j,x in enumerate(fresh.encode_all(raw,domain,texts,chosen)):
            assert u.token_hash(x["input"])==x["request_sha256"]
            add(j//n,[domain,x["input"],x["answer"]],x["id"],x["length_bin"][:16])
        print(series,domain,len(chosen),"disjoint questions",flush=True)
    tok=AutoTokenizer.from_pretrained(str(a.tokenizer),local_files_only=True)
    template=(a.cases/"stage_lookup.py").read_bytes()
    assert sha256(template).hexdigest()==u.LOOKUP
    bound=b"if not 0 <= i < 376:"
    assert template.count(bound)==1
    mod=types.ModuleType("lookup_holdout")
    data=template.replace(bound,f"if not {start} <= i < {start+96}:".encode())
    exec(compile(data,"lookup_holdout","exec"),mod.__dict__)
    for j in range(96):
        seed=start+j
        uid=base.key("lookup",seed)
        add(j//16,["lookup",*mod.example(tok,seed)],uid,uid[:16])
    dest=a.out/f"panel{series}"
    dest.mkdir(mode=0o700,exist_ok=False)
    for i,rows in enumerate(panels):
        assert len(rows)==64
        random.Random(5693+i).shuffle(rows)
        name=f"shard{i}.json"
        (dest/name).write_bytes(json.dumps(rows,separators=(",",":")).encode())
        meta["files"][name]=u.digest(dest/name)
    assert len(meta["inputs"])==len(meta["identities"])==384
    manifest=dest/"panel.json"
    manifest.write_text(json.dumps(meta,indent=2,sort_keys=True)+"\n")
    print("seal",series,u.digest(manifest),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("source","cases","tokenizer","old1","old2","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--series",nargs="+",type=int,choices=(3,4,5),default=[3,4])
    a=p.parse_args()
    for series in a.series: reserve(a,series)
