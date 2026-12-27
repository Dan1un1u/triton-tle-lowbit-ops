"""Compare the contents of private captures; never export the tensors."""
import json
import sys
from pathlib import Path
import torch

torch.set_num_threads(3)


def compare(first, second):
    files=[]
    for a in sorted(first.glob("prefill-kv*.pt")):
        b=second/a.name
        assert b.is_file()
        left,right=[torch.load(x,weights_only=True,map_location="cpu") for x in (a,b)]
        assert left.keys()==right.keys()
        changed={}
        for name,x in left.items():
            y=right[name]
            if isinstance(x,torch.Tensor):
                assert x.shape==y.shape and x.dtype==y.dtype
                if not torch.equal(x,y):
                    changed[name]=int((x!=y).sum())
            elif x!=y:
                changed[name]=True
        files.append(dict(layer=left["layer"],context=left["context"],changed=changed))
    assert len(files)==16
    return files


if __name__=="__main__":
    folders=list(map(Path,sys.argv[2:]))
    assert len(folders)==6
    records={n:compare(a,b) for n,a,b in zip(("main","guard","qa"),folders[::2],folders[1::2])}
    with Path(sys.argv[1]).open("x") as f:
        json.dump(records,f,allow_nan=False)
    for name,block in records.items():
        print(name,sum(not item["changed"] for item in block))
