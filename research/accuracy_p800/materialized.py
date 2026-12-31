"""Build an independent expected hash for the two BF16 projection controls."""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys

import torch
from experts import Matrix
from components import MODEL


def digest(t):
    assert t.dtype==torch.bfloat16 and torch.isfinite(t).all()
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def materialize(root):
    table={}
    with ExitStack() as handles:
        packed=Matrix(root/(MODEL+"-RedHatAI-W8A8"),handles,True)
        for layer in range(48):
            prefix=f"model.layers.{layer}."
            norm=prefix+"input_layernorm.weight"
            table[norm]=digest(packed.get(norm))
            for which in "qkv":
                key=prefix+"self_attn."+which
                weight,step=packed(key)
                assert weight.shape==((4096 if which=="q" else 512),2048)
                # Multiply in double precision as a check on float dequantization.
                matrix=weight.double()*step.double().T
                table[key+"_proj.weight"]=digest(matrix.bfloat16())
    assert len(table)==192
    return dict(recovered=144,retained_gains=48,
                materialized=hashlib.sha256(json.dumps(table,sort_keys=True).encode()).hexdigest())


if __name__=="__main__":
    with Path(sys.argv[2]).open("x") as stream:
        result=materialize(Path(sys.argv[1]))
        json.dump(result,stream,indent=2)
        stream.write("\n")
        print(result)
