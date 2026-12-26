"""Optional same-card retest of the archived W8A8 baseline, independent of primary scores."""
import argparse
from pathlib import Path
import json

from audit import read
from stats import analyze


def retest(files):
    docs=analyze(files)
    a,b=(read(files[k])[1] for k in ("frozen","repeat"))
    changes={}
    for d in ("hotpot","squad","lookup","all"):
        pairs=[(x,y) for x,y in zip(a,b) if d=="all" or x["domain"]==d]
        changes[d]=dict(n=len(pairs),
            changed_token_sequences=sum(x["output_hash"]!=y["output_hash"] for x,y in pairs),
            changed_response_lengths=sum(x["response_tokens"]!=y["response_tokens"] for x,y in pairs),
            changed_exact_scores=sum(x["correct"]!=y["correct"] for x,y in pairs))
    return dict(gpu=docs["gpu"],second_baseline=docs["timing"]["repeat"],
        changes=changes,quality=docs["quality"]["repeat"],
        paired={k:v for k,v in docs["paired"].items() if "repeat" in k})


if __name__=="__main__":
    assert __debug__
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--frozen",type=Path,required=True)
    p.add_argument("--repeat",type=Path,required=True)
    for k in ("matched","pv","guarded"):
        p.add_argument("--"+k,type=Path)
    args=p.parse_args()
    result=retest({k:v for k,v in vars(args).items() if k!="out" and v})
    args.out.write_bytes((json.dumps(result,indent=2,allow_nan=False)+"\n").encode())
    print(result["changes"]["all"])
    for key,s in result["paired"].items():
        print(key,s["quality"]["macro_em"])
