"""Cross-check the actual binary used by all paths and export safe aggregates."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from evidence import fixed, ident, read, natural, STEM, FROZEN


def check(path, sample=False, require_model=True):
    rows=read(path/(STEM+".json"))
    digest=sha256((path/f"long_variant/{STEM}.xpubin").read_bytes()).hexdigest()
    result=dict(binary=digest,tail={})
    board=ident(rows["144"]["device_uuid"])
    for layer in ("144","191"):
        row=rows[layer]
        assert ident(row["device_uuid"])==board
        assert row["context"]==32768
        assert row["binary_sha256"][STEM]==digest
        assert row["passed"] and row["finite"] and row["verified_full_writes"]
        assert row["binary_sha256"]["control"]==FROZEN
        if digest == FROZEN:
            assert all(row["bitwise"][k] for k in ("guard","output","mass","peak"))
            row.setdefault("independently_checked_guard",False)
        else:
            assert row["independently_checked_guard"]
        ref=row["pytorch"]
        assert ref["checked_values"]==row["output_elements"]==8192*32*128 and ref["l2"]<.01
        result["tail"][layer]={k:row[k] for k in ("context","bitwise","comparison","independently_checked_guard",
                "l2_vs_stock","fallback_tiles","candidate_fallback_tiles","verified_full_writes","pytorch","timing")}
    result.update(board=board)
    if require_model:
        timing=fixed(path)
        assert timing["board"]==board and timing["k640"]==digest
        result["formal"]=timing
    if sample:
        for detail in ("four-0","tail-47"):
            value=read(path/f"boundary-{detail}.json")
            assert ident(value.pop("uuid"))==board
            assert value["history"]==dict.fromkeys(("24576","32768") if detail=="four-0" else ("32768",),digest)
            if require_model:
                assert value["short_sha"]==timing["early_sha"]
            for c,block in value["by_context"].items():
                assert block["pytorch"]["checked_values"]==8192*32*128 and block["pytorch"]["l2"]<.01
                assert len(block["samples"]["custom"])==len(block["samples"]["fp16"])==9
                if "host" in block:
                    assert all(len(values)==9 for values in block["host"]["samples"].values())
            result[detail]=value
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("trial",type=Path)
    p.add_argument("result",type=Path)
    p.add_argument("--boundary",action="store_true")
    p.add_argument("--tail-only",action="store_true")
    p.add_argument("--natural",type=Path)
    args=p.parse_args()
    summary=check(args.trial,args.boundary,not args.tail_only)
    if args.natural:
        data,_=natural(args.natural)
        assert data["k640"]==summary["binary"] and data["board"]==summary["board"]
        if "formal" in summary:
            assert data.get("pv_dispatch")==summary["formal"].get("pv_dispatch")
        summary["natural"]=data
    args.result.write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print("checked",summary["board"],summary["binary"])
