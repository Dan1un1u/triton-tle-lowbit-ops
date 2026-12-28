"""Compare S230 page ordering and O encoding, preserving all five runs."""
import json
from pathlib import Path
from statistics import median


def summarize(folder):
    folder=Path(folder)
    rows={}
    identity=set()
    chosen=set()
    for kind in ("fixed","plain","stagger","rows","repeat"):
        path=folder/("s230"+kind)
        r=json.loads((path/"solo.json").read_bytes())
        meta=json.loads((path/"manifest.json").read_bytes())
        spans=json.loads((path/"spans.json").read_bytes())
        flip=kind in ("fixed","stagger","repeat")
        new=kind in ("fixed","rows","repeat")
        assert r["complete"] and len(r["samples"])==16 and not r["natural"]
        assert r["page_proof"]["choice"]==("flip8" if flip else "serial")
        identity.add((meta["board"],meta["source"],r["binary"],r["page_proof"]["library"],
                      r["policy"],r["stage"],r["dataflow"],r["producer_check"]["method"]))
        for t in r["samples"]:
            audit=t["audit"]
            assert audit["frozen_output_steps"]==128 and audit["graph_replays"]==127
            assert bool(audit["producer"].get("out_rows"))==new
            chosen.add(t["output_token_sha256"])
        def time_of(fragment):
            candidates=[t for t in spans["kernels"] if fragment in t["symbol"]]
            assert len(candidates)==1 and candidates[0]["count"]==48
            return candidates[0]["ms"]
        rows[kind]={
            **{name:1000*median(t[name+"_s"] for t in r["samples"])
               for name in ("prefill","decode","wall")},
            "page":time_of("page_pair_serial"),
            "encode":time_of("_o_rows" if new else "_encode_o_projection"),
            "inside":spans["summary"]["inside_ms"],
            "inter":spans["summary"]["inter_graph_ms"],
        }
    assert len(identity)==len(chosen)==1
    def compare(before,after):
        return {key:rows[before][key]-rows[after][key] for key in rows[before]}
    estimates={}
    for last in ("fixed","repeat"):
        estimates[last]=dict(page_base=compare("plain","stagger"),page_new=compare("rows",last),
                             encode_base=compare("plain","rows"),encode_new=compare("stagger",last),
                             combined=compare("plain",last))
    return dict(ms=rows,savings=estimates,between_runs=compare("fixed","repeat"))


if __name__=="__main__":
    print(json.dumps(summarize(Path(__file__).with_name("next_evidence")),indent=2))
