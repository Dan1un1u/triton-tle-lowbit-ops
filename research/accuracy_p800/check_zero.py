"""Check the FP16 PV schedule without requiring an unrelated MoE timing."""
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"benchmarks/kunlun_p800"))
from verify_release import STEM, boundary, load, verify_tail, digest


def check(original,zero):
    build=load(original/"k640-build.json")
    assert build==load(zero/"k640-build.json")
    for name,sig in (("long_variant/"+STEM,"binary"),("p800_critical_early_kv","early")):
        assert digest(zero/(name+".xpubin"))==build[sig]
    device=load(original/(STEM+".json"))["191"]["device_uuid"]
    results=load(zero/(STEM+".json"))
    verify_tail(results,build["binary"],device)
    doc=dict(program=build["binary"],table=24,same_card=True,tail={},attention=dict(
        layer0=boundary(zero/"boundary-four-0.json",0,("8192","16384","24576","32768"),build,device),
        layer47=boundary(zero/"boundary-tail-47.json",47,("32768",),build,device)))
    for k,item in results.items():
        ref=item["pytorch"]
        assert ref["fraction_after_repairs"]==ref["algorithm_l2"]==0.,ref.keys()
        doc["tail"][k]=dict(l2=ref["l2"],maximum=ref["max_head_l2"],int8_fraction=0,
                            elements=ref["checked_values"],repairs=item["candidate_fallback_tiles"])
    for k,data in doc["attention"].items():
        for ctx,row in data.items():
            if ctx in ("24576","32768"):
                assert row["int8_fraction"]==row["pv_algorithm_l2"]==0.
    return doc


if __name__=="__main__":
    assert __debug__ and len(sys.argv)==3
    print(json.dumps(check(*map(Path,sys.argv[1:])),allow_nan=False,indent=2))
