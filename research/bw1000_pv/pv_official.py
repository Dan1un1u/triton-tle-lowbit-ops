"""Original Hygon BF16/AITER and native W8A8 controls. No candidate code."""

import argparse
import json
from pathlib import Path

from bw1000_official_aiter_graph import AuditWorker
from pv_common import BASE, NaturalAudit, add_evaluation, install, measure, rpc


class Audit(NaturalAudit, AuditWorker):
    pass


def main():
    from vllm import LLM

    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True, choices=("bf16", "native"))
    add_evaluation(p)
    args = p.parse_args()
    bf16 = args.arm == "bf16"
    ctl = "bf16.json" if bf16 else "w8a8.json"
    options = dict(
        json.loads((BASE / ctl).read_bytes())["options"], worker_extension_cls="pv_official.Audit"
    )
    engine = LLM(**options)
    report = install(engine, False, args.natural)
    report.update(arm=args.arm, options=options)
    d = report["dispatch"]
    probes = [d[x] for x in ("dense_probe", "moe_probe")]
    if bf16:
        assert options["moe_backend"] == "aiter"
        assert all("torch.bfloat16" in x["parameters"].values() for x in probes)
        before = rpc(engine, "aiter_audit_counts")
        shape = json.loads(Path("native-shape-results.json").read_bytes())
        sol = {x["token"]: x["sol_id"] for x in shape["added_rows"]}
        assert before["graph_solutions"][f"1:{sol[1]}"] >= 48
        report.update(aiter_graph=before["graph_solutions"], solution=sol)

        def check():
            after = rpc(engine, "release_aiter_audit")
            key = f"8192:{sol[8192]}"
            delta = after["shape_solutions"].get(key, 0) - before["shape_solutions"].get(key, 0)
            assert delta == 192
            report["aiter_prefill"] = delta
    else:
        assert options["quantization"] == "slimquant_marlin"
        assert all(
            any(
                t in {"torch.int8", "torch.uint8", "torch.int32"} and "weight" in n and "scale" not in n
                for n, t in x["parameters"].items()
            )
            for x in probes
        )
        assert d["quant_methods"]["CompressedTensorsW8A8Int8MarlinMoEMethod"] == 48
        check = None
    measure(engine, report, args, warmup=1, after_first=check)


if __name__ == "__main__":
    main()
