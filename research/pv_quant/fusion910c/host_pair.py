"""Controlled host-side attention graph updates. Never changes the main recipe."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from quality_matrix import signature
from score import check_cfg, read
from timing import compare, medians, proof, timing
from workload import COMMON, LOADER, PROMPTS, SETS, stage_prompts

MODES = ("arg_cache", "typed")
LOOP = """
    for i,(ds,key,ids) in enumerate(prompts):
        # Hold both arms first equally often within each task. The reverse
        # run flips the starting order for the same document.
        assert token_hash(ids)==key
        pair={"task":ds,"input_sha":key}
        pair["order"]=report["host_modes"][::1 if ((i//4+i%4+int(spec['direction']=='reverse'))%2==0) else -1]
        for host in pair["order"]:
            pair[host]=call("guard", f"pv-guard-pair-{i}-{host}", host=host, free=True)
            assert not pair[host]["fixed_decode_workers"]
        report["multi"].append(pair)
        if (i+1)%8==0:
            print("HOST_DOCUMENTS",i+1,flush=True)
            write(output,report)
"""


def install(m, stage, bench, cfg, study):
    spec = stage_prompts(stage, study.assets, study.fia_documents)
    cfg["fia"]["workload"] = spec
    signature_line = "    def call(mode, label, audit=False, host=None):"
    m.replace_once(bench, signature_line, signature_line[:-2] + ", free=False):")
    text = bench.read_text()
    i = text.index('        enable(engine, "flagos_begin_fixed_decode")')
    j = text.index(
        '        end = sorted(get_workers(engine, "flagos_host_decode_status")', i
    )
    block = text[i:j]
    assert block.count("row = run(candidate, label)") == 1
    m.replace_once(
        bench,
        block,
        """        if free:
            assert not audit and mode=="guard" and host in ("arg_cache","typed")
            row = run(candidate, label)
            replaced = []
        else:
"""
        + "".join("    " + line + "\n" for line in block.splitlines()),
    )
    pattern = LOOP
    if study.fia_stability:
        import host_stability

        pattern = host_stability.DOCUMENTS
    tail = '    report["kv_after"] = fixed_tables("check")'
    m.replace_once(
        bench, tail, LOADER.replace("WORKLOAD_SPEC", repr(spec)) + pattern + tail
    )


def paired(records, cfg, trajectory=None):
    times = {m: [] for m in MODES}
    same = 0
    first = {}
    routes = []
    for pair in records:
        assert sorted(pair["order"]) == sorted(MODES)
        for host in MODES:
            row = pair[host]
            times[host].append(timing(row))
            generated = row["output_token_sha256"]
            assert len(generated) == 64
            routes.append(proof(row, cfg, "guard", trajectory or generated))
            if trajectory:
                assert [
                    (s["rank"], s["replaced"])
                    for s in sorted(
                        row["fixed_decode_workers"], key=lambda s: s["rank"]
                    )
                ] == [(0, 128), (1, 128)]
            else:
                assert not row["fixed_decode_workers"]
        first.setdefault(pair.get("task", "fixed"), []).append(pair["order"][0])
        same += (
            pair["arg_cache"]["output_token_sha256"]
            == pair["typed"]["output_token_sha256"]
        )
    assert all(r == routes[0] for r in routes)
    assert all(v.count("typed") == v.count("arg_cache") > 0 for v in first.values())
    return dict(
        requests=len(records),
        equal_outputs=same,
        route=routes[0],
        per_host={k: medians(v) for k, v in times.items()},
        saved=compare(times["arg_cache"], times["typed"]),
    )


def analyze(path, board):
    data = read(path)
    model = check_cfg(data, board)
    cfg = data["pv"]
    assert data["completed"] and tuple(data["host_modes"]) == MODES
    assert cfg["fia"]["trial"] and data["prefill_swiglu_arms"] == ["pipe8"]
    assert not cfg.get("trace_only") and not cfg.get("task_pack")
    assert (
        cfg["fia"]["source"]
        == sha256(Path(__file__).with_name("fia_bind.cpp").read_bytes()).hexdigest()
    )
    assert len(data["samples"]) == 16 and len(data["warmups"]) == 2
    assert (
        len({row["output_token_sha256"] for row in data["host_natural"].values()}) == 1
    )
    traces = {}
    for name in MODES:
        ranks = sorted(data["host_profile"][name]["steps"], key=lambda w: w["rank"])
        assert [r["rank"] for r in ranks] == [0, 1]
        metrics = []
        for r in ranks:
            # Only take times within the updating phase, not the prefill call.
            rows = r["updates"][-127:]
            assert len(rows) == 127 and all(
                len(item) == 2 and min(item) >= 0 for item in rows
            )
            metrics.append(
                dict(
                    wall_us=median(x[0] for x in rows),
                    thread_us=median(x[1] for x in rows),
                )
            )
        traces[name] = metrics
    baseline = paired(data["samples"], cfg, data["trajectory_sha256"])
    if cfg.get("reduction"):
        # Only the checked, same-graph crossover is allowed.
        from bridge import tag

        if "mass_limits" in cfg:
            from upper_mass import prior_signature

            from risk_map import TAIL9

            previous = prior_signature(signature(data), cfg["mass_limits"])
            expected = (
                "fddb3fcffd55ba0b" if previous["orbit"] == TAIL9 else "49d2fa4bf37140cf"
            )
            assert tag(previous) == expected
        else:
            assert tag(signature(data)) == "49d2fa4bf37140cf"
        assert cfg["gate_math"]["variant"] == "div" and "workload" in data
    result = dict(
        board=board,
        model=model,
        config=signature(data),
        source=sha256(path.read_bytes()).hexdigest(),
        binding=cfg["fia"]["so"],
        cpp=cfg["fia"]["source"],
        host_update=traces,
        fixed=baseline,
    )
    if "workload" in data:
        spec = data["workload"]
        assert spec == cfg["fia"]["workload"] and spec["common"] == COMMON
        assert spec["sha"] == PROMPTS[spec["direction"]]
        rows = data["multi"]
        assert len(rows) == 64 and len({r["input_sha"] for r in rows}) == 64
        assert spec["order"] == [[r["task"], r["input_sha"]] for r in rows]
        assert all(sum(r["task"] == ds for r in rows) == 16 for ds in SETS)
        result.update(
            order=spec["direction"], prompt_pack=spec["sha"], natural=paired(rows, cfg)
        )
        assert result["natural"]["route"] == baseline["route"]
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--board", type=int, required=True)
    ap.add_argument("--save", type=Path, required=True)
    a = ap.parse_args()
    a.save.write_text(
        json.dumps(analyze(a.input, a.board), sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    )
