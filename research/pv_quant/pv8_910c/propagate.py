"""Audit same-input C8 vs PV8 while the candidate drives the next layer.

Creates an untimed shadow request for each prompt in an existing private
batch. Never uses target answers. Launch with the mixed_depth.py CLI, or
substitute six for primary and omit the three-page path to check D6 alone.
"""

from __future__ import annotations

import sys
from hashlib import sha256
from pathlib import Path

SET = """
    def flagos_pv_candidate_state(self, value):
        import live_probe
        assert value == 'forward' and not getattr(live_probe, "FORWARD", False)
        live_probe.FORWARD = True
        return self.rank

"""

# The shadow path has just compared output with buf and verified fallback.
# Preserve its storage identity and output-mode tag for the host tracer.
PROBE = """    if FORWARD:
        assert MODE == "shadow" and CFG["benchmark"] and not CFG["capture"]
        assert output.dtype == buf.dtype == torch.bfloat16
        assert output.shape == buf.shape and output.numel() == 8192 * 16 * 128
        assert output.data_ptr() != buf.data_ptr()
        output.copy_(buf)
        assert torch.equal(output, buf)
        row["forward_exact"] = True
    return output, base"""

TASKS = """
        if pv_cfg.get("tasks") is not None:
            from paired_tasks import get_benchmark, long_pair
            from e2e_bench_common import token_hash
            prompts=get_benchmark()
            assert pv_cfg["no_expand"] and len(prompts)==pv_cfg["task_count"] and not rounds
            enable(engine,"flagos_pv_candidate_state","forward")
            report["forwarded"]="candidate"
            report["tasks"]=[]
            for index in range(pv_cfg["task_count"]):
                ids,meta=long_pair(prompts,index)
                case=dict(index=index,input_sha=token_hash(ids),id=meta["id"])
                label=f"pv-shadow-forward-{index}"
                enable(engine,"flagos_select_pv","shadow")
                start=get_test_workers("arg_cache")
                entry=run(candidate,label)
                workers=validate("shadow")
                end=sorted(get_workers(engine,"flagos_host_decode_status"),key=lambda z:z["rank"])
                calls=[]
                for rn,(prev,now) in enumerate(zip(start,end,strict=True)):
                    assert rn==prev["rank"]==now["rank"] and now["active"]==prev["active"]
                    assert now["graph_fallbacks"]==prev["graph_fallbacks"]
                    calls.append(now["graph_calls"]-prev["graph_calls"])
                assert calls==[127,127] and len(workers)==2
                got=pv_ids.pop(label)
                assert len(got)==OUTPUT_TOKENS==128 and entry["output_token_sha256"]==token_hash(list(got))
                case["replays"]=calls
                case["generated"]=entry["output_token_sha256"]
                case["audit"]=[]
                for worker in workers:
                    rank=worker["rank"]
                    assert len(worker["checks"])==144
                    hits={(i,c):h for i,c,h in worker["hits"]}
                    for check in worker["checks"]:
                        l,c=check["layer"],check["context"]
                        assert check["rejection_exact"] and check["forward_exact"]
                        if check["flag_diff"]:
                            proof=check["mask_proof"]
                            assert proof["both_match"] and proof["method"]=="forced_union_v1"
                            case.setdefault("guard_proofs",[]).append([rank,l,c,proof])
                        case["audit"].append([rank,l,c,
                            check["sq_error"],check["sq_norm"],check["l2"],check["p99"],
                            check["rejects"],check["flag_diff"],hits[(l,c)],check["forward_exact"]])
                report["tasks"].append(case)
                print("PV_FORWARD",index,len(case["audit"]),max(z[5] for z in case["audit"]),flush=True)
                if index%4==3:
                    write(output,report)
"""


def patch(m, stage, args, cfg):
    assert cfg["benchmark"] and cfg["no_expand"] and cfg["mid_sha"] and cfg["natural"]
    assert not args.rounds and not args.teacher and not cfg["capture"]
    assert cfg["layers"] == list(range(48))
    assert cfg["contexts"] == [16384, 24576, 32768]
    live = stage / "live_probe.py"
    m.replace_once(live, 'MODE = "frozen"', 'FORWARD = False\nMODE = "frozen"')
    m.replace_once(live, "    return output, base", PROBE)
    script = stage / "bench_c8_vllm_32k.py"
    compile(script.read_text(), str(script), "exec")
    compile(live.read_text(), str(live), "exec")
    cfg["propagate"] = {
        "source": sha256(Path(__file__).read_bytes()).hexdigest(),
        "probe": m.digest(live),
        "host": m.digest(script),
    }
    m.save(stage / "pv_config.json", cfg)


def main():
    import live
    import mixed_depth as md

    if len(sys.argv) < 3 or sys.argv[1] not in ("primary", "six"):
        raise SystemExit(
            "propagate.py primary THREE SIX --mid MID ... --natural --longbench FILE"
        )
    live.METHODS += SET
    live.TASK_PHASE = TASKS
    if sys.argv[1] == "primary":
        initial = md.patch_live

        def wrapper(m, stage, args, cfg, short):
            initial(m, stage, args, cfg, short)
            patch(m, stage, args, cfg)

        md.patch_live = wrapper
        md.main()
    else:
        sys.argv.pop(1)
        initial = live.patch

        def wrapper6(m, stage, args, cfg):
            initial(m, stage, args, cfg)
            patch(m, stage, args, cfg)

        live.patch = wrapper6
        live.main()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    main()
