"""Counterbalanced last-64-query diagnostic. Not a timing benchmark.

Run only on the four original diagnostic batches in a staged private copy
of the static short QA harness. All C8 computation and graph checks remain
active. Count the extra full C8 computation separately from the mixed calls.
"""
from hashlib import sha256
from pathlib import Path

BLOCKS = (0, 7, 8, 15)
BASE = "828a642e8f52487415fe196eacc39ed24cd6bb79b826332adadab46d13f27bef"
PARENT = "cb721ec315ffc4e0ee2db6c1a1288880297a90ebb0d1ddb6f8c9d5a3b98ff909"
ORIGINAL = {
    "live_probe.py": "848d48d48df5bcf8b5b760ded02f8117d61ced0f3725c83376f2ae3a5b2c4c9b",
    "c8_live_joint.py": "bfb012e176002f097a68f702bc0df8b19770321d45f297e5b36c073b9cca8cc4",
    "c8_shared_prefill.py": "e7c7ea569bba4ba93afe3a0de6d2b9290fd3b42e5db5ea7e32fe1038b3868158",
    "bench_c8_vllm_32k.py": "2c7098c9740abb2529935372b0e141f57f3203fdca80aeddffb0f4b484609c5a",
}
ARMS = ("frozen", "pv", "repeat", "suffix")
ORDERS = tuple(tuple(ARMS[i] for i in row) for row in (
    (0,1,3,2), (1,2,0,3), (2,3,1,0), (3,0,2,1)
))


def digest(f):
    return sha256(f.read_bytes()).hexdigest()


SUPPLEMENT = """
        if RESTORE_LAST and context == 32768:
            assert base == "s8" and shared.binary_ids[base] == "__S8__"
            assert output.dtype == torch.bfloat16 and output.is_contiguous()
            assert output.shape[0] == 8192 and output.numel() == 8192 * 16 * 128
            if not hasattr(shared, "_suffix_out"):
                shared._suffix_out = torch.empty_like(output)
            wide = shared._suffix_out
            assert wide.data_ptr() != output.data_ptr() and wide.shape == output.shape
            wide[-64:].fill_(float("nan"))
            # Run a whole extra C8 on the same quantized data. Never claim a
            # speedup from this experiment. Only the final tile is copied.
            extra = call(base, wide, False)
            assert extra is wide
            src = wide[-64:]
            dst = output[-64:]
            assert torch.isfinite(src).all().item() and torch.isfinite(dst).all().item()
            count = int((dst != src).int().sum().item())
            dst.copy_(src)
            assert torch.equal(dst.view(torch.int16), src.view(torch.int16))
            RESTORED.append((layer, context, count))
""".replace("__S8__", BASE)

RPC = """
    def flagos_restore_suffix(self, active):
        import live_probe
        assert type(active) is bool
        live_probe.RESTORE_LAST = active
        live_probe.RESTORED.clear()
        return self.rank

"""

TASK = """
        if pv_cfg.get("tasks") is not None:
            from tokenizers import Tokenizer
            from e2e_bench_common import token_hash
            from paired_tasks import get_benchmark, long_pair, benchmark_score
            long_rows=get_benchmark()
            assert len(long_rows)==pv_cfg["task_count"]==64 and pv_cfg["tasks"]==0
            tok=Tokenizer.from_file("/models/int8/tokenizer.json")
            report["tasks"]=[]
            orders=__ORDERS__
            for index in range(64):
                ids,case=long_pair(long_rows,index)
                truth=case.pop("answer")
                order=orders[index%4]
                case.update(input_sha=token_hash(ids),suite=0,order=order)
                for arm in order:
                    mode="frozen" if arm=="frozen" else "int8"
                    restore=arm=="suffix"
                    label=f"pv-{mode}-{arm}-task-{index}"
                    enable(engine,"flagos_restore_suffix",restore)
                    enable(engine,"flagos_select_pv",mode)
                    start=get_test_workers("arg_cache")
                    entry=run(candidate,label)
                    workers=validate(mode)
                    end=sorted(get_workers(engine,"flagos_host_decode_status"),key=lambda z:z["rank"])
                    assert len(start)==len(end)==len(workers)==2
                    restored=[]
                    for rn,(prev,now,w) in enumerate(zip(start,end,workers,strict=True)):
                        assert rn==prev["rank"]==now["rank"]==w["rank"]
                        assert now["active"]==prev["active"]
                        assert now["graph_fallbacks"]==prev["graph_fallbacks"]=={}
                        assert now["graph_calls"]-prev["graph_calls"]==127
                        assert w["restore"] is restore
                        changes=sorted(w["suffix_trace"])
                        if restore:
                            assert [(a,b) for a,b,_ in changes]==[(i,32768) for i in range(48)]
                            assert all(0 <= k <= 64*16*128 for _,_,k in changes)
                            assert sum(k for _,_,k in changes)>0
                            restored.append([k for _,_,k in changes])
                        else:
                            assert not changes
                    got=pv_ids.pop(label)
                    assert len(got)==OUTPUT_TOKENS==128
                    assert entry["output_token_sha256"]==token_hash(list(got))
                    metrics_task=benchmark_score(tok,got,truth)
                    handlers=sorted(entry["attention_workers"],key=lambda v:v["rank"])
                    expansions=[v["shared_counts"]["v_expand"] for v in handlers]
                    assert expansions==([48,48] if arm in ("suffix","frozen") else [0,0])
                    case[arm]=dict(**metrics_task,replays=[127,127],
                                   hits=[len(w["hits"]) for w in workers],
                                   v_expansions=expansions,changed=restored)
                report["tasks"].append(case)
                print("PV_SUFFIX",index,flush=True)
                if index%4==3:
                    write(output,report)
            enable(engine,"flagos_restore_suffix",False)
""".replace("__ORDERS__", repr(ORDERS))


def swap(code, old, new):
    assert code.count(old) == 1, old
    return code.replace(old, new)


def transform(name, src, phase):
    if name == "live_probe.py":
        src = swap(src, 'MODE = "frozen"', 'RESTORE_LAST = False\nRESTORED = []\nMODE = "frozen"')
        src = swap(src, "    return ret\n",
                   '    ret.update(restore=RESTORE_LAST, suffix_trace=list(RESTORED))\n    return ret\n')
        src = swap(src, "        return output, custom", SUPPLEMENT+"        return output, custom")
    elif name == "c8_live_joint.py":
        src = swap(src, "expanded = stage_value and live_probe.MODE != 'int8'",
                   "expanded = stage_value and (live_probe.MODE != 'int8' or live_probe.RESTORE_LAST)")
    elif name == "bench_c8_vllm_32k.py":
        key = "    def flagos_prefill_swiglu_only("
        src = swap(src, key, RPC+key)
        src = swap(src, '0 if label.startswith("pv-int8-") else LAYERS',
                   '0 if label.startswith("pv-int8-") and not label.startswith("pv-int8-suffix-") else LAYERS')
        src = swap(src, phase, TASK)
    else:
        assert name == "c8_shared_prefill.py"
    compile(src, name, "exec")
    return src


def edit(stage, phase, write=False):
    texts = {}
    for name, expected in ORIGINAL.items():
        file = stage / name
        assert digest(file) == expected, name
        texts[name] = transform(name, file.read_text(encoding="utf8"), phase).encode()
    if write:
        for name, data in texts.items():
            if name != "c8_shared_prefill.py":
                (stage / name).write_bytes(data)
    return {k:sha256(v).hexdigest() for k,v in texts.items()}


def main():
    import fresh_live as parent
    import live
    assert digest(Path(parent.__file__)) == PARENT
    origin = parent.apply

    def instrument(m, stage, args, cfg, key, value):
        assert cfg["benchmark"]["file"] in [f"block{i:02}.json" for i in BLOCKS]
        assert m.BASELINE == BASE
        origin(m, stage, args, cfg, key, value)
        assert cfg["fixed_kv"]["host"] == ORIGINAL["bench_c8_vllm_32k.py"]
        proof = edit(stage, live.TASK_PHASE, write=True)
        cfg["suffix_audit"] = dict(driver=digest(Path(__file__)), files=proof,
                                   frozen=BASE, width=64, extra_calls=48)
        cfg["fixed_kv"]["host"] = proof["bench_c8_vllm_32k.py"]
        m.save(stage / "pv_config.json", cfg)

    parent.apply = instrument
    parent.main()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    main()
