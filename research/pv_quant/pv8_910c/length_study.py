"""Post-hoc length sensitivity only. Never use any latency from this run.

The fixed C8 writer assumes that all decode steps fit in one physical
128-token page. Replay up to 511 steps using the captured RoPE position.
Trace each updated logical C8 position (every layer, rank and 32-channel
group), and verify FIA's length on every layer. Nothing below runs in
the 128-token primary comparison or modifies its sources or evidence.
"""

import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PINNED = {
    "e2e_bench_common.py": "3a2170adaadc02c741ff52331ec617359376c59f86e2bbac3dd4bf20ec971f4c",
    "decode_host_compat.py": "ee7bd51b2f0e47bb6f6e43fdf3c4773036a4fda5458ea77f71204401d82fc824",
    "c8_vllm_overlay.py": "bf916d0ac735159cd7b7eea72611a06d5bd68f2dd753e945f69e99fde459b34b",
    "decode_qk_rope_route.py": "289565f0d59a3d34138e4247c59d0b9bab018d6ca32d9e689b26cffa6af8e3d4",
    "c8_logical_pages.py": "f375eb85c59c7d822db385cdee83c80d93ea816e413d819ce634681301a618f2",
}


def scores(tokenizer, answer, target):
    from paired_tasks import benchmark_score

    ids = list(answer)
    assert len(ids) == 512
    return {
        str(n): benchmark_score(tokenizer, ids[:n], target) for n in (128, 256, 512)
    }


def change(src, old, new):
    assert src.count(old) == 1, (src.count(old), old)
    return src.replace(old, new)


def setup_study(m, stage, is_float):
    for fn, h in PINNED.items():
        if is_float and fn != "e2e_bench_common.py":
            continue
        f = stage / fn
        assert not f.is_symlink() and m.digest(f) == h, fn
    shutil.copyfile(HERE / "length_study.py", stage / "length_study.py")
    common = stage / "e2e_bench_common.py"
    m.replace_once(
        common,
        "max_model_len=INPUT_TOKENS + OUTPUT_TOKENS,",
        "max_model_len=INPUT_TOKENS + 512,",
    )
    m.replace_once(
        common,
        "def request(engine, ids, sampler, arm, round_id):",
        """def request(engine, ids, sampler, arm, round_id):
    OUTPUT_TOKENS = sampler.max_tokens
    assert OUTPUT_TOKENS in (128, 512)
""",
    )
    if is_float:
        return

    f = stage / "bench_c8_vllm_32k.py"
    m.replace_once(
        f,
        "    compared = dict(config,",
        """    assert expected["config"]["max_model_len"] == 32896
    expected["config"]["max_model_len"] = 33280
    compared = dict(config,""",
    )
    m.replace_once(
        stage / "decode_qk_rope_route.py",
        "                self.captured += 1",
        """                globals()["trace_position"] = pos
                self.captured += 1""",
    )
    m.replace_once(
        stage / "decode_host_compat.py",
        "        self.calls += 1",
        """        if hasattr(self, 'length_trace'):
            want = 32769 + len(self.length_trace)
            assert len(args) == 48
            for kw in args:
                lengths = kw['actual_seq_lengths_kv']
                assert len(lengths) == 1 and int(lengths[0]) == want, (lengths, want)
            self.length_trace.append(want)
        self.calls += 1""",
    )
    logical = stage / "c8_logical_pages.py"
    text = logical.read_text()
    begin = text.index("@triton.jit\ndef update_logical_kv(")
    end = text.index("\n\ndef pack_pages(", begin)
    kernel = change(text[begin:end], "def update_logical_kv(", "def write_long(")
    kernel = change(
        kernel,
        "value_cache, native_slot,",
        "value_cache, native_slot, position, trace,",
    )
    kernel = change(
        kernel,
        "token = PREFIX + physical_slot % SOURCE_PAGE",
        """absolute = tl.load(position).to(tl.int32)
    in_range = (absolute >= PREFIX) & (absolute < MAX_TOKENS)
    token = tl.where(in_range, absolute, PREFIX)""",
    )
    kernel = change(
        kernel,
        "valid = (physical_slot >= 0) & (token < MAX_TOKENS)",
        """valid = (physical_slot >= 0) & in_range
    ok = (physical_slot % SOURCE_PAGE == token % SOURCE_PAGE)
    tl.store(trace + tile * C8_PAGE + token - PREFIX, tl.where(ok, token, -1), valid)""",
    )
    with logical.open("a") as out:
        out.write(
            "\n\n"
            + kernel
            + """

def write_extended(pair, state, slot, position):
    assert position.numel() == slot.numel() == 1
    assert state.packed[0].shape == (65, 2, 4, 512, 32)
    assert state.trace.shape == (8, 512)
    write_long[(8,)](
        *pair, *state.scales, *state.packed, slot, position, state.trace,
        32768, 128, 512, 256, 33280, num_warps=4, multibuffer=False,
    )
"""
        )
    overlay = stage / "c8_vllm_overlay.py"
    m.replace_once(
        overlay,
        "            self.states[index] = state",
        """            if not self.states:
                self.trace = torch.full((48,8,512), -1, dtype=torch.int32, device=device)
            state.trace = self.trace[index]
            self.states[index] = state""",
    )
    m.replace_once(
        overlay,
        "            state.write((key, value), slot)",
        """            from decode_qk_rope_route import trace_position
            assert state.dense_nd is None and state.logical_table is not None
            c8_logical_pages.write_extended((key,value), state, slot, trace_position)""",
    )
    m.replace_once(
        overlay,
        "            first.write((dummy, dummy), slot)",
        """            first.write((dummy, dummy), slot)
            c8_logical_pages.write_extended((dummy,dummy), first, slot, slot.long())""",
    )


TRACE = """
    def flagos_proof_start(self):
        self.flagos_c8.trace.fill_(-1)
        self.flagos_host_decode.graph.length_trace = []
        return self.rank

    def flagos_proof_end(self):
        import torch
        flags = self.flagos_c8.trace.cpu()
        assert flags.shape == (48, 8, 512)
        want = torch.arange(32768,33279,dtype=flags.dtype)
        match = (flags[:,:,:511] == want)
        assert bool(match.all()), (match.sum().item(),flags[0,0,:10],flags[-1,-1,-5:])
        assert (flags[:,:,511] == -1).all()
        lengths = self.flagos_host_decode.graph.length_trace
        assert lengths == list(range(32769,33280))
        del self.flagos_host_decode.graph.length_trace
        return [self.rank,int(match.sum()),len(lengths)]
"""


def task_phase(task):
    start = task.index("                if long_rows is not None:\n")
    end = task.index('                report["tasks"].append(case)', start)
    task = task[:start] + task[end:]
    task = change(
        task,
        '            report["tasks"]=[]',
        """            report["tasks"]=[]
            report["length_diagnostic"]=[128,256,512]
            from length_study import scores
            from vllm import SamplingParams
            sampler=SamplingParams(temperature=0, max_tokens=512, ignore_eos=True)""",
    )
    task = change(
        task,
        "                    entry=run(candidate,label)",
        """                    assert sorted(engine.collective_rpc("flagos_proof_start",timeout=60)) == [0,1]
                    entry=run(candidate,label)
                    proof=sorted(engine.collective_rpc("flagos_proof_end",timeout=60))
                    assert proof==[[rank,48*8*511,511] for rank in (0,1)],proof""",
    )
    task = change(task, "calls==[127,127]", "calls==[511,511]")
    task = change(task, "len(got)==OUTPUT_TOKENS", "len(got)==512")
    task = change(
        task,
        "**metrics_task,replays=calls,",
        "**metrics_task,cuts=scores(tok,got,target),trace=proof,replays=calls,",
    )
    return task


def main():
    import live

    if "--longbench" not in sys.argv or "--natural" not in sys.argv:
        raise SystemExit("Use only with --longbench BLOCK --natural")
    original = live.patch

    def patched(m, stage, args, cfg):
        assert not args.rounds and not args.teacher and not args.capture
        original(m, stage, args, cfg)
        setup_study(m, stage, False)

    live.patch = patched
    live.METHODS += TRACE
    live.TASK_PHASE = task_phase(live.TASK_PHASE)
    live.main()


def float_study():
    from types import SimpleNamespace

    import float_control
    from live import SOURCE, original

    def custom(stage, source):
        runner = stage / "float_control.py"
        m = original(source)
        setup_study(m, stage, True)
        m.replace_once(
            runner,
            "assert counts == [127, 127]",
            "assert counts == [sampler.max_tokens-1]*2",
        )
        m.replace_once(
            runner,
            '    for block in data["batches"]:',
            """    from length_study import scores
    from vllm import SamplingParams
    sampler=SamplingParams(temperature=0, max_tokens=512, ignore_eos=True)
    data["length_diagnostic"]=[128,256,512]
    for block in data["batches"]:""",
        )
        m.replace_once(
            runner,
            '            result = benchmark_score(token, answer, record.pop("answer"))',
            """            cuts = scores(token,answer,record.pop("answer"))
            result = dict(cuts=cuts,**cuts["512"])""",
        )

    prior = shutil.copyfile

    # The injected file goes only to this run's private, pre-verified worker.
    def stage_copy(source, dest, *args, **kwargs):
        value = prior(source, dest, *args, **kwargs)
        if Path(source) == HERE / "float_control.py":
            custom(Path(dest).parent, SOURCE)
        return value

    if "--source" in sys.argv or "--only" not in sys.argv:
        raise SystemExit("Use the pinned tree with --only blockNN.json")
    float_control.shutil = SimpleNamespace(
        copyfile=stage_copy, copytree=shutil.copytree
    )
    try:
        float_control.host()
    finally:
        float_control.shutil = shutil


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    if sys.argv[1:2] == ["--float"]:
        del sys.argv[1]
        float_study()
    else:
        main()
