"""Prepare a natural, single-board P800 evaluation from a *copy* of the replay driver.

The graph, workers, model, policy setters and per-request binary/dispatch checks
are the handoff's. Only the experiment loop, input source and sampler audit change.
"""
import argparse
import json
import os
from pathlib import Path
import shutil


def modify(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"driver drift: {old!r}")
    return source.replace(old, new)


def generate(work, arm, ref, shards, limit):
    portable = arm == "portable"
    root = work if portable else work / "natural_official"
    if not portable:
        # The official replay wrapper always overwrites tokens. The existing
        # project audit class additionally supports disabling this operation.
        root.mkdir(exist_ok=True)
        for name in ("p800_official_benchmark.py", "p800_portable_progress.py"):
            shutil.copy2(work / name, root)
        src = (work / "official/timeline_worker.py").read_text()
        src = modify(src, "class OfficialTimelineWorker(TimelineMixin, AuditWorker):\n    pass",
                     """class OfficialTimelineWorker(TimelineMixin, AuditWorker):
    def set_p800_natural_sampling(self, enabled):
        self._p800_natural_sampling = bool(enabled)
        return self.rank""")
        (root / "timeline_worker.py").write_text(src)
    for name in ("stage_eval.py", "stage_qa.py", "recall.py"):
        shutil.copy2(ref / name, root / ("stage_lookup.py" if name == "recall.py" else name))
    shutil.copy2(Path(__file__).with_name("natural_run.py"), root)
    pairs = json.loads((ref / "stage_pairs.json").read_text())
    expected = [p["values"]["bf16"]["input_hash"] for p in pairs]
    assert len(expected) == len(set(expected)) == 384
    trace_layers = [int(n) for n in os.getenv("PV_CAPTURE", "").split(",") if n]
    qa_check=os.getenv("PV_QA_CHECK","0")=="1"
    domains=[k for k in os.getenv("PV_DOMAINS","").split(",") if k]
    if qa_check:
        assert portable and not domains and not trace_layers and not os.getenv("PV_DRIFT")
        assert shards==[0] and limit==64
        assert not os.getenv("PV_SHADOW") and not os.getenv("PV_CROSSOVER")
        assert not (work/"live-tensors").exists()
        shutil.copy2(Path(__file__).with_name("qa_check.py"),root)
    if domains:
        assert trace_layers and portable and not os.getenv("PV_DRIFT")
        shutil.copy2(Path(__file__).with_name("domain_capture.py"),root)
    drift=os.getenv("PV_DRIFT", "") or ("adaptive" if trace_layers and not domains else "")
    drain=os.getenv("PV_CROSSOVER","0")=="3"
    factorial=drain or os.getenv("PV_CROSSOVER","0")=="2"
    joint=os.getenv("PV_CROSSOVER","0")=="5"
    guard_cross=joint or os.getenv("PV_CROSSOVER","0")=="4"
    switch=factorial or guard_cross or os.getenv("PV_CROSSOVER","0")=="1"
    shadow=os.getenv("PV_SHADOW","0")=="1"
    if switch:
        assert portable and not drift and not domains and not trace_layers and not shadow
        if joint:
            shutil.copy2(Path(__file__).with_name("crossover.py"),root/"pv_budget_probe.py")
            shutil.copy2(Path(__file__).with_name("joint_cross.py"),root/"crossover.py")
        elif guard_cross:
            shutil.copy2(Path(__file__).with_name("guard_cross.py"),root/"crossover.py")
        else:
            shutil.copy2(Path(__file__).with_name("crossover.py"),root)
        shutil.copy2(Path(__file__).with_name("domain_capture.py"),root)
    if drain:
        assert (work/"drain_variant/p800_history_640_depth3.xpubin").is_file()
        shutil.copy2(Path(__file__).with_name("drain_cross.py"),root)
        loop=root/"natural_run.py"
        loop.write_text(modify(loop.read_text(),"from crossover import pairs","from drain_cross import pairs"))
    if shadow:
        assert portable and not drift and not domains and not trace_layers
        shutil.copy2(Path(__file__).with_name("shadow_p800.py"),root)
    if drift:
        assert drift.replace("_","").isalnum()
        module="portable_timeline_worker" if portable else "timeline_worker"
        cls="PortableTimelineWorker" if portable else "OfficialTimelineWorker"
        instrument = ("from "+module+" import "+cls+" as Parent\n"+
                      Path(__file__).with_name("drift.py").read_text()+
                      "\nclass LayerProbe(Parent):\n    observe_pv_layers=trace_layers\n")
        (root/"layer_probe.py").write_text(instrument)
    if trace_layers:
        assert portable and all(0 <= t < 192 for t in trace_layers)
        assert not (work/"live-tensors").exists()
    (root / "stage_plan.json").write_text(json.dumps(dict(shards=shards,limit=limit,inputs=expected,capture=trace_layers,drift=drift,domains=domains,shadow=shadow,switch=switch,factorial=factorial,qa_check=qa_check,guard_cross=guard_cross)))
    if portable:
        source = (work / "model_timeline.py").read_text()
        pos = source.index('        report["warmup"] = [projection_sample("stock", 0')
        # Repair metadata is generated only when there are flagged rows.
        source=source[:pos]
        expected="assert meta_calls == (sum(repair_calls.values()) if pack_meta[name] else 0),"
        if expected not in source:  # Unmodified frozen replay only.
            source=modify(source, "assert bool(meta_calls) == pack_meta[name],",expected)
        assert source.count(expected)==1
        source += '''
        from natural_run import run
        # Preserve the staged stock -> projection -> paired-gate warm-up.
        # Cold candidate dispatch may allocate first-use workspace during
        # the fused first layer. No scored row uses a stock route.
        def ask(p, index):
            nonlocal prompt
            prompt = p
            if index == -4:
                return projection_sample("stock", 0, trace=True, projection_mode="stock",
                                         paired_gate_mode="stock")
            if index == -3:
                return projection_sample("stock", 1, trace=True, paired_gate_mode="stock")
            if index == -2:
                return projection_sample("stock", 2)
            return projection_sample("candidate", max(0,index))
        run(engine, args, rpc, report, prompt, ask)
'''
    else:
        source = (work / "official/model_timeline_official.py").read_text()
        pos = source.index("    for group,rounds in ")
        source = source[:pos] + '''
    from natural_run import run
    def ask(p, index):
        assert rpc(engine, "prepare_timeline", False) == [0]
        row = sample_request(engine, p, sampler, index)
        (events,) = rpc(engine, "read_timeline")
        assert len(events) == 131
        return row
    run(engine, args, rpc, report, prompt, ask)
'''
    source += '\nif __name__ == "__main__":\n    main()\n'
    # Empty token queue. A forced-token regression fails on the first token.
    source = modify(source, 'rpc(engine, "install_native_audit", fixed)',
                    'rpc(engine, "install_native_audit", [])')
    # The performance-only replay enforces a minimum of 128, which masks
    # EOS logits in this vLLM build. T150 generates 128 with ignore_eos only.
    source = modify(source, "min_tokens=OUTPUT_TOKENS, ignore_eos=True", "ignore_eos=True")
    if drift:
        source = modify(source,"    engine = LLM(**options)",
            '    options["worker_extension_cls"]="layer_probe.LayerProbe"\n    engine = LLM(**options)')
    if shadow:
        source=modify(source,"    engine = LLM(**options)",
            '    options["worker_extension_cls"]="shadow_p800.LayerProbe"\n    engine = LLM(**options)')
    if switch:
        source=modify(source,"    engine = LLM(**options)",
            '    options["worker_extension_cls"]="crossover.LayerProbe"\n    engine = LLM(**options)')
    if drain:
        # Only the diagnostic driver changes which of two independently
        # compiled files is expected on this request. Both SHAs are pinned.
        source=modify(source, 'BinaryPath(__file__).parent / "long_variant" /',
                      '__import__("drain_cross").current_root() /')
        source=modify(source,'crossover.LayerProbe','drain_cross.DrainProbe')
    compile(source, "natural_model.py", "exec")
    (root / "natural_model.py").write_text(source)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("arm", choices=("bf16", "w8a8", "portable"))
    p.add_argument("reference", type=Path)
    p.add_argument("shards")
    p.add_argument("limit", type=int)
    a = p.parse_args()
    generate(a.work, a.arm, a.reference, [int(x) for x in a.shards.split(",")], a.limit)
