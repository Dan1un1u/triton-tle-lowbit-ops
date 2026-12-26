from pathlib import Path


def edit(path, changes):
    path = Path(path)
    src = path.read_text()
    for old,new in changes:
        assert src.count(old) == 1, (path,old)
        src=src.replace(old,new)
    if path.suffix == ".py":
        compile(src,str(path),"exec")
    path.write_text(src)


path=Path("model_timeline.py")
code=path.read_text()
old='    def paired_sample(index):\n        assert rpc(engine,"prepare_timeline",False) == [0]'
assert code.count(old)==1
code=code.replace(old,'    trace_profile=False\n\n    def paired_sample(index):\n        assert rpc(engine,"prepare_timeline",trace_profile) == [0]')
first=code.index('        (slot_audit,) = rpc(engine, "check_p800_write_slot_reuse")')
end=code.index('\n    report["median"]',first)
code=code[:first] + '''        trace_profile = True
        report["samples"] = [projection_sample("candidate",0)]
        print("P800_SCOPE_PROFILE_FINISHED", report["samples"][0]["phase_event_ms"],flush=True)
''' + code[end:]
compile(code,str(path),"exec")
path.write_text(code)
edit("shared/backends/kunlun_p800/prefill_scale_guard.py", [
    ('    mask_device = scale_guard_device(q, k, v, values=values, prefix=prefix)',
     '    with torch.cuda.nvtx.range("P800_SCOPE_SCALE_CHECK_SUBMIT"):\n        mask_device = scale_guard_device(q, k, v, values=values, prefix=prefix)'),
    ('    mask = int(mask_device.item())',
     '    with torch.cuda.nvtx.range("P800_SCOPE_SCALE_CHECK_READ"):\n        mask = int(mask_device.item())'),
])
edit("compact_live.py", [
    ('    compute()\n    flags = guard.cpu()',
     '    with torch.cuda.nvtx.range("P800_SCOPE_COMPACT_COMPUTE_SUBMIT"):\n'
     '        compute()\n    with torch.cuda.nvtx.range("P800_SCOPE_RANGE_FLAGS_READ"):\n'
     '        flags = guard.cpu()'),
    ('        plan = _select_repairs_vectorized(flags)',
     '        with torch.cuda.nvtx.range("P800_SCOPE_REPAIR_PLAN"):\n            plan = _select_repairs_vectorized(flags)'),
])
# Instrument both the grouped and the per-window implementation, without
# changing their predicates or counting host metadata as device time.
path = Path("compact_live.py")
code = path.read_text()
begin = code.index("        if GROUP_REPAIRS and")
end = code.index("        REPAIR_COPY_CALLS[", begin)
body = code[begin:end]
wrapped = '        with torch.cuda.nvtx.range("P800_SCOPE_REPAIR_SUBMIT"):\n'
wrapped += "".join("    " + row for row in body.splitlines(keepends=True))
edit(path, [(body, wrapped)])
edit("shared/backends/kunlun_p800/packed_moe.py", [
    ('            tokens, restore, prefix, device_sizes = bounded_routes_from_sorted(sorted_ids, order)',
     '''            with torch.cuda.nvtx.range("P800_SCOPE_BOUNDED_ROUTES_SUBMIT"):
                tokens, restore, prefix, device_sizes = bounded_routes_from_sorted(sorted_ids, order)'''),
    ('''    padded = activation.index_select(0, tokens)
    steps = scale.reshape(-1).index_select(0, tokens)
    PREFILL_NATIVE_ROUTE_CALLS += 1
    PREFILL_MIXED_EXPERT_M_CALLS += 1''',
     '''    with torch.cuda.nvtx.range("P800_SCOPE_ROUTE_GATHER_SUBMIT"):
        padded = activation.index_select(0, tokens)
        steps = scale.reshape(-1).index_select(0, tokens)
    PREFILL_NATIVE_ROUTE_CALLS += 1
    PREFILL_MIXED_EXPERT_M_CALLS += 1'''),
])
