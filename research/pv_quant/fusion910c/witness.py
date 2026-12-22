"""Capture one natural request for the independent CPU reference, off the timed path."""

SAVE = '''
    if CFG.get("fusion_capture") and getattr(shared, "collect_witness", False):
        dest = Path("/result") / f"pv-r{rank}"
        _capture(state, prepared, output, rank, context, layer)
        if context == 32768:
            v0 = state.fused_rope.pv_raw.view(32768, 2, 128)
            torch.save(_cpu(v0), dest / f"value-{layer}.pt")
        pred = dest / f"observed-{layer}-{context}.pt"
        assert not pred.exists()
        torch.save(dict(observed=_cpu(buf), fallback=~candidate.all(1),
                        c8_fallback=~flags.all(1), binary=shared.binary_ids[custom],
                        arm=custom, context=context, layer=layer, rank=rank), pred)
        if layer == 47 and context == 32768:
            shared.collect_witness = False
'''


def patch(m, stage, bench, cfg):
    assert cfg['task_pack']['count'] == 1 and cfg['all_documents']
    cfg["fusion_capture"] = True
    worker = stage / "live_probe.py"
    # Let the calibration shadow finish before arming capture. Set this flag
    # from the QA worker mode only, never on a timed path.
    m.replace_once(worker, '    global MODE, CANDIDATE_STATES',
                   '''    global MODE, CANDIDATE_STATES
    global SAVE_ONE
    SAVE_ONE = mode == "witness"
    if SAVE_ONE:
        mode = "shadow"''')
    m.replace_once(worker, "    CHECKS.append(row)",
                   SAVE.replace('getattr(shared, "collect_witness", False)', 'SAVE_ONE')
                   .replace('        if layer == 47 and context == 32768:\n            shared.collect_witness = False\n', '')+
                   "    CHECKS.append(row)")
    m.replace_once(bench, "enable(engine,'flagos_select_pv',worker_mode)",
                   "enable(engine,'flagos_select_pv','witness' if worker_mode=='shadow' else worker_mode)")
