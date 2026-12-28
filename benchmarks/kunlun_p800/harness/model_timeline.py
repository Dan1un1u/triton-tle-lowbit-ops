"""Device timeline for one current frozen request on the P800."""
import argparse
import json
import os
from pathlib import Path
from statistics import median

from p800_portable_progress import CHUNK, INPUT_HASH, INPUT_TOKENS, METRICS
from p800_portable_progress import OUTPUT_HASH, OUTPUT_TOKENS, PAGE
from p800_portable_progress import load_workload, publish, sample_request


def rpc(engine, method, *args):
    return engine.collective_rpc(method, timeout=120, args=args)


def main():
    from vllm import LLM, SamplingParams, __version__

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--arm", required=True, choices=("bf16", "w8a8", "portable"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    prompt, fixed = load_workload(args.trajectory)
    metadata = json.loads((args.model/"config.json").read_text())
    quant = (metadata.get("quantization_config") or {}).get("quant_method")
    assert quant == (None if args.arm == "bf16" else "compressed-tensors")
    portable = args.arm == "portable"
    worker = "PortableTimelineWorker" if portable else "OfficialTimelineWorker"
    options = dict(model=str(args.model), tokenizer=str(args.tokenizer), dtype="bfloat16",
                   tensor_parallel_size=1, enforce_eager=False, trust_remote_code=False,
                   max_model_len=INPUT_TOKENS+OUTPUT_TOKENS, max_num_batched_tokens=CHUNK,
                   max_num_seqs=1, block_size=PAGE, enable_chunked_prefill=True,
                   enable_prefix_caching=False, gpu_memory_utilization=.88,
                   num_gpu_blocks_override=260, disable_log_stats=False,
                   async_scheduling=False,
                   compilation_config=dict(mode=0, cudagraph_mode="FULL_DECODE_ONLY",
                                           cudagraph_capture_sizes=[1]),
                   worker_extension_cls=("portable_timeline_worker." if portable else "timeline_worker.")+worker)
    if portable:
        options["worker_cls"] = "p800_chunk_profile_worker.PackedDecodeWorker"
    if quant:
        options["quantization"] = quant
    engine = LLM(**options)
    mode = engine.llm_engine.vllm_config.compilation_config.cudagraph_mode.name
    assert mode == "FULL_DECODE_ONLY", mode
    natural = os.environ.get("P800_HOLDOUT") == "1"
    # The natural route cannot force a token: the replacement queue is empty.
    (native,) = rpc(engine, "install_native_audit", [] if natural else fixed)
    assert rpc(engine, "install_timeline", args.arm) == [0]
    assert rpc(engine, "install_p800_vocab_layout") == [0]
    assert rpc(engine, "install_decode_metadata_reuse") == [0]
    dtype = native["dense_probe"]["parameters"]["weight"]
    assert dtype == ("torch.bfloat16" if args.arm == "bf16" else "torch.int8"), native
    if portable:
        (capture_counts,)=rpc(engine,"p800_decode_layout_counts")
        enabled=os.environ.get("FLAGOS_P800_DECODE_QK_BATCH4")=="1"
        assert capture_counts["native_qk"]>=48 and capture_counts["expanded_qk"]==0,capture_counts
        assert capture_counts["batch4"]==(capture_counts["native_qk"] if enabled else 0),capture_counts
        resident = os.environ.get("FLAGOS_P800_RESIDENT_DECODE_SCALES") == "1"
        expected_resident = capture_counts["native_qk"] if resident else 0
        assert capture_counts["resident_scales"] == expected_resident, capture_counts
        assert capture_counts["transpose_scales"] == capture_counts["native_qk"] - expected_resident, capture_counts
        assert rpc(engine, "set_p800_page_pack", True) == [0]
        for method,value in (("set_merge_compare_arm","candidate"),
                             ("set_raw_prefill_mode","both"),
                             ("set_p800_query_fold",False),
                             ("set_p800_head_norm",True),
                             ("set_p800_moe_combine",True),
                             ("set_p800_row_repair",True)):
            assert rpc(engine, method, value) == [0]
    sampler = SamplingParams(temperature=0., max_tokens=OUTPUT_TOKENS,
                             min_tokens=0 if natural else OUTPUT_TOKENS, ignore_eos=True)
    report = dict(arm=args.arm, vllm=__version__, options=options, effective_graph_mode=mode,
                  input_tokens=INPUT_TOKENS, output_tokens=OUTPUT_TOKENS, input_sha256=INPUT_HASH,
                  output_sha256=OUTPUT_HASH, device_uuid=os.environ.get("P800_VERIFIED_UUID"),
                  native_dispatch=native, warmup=[], samples=[],
                  completed=False,decode_dispatch=capture_counts if portable else None)
    fused_norm_rope = os.environ.get("FLAGOS_P800_DECODE_QK_NORM_ROPE") == "1"
    kernel_capture = native["portable_decode_capture"]
    fused_count = kernel_capture.get("decode_qk_norm_rope", 0)
    assert fused_count == (kernel_capture["qkv"] if fused_norm_rope else 0), kernel_capture
    report["decode_qk_norm_rope_capture"] = fused_count
    assert portable
    packed_rmsnorm = os.environ.get("FLAGOS_P800_DECODE_PACKED_RMSNORM") == "1"
    (packed_capture,) = rpc(engine, "read_p800_decode_rmsnorm_capture")
    expected_packed = native["portable_decode_capture"]["rmsnorm_int8"] if packed_rmsnorm else 0
    assert packed_capture == expected_packed, (packed_capture, expected_packed)
    report["decode_packed_rmsnorm_capture"] = packed_capture
    split_enabled = os.environ.get("FLAGOS_P800_DECODE_SPLIT_NORM") == "1"
    (split_capture,) = rpc(engine, "read_p800_decode_rmsnorm_split_capture")
    assert split_capture == (expected_packed if split_enabled else 0), split_capture
    report["decode_rmsnorm_split_capture"] = split_capture
    native_qkv = os.environ.get("FLAGOS_P800_NATIVE_DECODE_QKV") == "1"
    (qkv_dispatch,) = rpc(engine, "read_p800_native_decode_qkv_capture")
    chosen = "native" if native_qkv else "packed"
    other = "packed" if native_qkv else "native"
    assert qkv_dispatch[chosen] >= 48 and qkv_dispatch[other] == 0, qkv_dispatch
    report["decode_qkv_writer_capture"] = qkv_dispatch
    report["native_decode_qkv_capture_calls"] = qkv_dispatch["native"]
    capture = native["portable_decode_capture"]
    route_mode = os.environ.get("FLAGOS_P800_DECODE_ROUTE_COMBINE", "0")
    route_count = capture.get("decode_fused_route_combine", 0)
    assert route_count == (capture["down"] if route_mode != "0" else 0), capture
    report["decode_route_combine_mode"] = route_mode
    report["decode_route_combine_capture"] = route_count
    fused_o = os.environ.get("FLAGOS_P800_DECODE_MERGE_O_QUANT") == "1"
    fused_capture = capture.get("decode_o_activation_fused_merge", 0)
    report["decode_merge_o_quant"] = fused_o
    report["decode_merge_o_quant_capture"] = fused_capture
    packed_o = os.environ.get("FLAGOS_P800_DECODE_O_ACT_QUANT") == "1"
    count_o = capture.get("decode_o_activation_packed", 0)
    assert count_o == (capture["o_proj"] if packed_o else 0), capture
    report["decode_o_activation_packed_capture"] = count_o
    direct_tiles = os.environ.get("FLAGOS_P800_DECODE_DIRECT_TILE") == "1"
    (tile_count,) = rpc(engine, "read_p800_direct_decode_tile_capture")
    expected_tiles = sum(capture[k] for k in ("qkv", "o_proj", "gate_up", "down")) if direct_tiles else 0
    assert tile_count == expected_tiles, (tile_count, expected_tiles)
    report["decode_direct_tile_capture"] = tile_count
    (decode_opt,) = rpc(engine,"read_decode_optimization_audit")
    counts_enabled=os.environ.get("FLAGOS_P800_NATIVE_DECODE_PAGE_COUNTS")=="1"
    pair_enabled=os.environ.get("FLAGOS_P800_DECODE_PAIR_VECTOR")=="1"
    assert decode_opt["capture_pair_vector"] == (capture_counts["native_qk"] if pair_enabled else 0),decode_opt
    expected_counts=capture_counts["native_qk"]//48 if counts_enabled else 0
    assert capture_counts["native_qk"]%48==0, capture_counts
    assert decode_opt["capture_native_page_counts"]==expected_counts,decode_opt
    bridge=os.environ.get("FLAGOS_P800_DECODE_FP16_SCORE_BRIDGE")=="1"
    expected_bridge=capture_counts["native_qk"] if bridge else 0
    assert decode_opt["capture_fp16_qk"]==decode_opt["capture_fp16_consumer"]==expected_bridge,decode_opt
    bridge_variant = os.environ.get("FLAGOS_P800_DECODE_FP16_BRIDGE_VARIANT", "current")
    assert decode_opt["capture_fp16_bridge_variants"] == {bridge_variant: expected_bridge}, decode_opt
    report["decode_bridge_variant"] = bridge_variant
    expected_shared = expected_bridge if bridge_variant == "group8_stats_shared" else 0
    assert decode_opt["capture_shared_page_stats"] == expected_shared, decode_opt
    report["decode_shared_page_stats_capture"] = decode_opt["capture_shared_page_stats"]
    pv_variant=os.environ.get("FLAGOS_P800_DECODE_PV_HANDOFF","current")
    use_pv=pv_variant in ("single_launch","combined")
    use_merge=pv_variant in ("native_merge","combined")
    assert decode_opt["capture_pv_single"]==(expected_bridge if use_pv else 0),decode_opt
    assert decode_opt["capture_pv_merge"]==(expected_bridge if use_merge else 0),decode_opt
    expected_fused = decode_opt["capture_pv_merge"] if fused_o else 0
    assert fused_capture == expected_fused, (capture, decode_opt)
    report["decode_pv_variant"]=pv_variant
    report["decode_optimization_capture"]=decode_opt
    report["decode_optimization_switches"]={"counts":counts_enabled,"pair_vector":pair_enabled,"fp16_bridge":bridge}
    report["resident_scale_layout"] = resident
    scale_dma = os.environ.get("FLAGOS_P800_PREFILL_SCALE_DMA") == "1"
    report["prefill_native_scale_dma"] = scale_dma
    page_values = os.environ.get("FLAGOS_P800_PREFILL_PAGE_VALUES") == "1"
    report["prefill_native_page_values"] = page_values
    active = (8192,16384,24576,32768)
    shift = json.loads(Path(__file__).with_name("p-origin-shift.json").read_text())["log2_shift"]
    for method,value in (
        ("set_p800_fused_causal", True),
        ("set_p800_short_cost_order", True),
        ("set_p800_dma_guard", True),
        ("set_p800_prefill_p_shift", shift),
        ("set_p800_compact_contexts", active),
        ("set_p800_split_writeback", True),
        ("set_p800_visible_prefix", True),
        ("set_p800_dense_denominator", True),
    ):
        assert rpc(engine, method, value) == [0]

    def paired_sample(index):
        assert rpc(engine,"prepare_timeline",False) == [0]
        row = sample_request(engine,prompt,sampler,index)
        (events,) = rpc(engine,"read_timeline")
        row["phase_event_ms"] = events[:4] + [["D",127,sum(t[2] for t in events[4:])]]
        dispatch = row["audit"]["portable_prefill_dispatch"]
        assert len(events)==131 and row["audit"]["graph_replays"]==127, row["audit"]
        assert dispatch["prefill_native_int8_qk"]==192, dispatch
        assert dispatch.get("prefill_native_scale_dma",0)==(192 if scale_dma else 0), dispatch
        assert dispatch.get("prefill_native_page_values",0)==(192 if page_values else 0), dispatch
        assert dispatch["prefill_visible_prefix_calibration_8192"]==48, dispatch
        assert dispatch.get("prefill_direct_scale_write",0)==(192 if resident else 0), dispatch
        for context in active:
            assert dispatch[f"prefill_split_mass_write_{context}"]==48,dispatch
            assert dispatch[f"prefill_compact_tail_{context}"]==48,dispatch
        return row

    selected_peaks=((16384,64),)
    norm_schedules = {
        "predicated_rmsnorm_and_qk": os.environ.get("FLAGOS_P800_PREFILL_RESIDUAL_PIPELINE") == "1",
    }
    if os.environ.get("P800_PREFILL_NORM_AB") == "1":
        norm_schedules = {"prefill_norm_control": False, "prefill_norm_residual_pipeline": True}
    moe_options = (
        os.environ.get("FLAGOS_P800_PREFILL_NATIVE_ROUTE_PLAN") == "1",
        os.environ.get("FLAGOS_P800_PREFILL_OPTIMIZED_COMBINE") == "1",
    )
    moe_schedules = dict.fromkeys(norm_schedules, moe_options)
    if os.environ.get("P800_PREFILL_MOE_AB") == "1":
        moe_schedules = {"moe_control": (False, False), "moe_route": (True, False),
                         "moe_route_combine": (True, True)}
        norm_schedules = dict.fromkeys(moe_schedules, True)
    expert_gemm = dict.fromkeys(norm_schedules, os.environ.get("FLAGOS_P800_PREFILL_TUNED_EXPERT_GEMM") == "1")
    if os.environ.get("P800_PREFILL_EXPERT_GEMM_AB") == "1":
        expert_gemm = {"expert_gemm_control": False, "expert_gemm_tuned": True}
        norm_schedules = dict.fromkeys(expert_gemm, True)
        moe_schedules = dict.fromkeys(expert_gemm, (True, True))
    pack_meta = dict.fromkeys(norm_schedules, os.environ.get("FLAGOS_P800_PREFILL_REPAIR_PACK_META") == "1")
    if os.environ.get("P800_PREFILL_REPAIR_META_AB") == "1":
        pack_meta = {"repair_meta_control": False, "repair_meta_packed": True}
        norm_schedules = dict.fromkeys(pack_meta, True)
        moe_schedules = dict.fromkeys(pack_meta, (True, True))
        expert_gemm = dict.fromkeys(pack_meta, True)
    fast_plan = dict.fromkeys(norm_schedules, os.environ.get("FLAGOS_P800_PREFILL_REPAIR_FAST_PLAN") == "1")
    if os.environ.get("P800_PREFILL_FAST_REPAIR_PLAN_AB") == "1":
        fast_plan = {"repair_plan_control": False, "repair_plan_vectorized": True}
        norm_schedules = dict.fromkeys(fast_plan, True)
        moe_schedules = dict.fromkeys(fast_plan, (True, True))
        expert_gemm = dict.fromkeys(fast_plan, True)
        pack_meta = dict.fromkeys(fast_plan, True)
    exp_preset = dict.fromkeys(norm_schedules, os.environ.get("FLAGOS_P800_PREFILL_LONG_EXP_PRESET") == "1")
    if os.environ.get("P800_PREFILL_LONG_EXP_AB") == "1":
        assert len(norm_schedules) == 1, "Run one paired experiment at a time"
        exp_preset = {"long_exp_control": False, "long_exp_preset": True}
        norm_schedules = dict.fromkeys(exp_preset, next(iter(norm_schedules.values())))
        moe_schedules = dict.fromkeys(exp_preset, next(iter(moe_schedules.values())))
        expert_gemm = dict.fromkeys(exp_preset, next(iter(expert_gemm.values())))
        pack_meta = dict.fromkeys(exp_preset, next(iter(pack_meta.values())))
        fast_plan = dict.fromkeys(exp_preset, next(iter(fast_plan.values())))
    long_io = dict.fromkeys(norm_schedules, os.environ.get("FLAGOS_P800_PREFILL_LONG_IO") == "1")
    if os.environ.get("P800_PREFILL_LONG_IO_AB") == "1":
        assert len(norm_schedules) == 1 and next(iter(exp_preset.values()))
        long_io = {"long_io_control": False, "long_io_candidate": True}
        norm_schedules = dict.fromkeys(long_io, next(iter(norm_schedules.values())))
        moe_schedules = dict.fromkeys(long_io, next(iter(moe_schedules.values())))
        expert_gemm = dict.fromkeys(long_io, next(iter(expert_gemm.values())))
        pack_meta = dict.fromkeys(long_io, next(iter(pack_meta.values())))
        fast_plan = dict.fromkeys(long_io, next(iter(fast_plan.values())))
        exp_preset = dict.fromkeys(long_io, True)
    mixed_norm = dict.fromkeys(norm_schedules, os.environ.get("FLAGOS_P800_PREFILL_MIXED_SMEM_NORM") == "1")
    if os.environ.get("P800_PREFILL_MIXED_SMEM_NORM_AB") == "1":
        assert len(norm_schedules) == 1 and next(iter(norm_schedules.values()))
        mixed_norm = {"mixed_norm_control": False, "mixed_norm_candidate": True}
        norm_schedules = dict.fromkeys(mixed_norm, True)
        moe_schedules = dict.fromkeys(mixed_norm, next(iter(moe_schedules.values())))
        expert_gemm = dict.fromkeys(mixed_norm, next(iter(expert_gemm.values())))
        pack_meta = dict.fromkeys(mixed_norm, next(iter(pack_meta.values())))
        fast_plan = dict.fromkeys(mixed_norm, next(iter(fast_plan.values())))
        exp_preset = dict.fromkeys(mixed_norm, next(iter(exp_preset.values())))
        long_io = dict.fromkeys(mixed_norm, next(iter(long_io.values())))
    guarded_norm = dict.fromkeys(norm_schedules, os.environ.get("FLAGOS_P800_PREFILL_MIXED_GUARDED") == "1")
    if os.environ.get("P800_PREFILL_GUARDED_NORM_AB") == "1":
        assert len(norm_schedules) == 1 and next(iter(mixed_norm.values()))
        guarded_norm = {"guarded_norm_control": False, "guarded_norm_candidate": True}
        norm_schedules = dict.fromkeys(guarded_norm, next(iter(norm_schedules.values())))
        moe_schedules = dict.fromkeys(guarded_norm, next(iter(moe_schedules.values())))
        expert_gemm = dict.fromkeys(guarded_norm, next(iter(expert_gemm.values())))
        pack_meta = dict.fromkeys(guarded_norm, next(iter(pack_meta.values())))
        fast_plan = dict.fromkeys(guarded_norm, next(iter(fast_plan.values())))
        exp_preset = dict.fromkeys(guarded_norm, next(iter(exp_preset.values())))
        long_io = dict.fromkeys(guarded_norm, next(iter(long_io.values())))
        mixed_norm = dict.fromkeys(guarded_norm, True)
    long_workspace = dict.fromkeys(norm_schedules, os.environ.get("P800_PREFILL_LONG_WORKSPACE") == "1")
    if os.environ.get("P800_PREFILL_LONG_WORKSPACE_AB") == "1":
        assert len(norm_schedules) == 1
        long_workspace = {"long_workspace_control": False, "long_workspace_candidate": True}
        norm_schedules = dict.fromkeys(long_workspace, next(iter(norm_schedules.values())))
        moe_schedules = dict.fromkeys(long_workspace, next(iter(moe_schedules.values())))
        expert_gemm = dict.fromkeys(long_workspace, next(iter(expert_gemm.values())))
        pack_meta = dict.fromkeys(long_workspace, next(iter(pack_meta.values())))
        fast_plan = dict.fromkeys(long_workspace, next(iter(fast_plan.values())))
        exp_preset = dict.fromkeys(long_workspace, next(iter(exp_preset.values())))
        long_io = dict.fromkeys(long_workspace, next(iter(long_io.values())))
        mixed_norm = dict.fromkeys(long_workspace, next(iter(mixed_norm.values())))
        guarded_norm = dict.fromkeys(long_workspace, next(iter(guarded_norm.values())))
    use_long_paged_v = os.environ.get("P800_PREFILL_LONG_PAGED_V") == "1"
    paged_v_ab = os.environ.get("P800_PREFILL_LONG_PAGED_V_AB") == "1"
    page_ids_ab = os.environ.get("P800_PREFILL_PAGE_IDS_AB") == "1"
    repair_copy_ab = os.environ.get("P800_PREFILL_REPAIR_COPY_AB") == "1"
    mixed_expert_m_ab = os.environ.get("P800_PREFILL_MIXED_EXPERT_M_AB") == "1"
    assert sum((paged_v_ab, page_ids_ab, repair_copy_ab, mixed_expert_m_ab)) <= 1
    long_paged_v = dict.fromkeys(norm_schedules, use_long_paged_v)
    if paged_v_ab or page_ids_ab or repair_copy_ab or mixed_expert_m_ab:
        assert len(norm_schedules) == 1 and all(long_workspace.values())
        if paged_v_ab:
            long_paged_v = {"long_paged_v_control": False, "long_paged_v_candidate": True}
        elif page_ids_ab:
            long_paged_v = dict.fromkeys(("page_ids_control", "page_ids_candidate"), use_long_paged_v)
        elif repair_copy_ab:
            long_paged_v = dict.fromkeys(("repair_copy_control", "repair_copy_candidate"), use_long_paged_v)
        else:
            long_paged_v = dict.fromkeys(("mixed_expert_m_control", "mixed_expert_m_candidate"), use_long_paged_v)
        norm_schedules = dict.fromkeys(long_paged_v, next(iter(norm_schedules.values())))
        moe_schedules = dict.fromkeys(long_paged_v, next(iter(moe_schedules.values())))
        expert_gemm = dict.fromkeys(long_paged_v, next(iter(expert_gemm.values())))
        pack_meta = dict.fromkeys(long_paged_v, next(iter(pack_meta.values())))
        fast_plan = dict.fromkeys(long_paged_v, next(iter(fast_plan.values())))
        exp_preset = dict.fromkeys(long_paged_v, next(iter(exp_preset.values())))
        long_io = dict.fromkeys(long_paged_v, next(iter(long_io.values())))
        mixed_norm = dict.fromkeys(long_paged_v, next(iter(mixed_norm.values())))
        guarded_norm = dict.fromkeys(long_paged_v, next(iter(guarded_norm.values())))
        long_workspace = dict.fromkeys(long_paged_v, True)
    assert all(not val or long_workspace[name] for name, val in long_paged_v.items())
    page_reuse = dict.fromkeys(norm_schedules, os.environ.get("P800_PREFILL_PAGE_IDS") == "1")
    if page_ids_ab:
        page_reuse = {"page_ids_control": False, "page_ids_candidate": True}
    copy_blocks = dict.fromkeys(norm_schedules, int(os.environ.get("P800_PREFILL_REPAIR_COPY_BLOCK", "4096")))
    if repair_copy_ab:
        copy_blocks = {"repair_copy_control": 4096, "repair_copy_candidate": 8192}
    mixed_expert_m = dict.fromkeys(norm_schedules, os.environ.get("FLAGOS_P800_PREFILL_MIXED_EXPERT_M") == "1")
    if mixed_expert_m_ab:
        mixed_expert_m = {"mixed_expert_m_control": False, "mixed_expert_m_candidate": True}
    fused_range = dict.fromkeys(norm_schedules, os.environ.get("P800_PREFILL_FUSED_RANGE") == "1")
    if os.environ.get("P800_PREFILL_FUSED_RANGE_AB") == "1":
        assert len(norm_schedules) == 1 and all(mixed_expert_m.values())
        new_names = ("scale_guard_control", "scale_guard_fused")
        tables = (norm_schedules, moe_schedules, expert_gemm, pack_meta, fast_plan,
                  exp_preset, long_io, mixed_norm, guarded_norm, long_workspace,
                  long_paged_v, page_reuse, copy_blocks, mixed_expert_m)
        for table in tables:
            (value,) = table.values()
            table.clear()
            table.update(dict.fromkeys(new_names, value))
        fused_range = dict(zip(new_names, (False, True), strict=True))
    report["prefill_fused_range_guard"] = fused_range
    report["prefill_mixed_expert_m"] = mixed_expert_m
    report["prefill_repair_copy_block"] = copy_blocks
    report["prefill_page_ids_reuse"] = page_reuse
    if page_ids_ab:
        assert rpc(engine, "check_p800_prefill_page_reuse") == [1]
    report["prefill_long_paged_v"] = long_paged_v
    report["prefill_long_workspace"] = long_workspace
    report["prefill_guarded_norm"] = guarded_norm
    report["prefill_mixed_smem_norm"] = mixed_norm
    report["prefill_long_io"] = long_io
    report["prefill_long_exp_preset"] = exp_preset
    report["prefill_fast_repair_plan"] = fast_plan
    report["prefill_repair_meta"] = pack_meta
    report["prefill_tuned_expert_gemm"] = expert_gemm
    report["prefill_moe_schedule"] = moe_schedules
    norm_modes = dict.fromkeys(norm_schedules, (True, True))
    report["prefill_norm_residual_pipeline"] = norm_schedules
    policies = dict.fromkeys(norm_modes, (64, 192, False, 0))
    from pv_features import PEAK_MASS, JOIN_SHORT, TOKEN_LONG
    token_major = active if TOKEN_LONG else (8192, 16384)
    masses=dict.fromkeys(policies, PEAK_MASS)
    from pv_features import PREFIX_SAMPLE
    prefix_direct = PREFIX_SAMPLE == 2
    arms = {name:dict(short_keys=cfg[0],history_keys=cfg[1],compensate=cfg[2],
                      vector_buckets=True, contiguous_guard=True, grouped_range=True,
                      overlap_writeback=active,peak_mass=masses[name],
                      peak_context_counts=selected_peaks,
                      packed_guard_contexts=(8192,16384), vector_guard=True,
                      relative_mask_contexts=(8192,16384),
                      resident_workspace_contexts=active if long_workspace[name] else (8192,16384),
                      certified_v_gain_contexts=active if long_paged_v[name] else (8192,16384),
                      query_layout_contexts=token_major,
                      strided_repair_contexts=token_major,
                      direct_query_contexts=((8192,16384) if prefix_direct else ()), paired_v_contexts=(8192,16384),
                      paged_contexts=active if long_paged_v[name] else (8192,16384), normalize_contexts=active if long_io[name] else (8192,16384),
                      vector_q_contexts=token_major,
                      event_contexts=(8192,16384), early_contexts=(8192,16384),
                      history_extra=cfg[3],warmup=[],samples=[])
            for name,cfg in policies.items()}
    report["attention_policies"] = arms
    names = tuple(policies)

    def set_policy(name, *, verify_guard=False):
        mode = int(fused_range[name]) * (2 if verify_guard else 1)
        assert rpc(engine, "set_p800_scale_range_guard", mode) == [0]
        assert rpc(engine, "set_p800_prefill_swiglu", True) == [0]
        assert rpc(engine, "set_p800_prefill_rmsnorm", *norm_modes[name],
                   norm_schedules[name], mixed_norm[name], guarded_norm[name]) == [0]
        assert rpc(engine, "set_p800_prefill_moe_schedule", *moe_schedules[name]) == [0]
        assert rpc(engine, "set_p800_prefill_tuned_expert_gemm", expert_gemm[name]) == [0]
        assert rpc(engine, "set_p800_prefill_mixed_expert_m", mixed_expert_m[name]) == [0]
        assert rpc(engine, "set_p800_prefill_repair_meta", pack_meta[name]) == [0]
        assert rpc(engine, "set_p800_prefill_fast_repair_plan", fast_plan[name]) == [0]
        assert rpc(engine, "set_p800_prefill_long_exp_preset", exp_preset[name]) == [0]
        assert rpc(engine, "set_p800_prefill_long_tail_cost_order", long_io[name]) == [0]
        assert rpc(engine,"set_p800_sample_policy",*policies[name]) == [0]
        assert rpc(engine,"set_p800_vector_buckets",True) == [0]
        assert rpc(engine,"set_p800_grouped_guard",True,True) == [0]
        assert rpc(engine,"set_p800_packed_guard",arms[name]["packed_guard_contexts"],arms[name]["vector_guard"]) == [0]
        assert rpc(engine,"set_p800_overlap_writeback",arms[name]["overlap_writeback"]) == [0]
        assert rpc(engine,"set_p800_relative_mask",arms[name]["relative_mask_contexts"]) == [0]
        assert rpc(engine,"set_p800_resident_workspace",arms[name]["resident_workspace_contexts"]) == [0]
        assert rpc(engine,"set_p800_v_gain_contexts",arms[name]["certified_v_gain_contexts"]) == [0]
        assert rpc(engine,"set_p800_query_layout",arms[name]["query_layout_contexts"]) == [0]
        assert rpc(engine,"set_p800_strided_repair",arms[name]["strided_repair_contexts"]) == [0]
        assert rpc(engine,"set_p800_direct_query",arms[name]["direct_query_contexts"]) == [0]
        assert rpc(engine,"set_p800_paired_v_staging",arms[name]["paired_v_contexts"]) == [0]
        assert rpc(engine,"set_p800_pv_io",arms[name]["paged_contexts"],arms[name]["normalize_contexts"]) == [0]
        assert rpc(engine, "set_p800_prefill_page_reuse", page_reuse[name]) == [0]
        assert rpc(engine,"set_p800_prefill_event_q",arms[name]["event_contexts"],arms[name]["vector_q_contexts"],arms[name]["early_contexts"]) == [0]
        assert rpc(engine,"set_p800_peak_calibration",arms[name]["peak_context_counts"],masses[name]) == [0]

    def audited_sample(name, index, *, verify_guard=False):
        assert rpc(engine,"reset_p800_direct_query_audit") == [0]
        assert rpc(engine,"reset_p800_paired_v_audit") == [0]
        assert rpc(engine,"reset_p800_pv_io_audit") == [0]
        assert rpc(engine,"reset_p800_prefill_event_audit") == [0]
        assert rpc(engine, "reset_p800_prefill_boundary_norm") == [0]
        assert rpc(engine, "set_p800_prefill_repair_copy_block", copy_blocks[name]) == [0]
        row = paired_sample(index)
        ((block, repair_calls, windows),) = rpc(engine, "read_p800_prefill_repair_copy_block")
        counts = row["audit"]["portable_prefill_dispatch"]
        expected = {context: calls for context in active
                    if (calls := counts.get(f"prefill_compact_fallback_{context}", 0))}
        assert block == copy_blocks[name] and repair_calls == expected, (name, block, repair_calls, expected)
        assert windows.keys() == repair_calls.keys()
        assert all(windows[context] >= calls for context, calls in repair_calls.items())
        row["prefill_repair_copy"] = {"block": block, "calls": repair_calls, "windows": windows}
        (meta_calls,) = rpc(engine, "read_p800_prefill_repair_meta")
        assert meta_calls == (sum(repair_calls.values()) if pack_meta[name] else 0), (name, meta_calls)
        row["prefill_repair_meta_calls"] = meta_calls
        (plan_calls,) = rpc(engine, "read_p800_prefill_fast_repair_plan")
        assert plan_calls == (192 if fast_plan[name] else 0), (name, plan_calls)
        row["prefill_fast_repair_plan_calls"] = plan_calls
        (exp_calls,) = rpc(engine, "read_p800_prefill_long_exp_preset")
        expected_exp_calls = {24576: 144, 32768: 144} if exp_preset[name] else {}
        assert exp_calls == expected_exp_calls, (name, exp_calls)
        row["prefill_long_exp_native_launches"] = exp_calls
        (calibration_calls,) = rpc(engine, "read_p800_prefill_calibration_pipeline")
        use_pipeline = os.environ.get("FLAGOS_P800_PREFILL_CALIBRATION_PIPELINE") == "1"
        assert calibration_calls == ({24576: 48, 32768: 48} if use_pipeline else {}), calibration_calls
        row["prefill_calibration_pipeline_calls"] = calibration_calls
        (order_calls,) = rpc(engine, "read_p800_prefill_long_tail_cost_order")
        assert order_calls == (144 if long_io[name] else 0), (name, order_calls)
        row["prefill_long_tail_order_launches"] = order_calls
        (boundary_norm_calls,) = rpc(engine, "read_p800_prefill_boundary_norm")
        use_boundary = os.environ.get("FLAGOS_P800_PREFILL_BOUNDARY_NORM") == "1"
        if use_boundary:
            assert boundary_norm_calls.get("int8_no_residual") == 4, boundary_norm_calls
        else:
            assert not boundary_norm_calls, boundary_norm_calls
        row["prefill_boundary_norm_calls"] = boundary_norm_calls
        (sdnn_calls,) = rpc(engine, "get_p800_prefill_swiglu_dispatch")
        (fused_gate,) = rpc(engine, "read_p800_paired_gate")
        expected_separate = 192 - fused_gate["calls"] + fused_gate["bit_exact_checks"]
        assert sdnn_calls == expected_separate, (name, sdnn_calls, fused_gate)
        row["sdnn_prefill_swiglu_calls"] = sdnn_calls
        ((gather_calls, norm_calls, head_calls),) = rpc(engine, "get_p800_prefill_rmsnorm_dispatch")
        expected_norm, expected_head = norm_modes[name]
        pipelined_heads = os.environ.get("FLAGOS_P800_PREFILL_HEAD_NORM_PIPELINE") == "1"
        head_count = row["audit"]["portable_prefill_dispatch"].get("prefill_head_norm_pipeline", 0)
        assert head_count == (384 if pipelined_heads else 0), row["audit"]
        row["prefill_head_norm_pipeline_capture"] = head_count
        expected_predicated = 384 * expected_head * (not pipelined_heads)
        assert (gather_calls, norm_calls, head_calls) == (380, 380 * expected_norm, expected_predicated), (
            name, gather_calls, norm_calls, head_calls
        )
        row["gather_rmsnorm_calls"] = gather_calls
        row["predicated_rmsnorm_calls"] = norm_calls
        row["predicated_head_norm_calls"] = head_calls
        (pipeline_calls,) = rpc(engine, "get_p800_prefill_residual_pipeline_calls")
        assert pipeline_calls == (380 if norm_schedules[name] and not mixed_norm[name] else 0), (name, pipeline_calls)
        (mixed_calls,) = rpc(engine, "get_p800_prefill_mixed_smem_norm_calls")
        assert mixed_calls == (380 if mixed_norm[name] else 0), (name, mixed_calls)
        row["residual_pipeline_norm_calls"] = pipeline_calls
        row["mixed_smem_norm_calls"] = mixed_calls
        (guard_calls,) = rpc(engine, "get_p800_prefill_guarded_norm_calls")
        assert guard_calls == (380 if guarded_norm[name] else 0), (name, guard_calls)
        row["guarded_norm_calls"] = guard_calls
        (moe_calls,) = rpc(engine, "get_p800_prefill_moe_schedule")
        assert tuple(moe_calls) == tuple(192 * int(mode) for mode in moe_schedules[name]), (name, moe_calls)
        row["prefill_moe_schedule_calls"] = moe_calls
        (matmul_calls,) = rpc(engine, "read_p800_prefill_tuned_expert_gemm")
        (down_dispatch,) = rpc(engine, "configure_p800_long_stripes", "read_down")
        expected_gate_up = 192 * int(expert_gemm[name])
        native_down = down_dispatch["calls"]
        assert native_down in (0, 192), (name, down_dispatch)
        expected_down = expected_gate_up if native_down == 0 else 0
        (gate_dispatch,) = rpc(engine, "read_p800_resident_gate")
        assert gate_dispatch["calls"] in (0,192),gate_dispatch
        expected_stock_gate=(expected_gate_up-gate_dispatch["calls"]+gate_dispatch["checks"]
                             -fused_gate["calls"]+fused_gate["bit_exact_checks"])
        assert tuple(matmul_calls) == (expected_stock_gate,expected_down), (
            name, matmul_calls, down_dispatch, gate_dispatch
        )
        row["prefill_tuned_expert_gemm_calls"] = matmul_calls
        ((calls, tails),) = rpc(engine, "read_p800_prefill_mixed_expert_m")
        assert calls == (192 if mixed_expert_m[name] else 0), (name, calls, tails)
        (bounded_routes,) = rpc(engine, "read_p800_bounded_routes")
        row["bounded_routes"] = bounded_routes
        if bounded_routes["calls"]:
            assert bounded_routes["calls"] == calls and tails == 0, (bounded_routes, calls, tails)
            row["prefill_mixed_expert_m"] = {"calls": calls, "tail_tiles": None, "saved_rows": None}
        else:
            assert (0 < tails <= calls * 128) if calls else tails == 0, (name, calls, tails)
            row["prefill_mixed_expert_m"] = {"calls": calls, "tail_tiles": tails, "saved_rows": 64 * tails}
        (persisted,)=rpc(engine,"read_p800_prefill_event_audit")
        expected_events=dict.fromkeys(arms[name]["event_contexts"],48)
        assert persisted==expected_events,(name,persisted,expected_events)
        row["persistent_event_launches"]=persisted
        (early,)=rpc(engine,"read_p800_early_kv_audit")
        expected_early=dict.fromkeys(arms[name]["early_contexts"],48)
        assert early==expected_early,(name,early,expected_early)
        row["early_kv_launches"]=early
        (normalized,) = rpc(engine,"read_p800_pv_io_audit")
        expected_norm=dict.fromkeys(arms[name]["normalize_contexts"],48)
        assert normalized == expected_norm, (name,normalized,expected_norm)
        row["fused_normalize_launches"]=normalized
        (paired_v,) = rpc(engine,"read_p800_paired_v_audit")
        expected_v = {context:48 for context in arms[name]["paired_v_contexts"]
                      if context not in arms[name]["paged_contexts"]}
        assert paired_v == expected_v, (name, paired_v, expected_v)
        row["paired_v_native_launches"] = paired_v
        (direct_query,) = rpc(engine,"read_p800_direct_query_audit")
        expected = dict.fromkeys(arms[name]["direct_query_contexts"],48)
        assert direct_query == expected, (name, direct_query, expected)
        row["direct_query_native_launches"] = direct_query
        stats = row["audit"]["portable_prefill_dispatch"]
        vector_o = os.environ.get("FLAGOS_P800_PREFILL_O_ACT_VECTOR") == "1"
        assert stats.get("prefill_o_activation_vector", 0)==(192 if vector_o else 0), stats
        short_keys, history_keys, compensate, history_extra = policies[name]
        assert stats["prefill_compact_first_shift_8"]==48, stats
        assert stats.get("prefill_compact_long_first",0)==144,stats
        for context in active:
            peaks=dict(arms[name]["peak_context_counts"])
            count=peaks.get(context,short_keys if context==8192 else history_keys)
            assert stats.get(f"prefill_peak_calibration_{context}",0)==(48 if context in peaks else 0),stats
            from pv_features import direct_heads
            direct_order=sum(direct_heads(j) for j in range(48)) if context in (24576,32768) else 0
            assert stats.get(f"prefill_compact_vector_buckets_{context}",0)==48-direct_order,stats
            assert stats.get(f"prefill_direct_head_order_{context}",0)==direct_order,stats
            assert stats.get(f"prefill_contiguous_guard_{context}",0)==(48 if context in (8192,16384) else 0),stats
            assert stats.get(f"prefill_vector_qpack_{context}",0)==(48 if context in arms[name]["vector_q_contexts"] else 0),stats
            page_checks = stats.get(f"prefill_page_ids_check_{context}", 0)
            page_hits = stats.get(f"prefill_page_ids_reuse_{context}", 0)
            assert page_checks + page_hits == 48, (name, context, page_checks, page_hits)
            assert page_checks >= 1 and (page_reuse[name] or page_hits == 0), (name, context, page_checks, page_hits)
            paged_hits = stats.get(f"prefill_direct_paged_v_{context}", 0)
            certified_hits = stats.get(f"prefill_certified_v_gain_{context}", 0)
            if context >= 24576 and long_paged_v[name]:
                assert 0 <= paged_hits <= 48 and paged_hits == certified_hits, (name, context, paged_hits, certified_hits)
            else:
                assert paged_hits == (48 if context in arms[name]["paged_contexts"] else 0), stats
                assert certified_hits == (48 if context in arms[name]["certified_v_gain_contexts"] else 0), stats
            assert stats.get(f"prefill_packed_guard_{context}",0)==(48 if context in arms[name]["packed_guard_contexts"] else 0),stats
            assert stats.get(f"prefill_vector_guard_{context}",0)==(48 if context in arms[name]["packed_guard_contexts"] and arms[name]["vector_guard"] else 0),stats
            assert stats.get(f"prefill_relative_mask_{context}",0)==(48 if context in arms[name]["relative_mask_contexts"] else 0),stats
            assert stats.get(f"prefill_resident_workspace_{context}",0)==(48 if context in arms[name]["resident_workspace_contexts"] else 0),stats
            expected_layout=48 if context in arms[name]["query_layout_contexts"] else 0
            assert stats.get(f"prefill_token_major_q_{context}",0)==expected_layout,stats
            expected_bank = expected_layout if context in (8192, 16384) else 0
            assert stats.get(f"prefill_bank_anchor_{context}", 0) == expected_bank, stats
            if context in (8192, 16384):
                assert stats.get(f"prefill_fused_kv_pages_{context}", 0) == 48 * JOIN_SHORT, stats
            expected_repair=stats.get(f"prefill_compact_fallback_{context}",0) if context in arms[name]["strided_repair_contexts"] else 0
            assert stats.get(f"prefill_strided_repair_{context}",0)==expected_repair,stats
            assert stats.get(f"prefill_grouped_range_{context}",0)==48,stats
            assert stats.get(f"prefill_fused_scale_guard_{context}", 0) == 48 * fused_range[name], stats
            assert stats.get(f"prefill_checked_scale_guard_{context}", 0) == 48 * (fused_range[name] and verify_guard), stats
            assert stats.get(f"prefill_overlap_writeback_{context}",0)==(48 if context in arms[name]["overlap_writeback"] else 0),stats
            assert stats[f"prefill_compact_samples_{context}_{count}"]==48, stats
            assert stats.get(f"prefill_compact_rebase_{context}",0)==(48 if compensate and context>8192 and count<192 else 0),stats
        assert stats[f"prefill_compact_history_extra_{history_extra}"]==144,stats
        return row

    (name,) = names
    router_mode = os.environ["P800_ROUTER_MODE"]

    def router_sample(index, *, verify_guard=False):
        set_policy(name, verify_guard=verify_guard)
        assert rpc(engine, "set_p800_vocab_layout", "packed") == [0]
        row = audited_sample(name, index, verify_guard=verify_guard)
        row["vocab"] = rpc(engine, "read_p800_vocab_layout", 127)[0]
        row["router"] = rpc(engine, "read_p800_router_projection")[0]
        assert row["router"]["mode"] == router_mode
        return row

    report["router_mode"] = router_mode
    if router_mode == "verify":
        row = router_sample(0, verify_guard=True)
        report["router_validation"] = row["router"]
        report["samples"] = [row]
        print("ROUTER_LIVE_VALIDATION", row["router"], flush=True)
    else:
        def metadata_sample(mode, index, *, verify_guard=False):
            assert rpc(engine, "set_decode_metadata_reuse", mode) == [0]
            row = router_sample(index, verify_guard=verify_guard)
            (counts,) = rpc(engine, "read_decode_metadata_reuse")
            assert counts.get("steps") == 127, counts
            if mode == "reuse":
                assert counts.get("reuse_query_start_loc", 0) == 126, counts
            else:
                assert counts.get("packet_steps", 0) == 126, counts
            if mode == "verify_packet":
                assert counts.get("packet_verified") == 126, counts
            row["decode_metadata_reuse_mode"] = mode
            row["decode_metadata_reuse_counts"] = counts
            return row

        assert rpc(engine, "install_p800_attention_metadata") == [0]

        print("BASELINE_ENGINE_READY_FOR_AB", flush=True)

        def k512_sample(mode, index, *, verify_guard=False, verify_keys=False,
                        paired_gate_mode="stock"):
            assert rpc(engine,"set_p800_paired_gate",paired_gate_mode) == [0]
            fused = True
            active_gate = True
            gate_mode = "verify" if active_gate and verify_keys else "resident" if active_gate else "stock"
            assert rpc(engine, "set_p800_resident_gate", gate_mode) == [0]
            output_mode = "verify" if verify_keys else "direct" if fused else "stock"
            assert rpc(engine, "set_p800_prefill_direct_output", output_mode) == [0]
            assert rpc(engine, "set_p800_prefill_norm_schedule", True) == [0]
            history_mode = "k512_sram_down_wide_history" if mode == "wide_history" else "k512_sram_down"
            assert rpc(engine, "configure_p800_long_stripes", history_mode) == [0]
            assert rpc(engine, "configure_p800_swiglu_row_pairs", True) == [0]
            assert rpc(engine, "set_p800_sorted_route_mode", "sorted") == [0]
            assert rpc(engine, "set_p800_attention_metadata", "fast") == [0]
            assert rpc(engine, "set_p800_prefill_route_sort", "int8") == [0]
            key_mode = "verify_fused" if verify_keys else "fused" if fused else "stock"
            assert rpc(engine, "set_p800_resident_k_mode", key_mode) == [0]
            row=metadata_sample("packet", index, verify_guard=verify_guard)
            (calls,)=rpc(engine, "configure_p800_long_stripes", "read")
            assert calls == {24576:96,32768:96}, calls
            (binaries,) = rpc(engine, "configure_p800_long_stripes", "read_history_binaries")
            expected_binary = (
                "p800_history_640_depth3" if mode == "wide_history"
                else "p800_compact_k512_compact_scale_overlap"
            )
            assert binaries == {24576:expected_binary,32768:expected_binary}, binaries
            row["long_history_binaries"] = binaries
            import hashlib
            from pathlib import Path as BinaryPath
            (loaded,) = rpc(engine, "configure_p800_long_stripes", "read_history_sha256")
            expected = hashlib.sha256((BinaryPath(__file__).parent / "long_variant" /
                                       (expected_binary + ".xpubin")).read_bytes()).hexdigest()
            if loaded != {24576: expected, 32768: expected}:
                raise RuntimeError(f"wrong history kernel: {loaded}")
            row["long_history_sha256"] = loaded
            (sort,)=rpc(engine, "read_p800_prefill_route_sort")
            assert sort == {"int8":192}, sort
            assert row["audit"]["graph_replays"] == 127
            row["long_mixed_launches"]=calls
            row["prefill_route_sort"]=sort
            row["k512_schedule"]=mode
            (down,) = rpc(engine,"configure_p800_long_stripes","read_down")
            assert down["calls"] == 192 and down["layers"] == 48 and down["scale_packs"] == 48, down
            assert down["verified_prefixes"] == (192 if not report["warmup"] else 0), down
            (paired_calls,) = rpc(engine, "read_p800_swiglu_row_pairs")
            assert paired_calls == (0 if paired_gate_mode == "candidate" else 192), (mode, paired_calls)
            (norm_calls,) = rpc(engine, "read_p800_prefill_norm_schedule")
            assert norm_calls == 380, (mode, norm_calls)
            row["scheduled_norm_calls"] = norm_calls
            dispatch = row["audit"]["portable_prefill_dispatch"]
            from pv_features import RECENT, RECENT_MASK, PAGE_GAIN, POLICY, COUNT, direct_heads, layer_budget, pairing, decoded_budgets
            from pv_features import MERGE
            if MERGE:
                hits={ctx:dispatch.get(f"prefill_pv_merge_{ctx}",0) for ctx in (8192,16384,24576,32768)}
                # Only the packed repair route is eligible. The stock
                # preheat intentionally does not always use this route.
                for ctx,hits_here in hits.items():
                    if hits_here or row.get("projection_arm")=="candidate":
                        assert hits_here==dispatch.get(f"prefill_compact_fallback_{ctx}",0)
                row["repair_merges"]=hits
                import pv_features as pv
                if getattr(pv,"TARGETED",0):
                    selected={ctx:dispatch.get(f"prefill_pv_targeted_{ctx}",0) for ctx in (24576,32768)}
                    assert all(0<=n<=hits[ctx] for ctx,n in selected.items())
                    row["repair_targeted"]=selected
                    if getattr(pv,"BIND_ROWS",0):
                        assert all(dispatch.get(f"prefill_bound_repairs_{ctx}",0)==hits_here
                                   for ctx,hits_here in selected.items())
            if MERGE and getattr(pv,"GUARD_OVERLAP",0):
                for ctx in (8192,16384,24576,32768):
                    assert dispatch.get(f"prefill_early_flag_copy_{ctx}",0)==48
            row["pv_dispatch"] = {}
            for c in (24576,32768):
                observed=dispatch.get(f"prefill_prefix_gain_{c}",0)
                assert observed == 48*PAGE_GAIN, (c,observed)
                limits=[]
                if POLICY:
                    for l in range(48):
                        assert dispatch.get(f"prefill_pv_budget_{c}_{l}",0)==1, (c,l)
                        limits.append(list(layer_budget(l)) if POLICY>=16 else [min(m,COUNT) if COUNT else m for m in layer_budget(l)])
                row["pv_dispatch"][c]=dict(page_gain=observed, per_layer=limits, direct_heads=[j for j in range(48) if direct_heads(j)],policy=POLICY)
                if MERGE:
                    row["pv_dispatch"][c]["merge"]=MERGE
                    if getattr(pv,"TARGETED",0):
                        row["pv_dispatch"][c]["targeted"]=pv.TARGETED
                        if getattr(pv,"BIND_ROWS",0):
                            row["pv_dispatch"][c]["bind_rows"]=1
                            if getattr(pv,"GUARD_OVERLAP",0):
                                row["pv_dispatch"][c]["guard_overlap"]=1
                if POLICY>=16:
                    from pv_features import intervals
                    row["pv_dispatch"][c]["layout"]="window12x2"
                    assert all(len(intervals(l,c))==4 for l in range(48))
                if POLICY in (11,12,14):
                    row["pv_dispatch"][c]["head_panels"]=[decoded_budgets(l) for l in range(48)]
                    row["pv_dispatch"][c]["transposed_layers"]=[l for l in range(48) if pairing(l,int(c))]
            expected = (RECENT_MASK.bit_count() if RECENT_MASK else 48) if RECENT else 0
            row["refined_layers"] = {}
            for ctx in (16384, 24576, 32768):
                actual = dispatch.get(f"prefill_refined_peak_{ctx}",0)
                assert actual == expected, (ctx, actual, expected)
                row["refined_layers"][ctx] = actual
            fused_audit = {}
            for ctx in (24576, 32768):
                calls = dispatch.get(f"prefill_fused_kv_pages_{ctx}", 0)
                skipped = dispatch.get(f"prefill_k_redundant_copy_elided_{ctx}", 0)
                checked = dispatch.get(f"prefill_fused_kv_checked_{ctx}", 0)
                assert calls == skipped == 48 * fused, (mode, ctx, calls, skipped)
                assert checked == 48 * verify_keys, (mode, ctx, checked)
                fused_audit[ctx] = dict(fused=calls, skipped_copy=skipped, verified=checked)
            row["fused_kv_page_calls"] = fused_audit
            (output_calls,) = rpc(engine, "read_p800_prefill_direct_output")
            from pv_features import SHORT_SCATTER
            wanted = {24576:48,32768:48}
            if SHORT_SCATTER:
                wanted.update({8192:48,16384:48})
            assert output_calls["calls"] == (wanted if fused else {}), output_calls
            assert output_calls["checked"] == (wanted if verify_keys else {}), output_calls
            row["direct_output_calls"] = output_calls
            row["swiglu_row_pairs"] = paired_calls
            row["mixed_sram_down"] = down
            (gate,) = rpc(engine, "read_p800_resident_gate")
            assert gate["calls"] == (192 if active_gate and paired_gate_mode != "candidate" else 0), gate
            assert gate["checks"] == (192 if active_gate and verify_keys else 0), gate
            if active_gate:
                assert gate["packed_layers"] == 48, gate
            row["resident_gate"] = gate
            (dispatch,) = rpc(engine, "read_p800_paired_gate")
            assert dispatch["calls"] == (0 if paired_gate_mode == "stock" else 192), dispatch
            assert dispatch["bit_exact_checks"] == (192 if paired_gate_mode == "verify" else 0), dispatch
            row["paired_gate"] = dispatch
            return row

        (capture_qk,) = rpc(engine, "read_p800_qk_pipeline_capture")
        staged = os.environ.get("FLAGOS_P800_DECODE_QK_PIPELINE") == "1"
        assert capture_qk["fp16"] >= 48, capture_qk
        assert capture_qk["staged"] == (capture_qk["fp16"] if staged else 0), capture_qk
        report["qk_pipeline_capture"] = capture_qk
        import pv_features as active_features
        if active_features.DECODE_COUNTS:
            assert os.environ.get("FLAGOS_P800_NATIVE_DECODE_PAGE_COUNTS")=="1"
            report["decode_native_counts"]=capture_qk["staged"]//48
        if active_features.DECODE_LIVE:
            (live,) = rpc(engine,"read_p800_live_decode_capture")
            assert live["mode"]==active_features.DECODE_LIVE
            assert live["pairs"]==(live["calls"] if live["plan"][0]=="dense2" else 0)
            assert live["bridge"]==live["calls"]==capture_qk["staged"],live
            assert live["plans"]==live["counts"] and live["plans"]*48==live["calls"],live
            report["live_decode_capture"]=live
            print("P800_ACTIVE_GRAPH",live,flush=True)
        print("P800_QK_PIPELINE_CAPTURE", capture_qk, flush=True)
        def projection_sample(arm, index, *, trace=False, projection_mode="candidate",
                              paired_gate_mode="candidate", verify_routes=False):
            use_sram_norm = paired_gate_mode == "candidate"
            assert rpc(engine, "set_p800_sram_norm_codes", use_sram_norm) == [0]
            assert rpc(engine, "set_p800_write_slot_reuse", use_sram_norm) == [0]
            route_mode = ("verify" if verify_routes else "candidate") if arm == "candidate" else "stock"
            assert rpc(engine, "set_p800_bounded_routes", route_mode) == [0]
            assert rpc(engine, "set_p800_prefill_projection", projection_mode, trace) == [0]
            if trace:
                print("P800_QSCALE_ARM_ENTER", arm, flush=True)
            row = k512_sample("wide_history", index, paired_gate_mode=paired_gate_mode)
            (sram_norm_calls,) = rpc(engine,"read_p800_sram_norm_codes")
            assert sram_norm_calls == (380 if use_sram_norm else 0), (arm, sram_norm_calls)
            row["sram_norm_calls"] = sram_norm_calls
            (slot_checks,) = rpc(engine, "read_p800_write_slot_reuse")
            wanted = {"checks":4, "hits":188} if use_sram_norm else {"checks":192, "hits":0}
            assert slot_checks == wanted, (arm, slot_checks)
            row["write_slot_checks"] = slot_checks
            expected_routes = {"calls":192 if arm == "candidate" else 0, "checks":192 if verify_routes else 0}
            assert row["bounded_routes"] == expected_routes, (arm, row["bounded_routes"])
            (projections,) = rpc(engine, "read_p800_prefill_projection")
            expected = {"qkv": 192, "o": 192, "qscale": 192} if projection_mode != "stock" else {}
            assert projections["calls"] == expected, (arm, projections)
            assert projections["checks"] == {}, (arm, projections)
            if projection_mode != "stock":
                assert projections["scaled_layers"] == 48, projections
            row["projection"] = projections
            row["projection_arm"] = arm
            return row

        if natural:
            from holdout_runner import evaluate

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
                return projection_sample("candidate", max(0, index))

            return evaluate(engine, args, rpc, report, prompt, ask)

        report["warmup"] = [projection_sample("stock", 0, trace=True, projection_mode="stock",
                                               paired_gate_mode="stock")]
        report["warmup"].append(projection_sample("stock", 1, trace=True, paired_gate_mode="stock"))
        report["warmup"].append(projection_sample("stock", 2))
        report["warmup"].append(projection_sample("candidate", 0))
        (slot_audit,) = rpc(engine, "check_p800_write_slot_reuse")
        assert slot_audit["status"] == "ok", slot_audit
        report["write_slot_audit"] = slot_audit
        (route_cases,) = rpc(engine, "check_p800_bounded_routes")
        report["bounded_route_cases"] = route_cases
        print("P800_QSCALE_BOTH_WARMUPS_DONE", route_cases, flush=True)

        # With 260 physical pages this allocator cycles through four orders.
        # The physical reduction changes floating-point summation order. Compare
        # every order before timing, with no remap and no outcome-based retries.
        refs, checks = [], []
        for slot in range(4):
            assert rpc(engine, "begin_route_layout_audit", "record", slot) == [0]
            projection_sample("stock", 0)
            (ref,) = rpc(engine, "finish_route_layout_audit")
            assert ref["logits"]["rows"] == 128
            refs.append(ref)
        assert len({r["page_order_sha256"] for r in refs}) == 4, refs
        for slot in range(4):
            assert rpc(engine, "begin_route_layout_audit", "compare_fast", slot) == [0]
            verification = projection_sample("candidate", 0, verify_routes=True)
            (check,) = rpc(engine, "finish_route_layout_audit")
            assert check["page_order_sha256"] == refs[slot]["page_order_sha256"], check
            delta = check["logits"]
            assert delta["rows"] == 128 and delta["different_logit_rows"] == 0, delta
            assert delta["different_argmax_rows"] == [] and delta["max_relative_l2"] == 0, delta
            check["routes"] = verification["bounded_routes"]
            checks.append(check)
            print("P800_PREFILL_PROJECTION_CHECK", slot, check, flush=True)
        report["decode_logits"] = refs[0]["logits"]
        report["sram_norm_logit_audit_calls"] = verification["sram_norm_calls"]
        report["bounded_route_model_audit"] = verification["bounded_routes"]
        report["projection_logits"] = checks[0]["logits"]
        report["layout_proof"] = dict(stock=refs, candidate=checks)
        assert rpc(engine, "set_p800_logit_audit", "disabled") == [0]

        for index in range(args.repeats):
            order = ("stock", "candidate") if index % 2 == 0 else ("candidate", "stock")
            for arm in order:
                row = projection_sample(arm, index)
                report["samples"].append(row)
                print("P800_PREFILL_PROJECTION_SAMPLE", index, arm,
                      row["prefill_s"], row["decode_s"], row["wall_s"], flush=True)
                publish(args.output, report)
    report["median"] = {key: median(row[key] for row in report["samples"]) for key in METRICS}
    (workspace_cache,) = rpc(engine,"read_p800_resident_workspace")
    workspace_contexts = {c for a in arms.values() for c in a["resident_workspace_contexts"]}
    compact_contexts = workspace_contexts & {24576, 32768}
    allocations = workspace_cache["allocations"]
    expected_layouts = {(c, c in compact_contexts) for c in workspace_contexts}
    if "prefill_sram_down_arms" in report:
        assert hot_workspace_before["misses"] == workspace_cache["misses"], (hot_workspace_before,workspace_cache)
    found = {(row[0],row[3]) for row in allocations}
    assert expected_layouts <= found <= expected_layouts | {(c,False) for c in compact_contexts}, allocations
    assert workspace_cache["misses"] == len(allocations), workspace_cache
    assert workspace_cache["currsize"] == len({tuple(row) for row in allocations}), workspace_cache
    assert workspace_cache["hits"] >= 94, workspace_cache
    report["workspace_cache"]=workspace_cache
    if os.environ.get("P800_DECODE_NORM_FIXTURES") == "1":
        (fixtures,) = rpc(engine, "validate_p800_decode_rmsnorm_fixtures")
        report["decode_rmsnorm_live_fixtures"] = fixtures
    report["completed"]=True
    publish(args.output,report)
    print("RESIDENT_SCALE_MODEL_COMPLETE",resident,report["median"],flush=True)


if __name__ == "__main__":
    main()
