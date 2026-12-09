"""Use the established full-request checks for an explicit set of Attention lengths."""
from statistics import median

from native_first_prefill import NATIVE_FIRST
from e2e_bench_common import CHUNK, INPUT_TOKENS, LAYERS, request


def one_request(engine, ids, sampler, name, attention, moe, round_id, physical_sha=None, down_sha=None):
    from hybrid_attention import ORIGINAL_BINARY, PHYSICAL_BINARY
    from tle_moe_runtime import ARM, BINARIES

    engine.collective_rpc("flagos_hybrid_select", timeout=90, args=(attention,))
    engine.collective_rpc("flagos_moe_select", timeout=90, args=(moe,))
    row, output = request(engine, ids, sampler, name, round_id)
    profile_attn, profile_moe = attention.startswith("profile_"), moe.startswith("profile_")
    attn_states = engine.collective_rpc("flagos_hybrid_state", timeout=90, args=(profile_attn,))
    moe_states = engine.collective_rpc("flagos_moe_state", timeout=90, args=(profile_moe,))
    assert sorted(state["rank"] for state in attn_states) == [0, 1]
    assert sorted(state["rank"] for state in moe_states) == [0, 1]
    assert 0 < len(ids) <= INPUT_TOKENS and len(ids) % CHUNK == 0
    contexts = tuple(range(8192, len(ids) + 1, 8192))
    prefill_moe_calls = (len(ids) // CHUNK) * LAYERS
    active_attention = attention.endswith("physical_v")
    for state in attn_states:
        selected = state["selected_contexts"] if active_attention else []
        dispatched = len(selected) * LAYERS
        assert set(selected) <= set(contexts)
        native = set(contexts) - set(selected)
        if NATIVE_FIRST and active_attention:
            assert native == {8192, 16384}
            native.remove(8192)
        native_early = len(native - {INPUT_TOKENS}) * LAYERS
        native_final = LAYERS if INPUT_TOKENS in native else 0
        shadow_early = sum(n < max(selected) for n in native) * LAYERS if selected else 0
        # The mixed path counts a skipped 32K block in its native branch.
        if active_attention:
            native_early += native_final
            native_final = 0
        assert state["native_early"] == native_early and state["layers"] == LAYERS, state
        assert state["native_final"] == native_final, state
        shared = state["shared_counts"]["native_8k"] > 0
        assert state["shadow_early"] == (0 if shared else shadow_early), state
        assert state["context_calls"] == {str(context): LAYERS for context in selected}, state
        assert state["hybrid_final"] == state["launches"] == dispatched, state
        assert state["query_quant_launches"] + state["shared_counts"]["q_from_rope"] == dispatched, state
        assert state["binary_sha256"] == ((physical_sha or PHYSICAL_BINARY) if active_attention else ORIGINAL_BINARY)
        if active_attention and not shared:
            assert state["sidecar_layers"] == state["physical_value_layers"] == LAYERS
        if profile_attn:
            assert state["event_us"] and all(len(vals) == LAYERS for vals in state["event_us"].values())
        if attention == "verify_physical_v":
            assert len(state["checks"]) == 3 * len(selected)
            native_checks = state["native_full_checks"]
            if NATIVE_FIRST:
                assert [item["layer"] for item in native_checks] == [0, 2, 47]
                assert all(item["relative_l2"] < 0.01 for item in native_checks)
            else:
                assert not native_checks
            assert all(check["native_final_cache_exact"] and check["physical_value_cache_exact"]
                       and check["k_scale_max_ulp"] <= 1 and check["v_scale_max_ulp"] == 0
                       and max(tile["same_precision_l2"] for tile in check["checks"]) < 0.01
                       for check in state["checks"])
    active_tle = moe.endswith("tle")
    active_fused = moe != "stock"
    for state in moe_states:
        assert state["mode"] == moe and state["eligible"] == prefill_moe_calls, (moe, state)
        expected = prefill_moe_calls if active_fused else 0
        assert state["sorted_dispatch"] == state["fused_gmm2"] == state["fused_combine"] == expected, state
        assert state["stock_gmm2"] == state["stock_combine"] == prefill_moe_calls - expected, state
        assert state["tle_gmm2"] == (prefill_moe_calls if active_tle else 0), state
        if active_tle:
            assert state["tle_binary_sha256"] == (down_sha or BINARIES[ARM]) and state["tle_packed_layers"] == LAYERS
        if profile_moe:
            assert all(len(vals) == prefill_moe_calls for vals in state["stage_us"].values())
        if moe == "verify_tle":
            assert [check["ordinal"] for check in state["checks"]] == [
                0, prefill_moe_calls // 2 - 1, prefill_moe_calls - 1]
            assert [check["reference_tokens"] for check in state["checks"]] == [
                8192 if CHUNK == 8192 else 8, 8, 8]
            assert all(max(check["relative_l2"], check["full_cann_relative_l2"]) < 0.01
                       for check in state["checks"])
    row.update(attention_workers=attn_states, moe_workers=moe_states)
    return row, output


def summarize_profile(row):
    summary = {"attention": [], "moe": []}
    for state in row["attention_workers"]:
        summary["attention"].append(dict(
            rank=state["rank"], launches=state["launches"], median_event_us=state["median_event_us"],
            sum_event_us={lane: sum(values) for lane, values in state["event_us"].items()}))
    for state in row["moe_workers"]:
        summary["moe"].append(dict(
            rank=state["rank"], tle_launches=state["tle_gmm2"], fused_launches=state["fused_gmm2"],
            median_stage_us={stage: median(values) for stage, values in state["stage_us"].items()},
            sum_stage_us={stage: sum(values) for stage, values in state["stage_us"].items()}))
    return summary
