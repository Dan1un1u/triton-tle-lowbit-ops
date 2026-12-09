"""Run 32K/128 TP2 rotations with BF16 or per-channel C8 decode storage."""
import json
import os
from pathlib import Path
import sys

import torch

from bench_profile_32k import CONTEXTS, Profile32KWorker, collect, enable, get_workers
from e2e_bench_common import CHUNK, INPUT_TOKENS, LAYERS, METRICS, OUTPUT_TOKENS, medians, setup, write
from mid_request import one_request
from native_first_prefill import NATIVE_FIRST
from tp_gather_sum import AIV_DECODE_REDUCE, GatherSum, GATHER_SUM
from hybrid_attention import PADDED_ATTN, PHYSICAL_BINARY
from decode_qk_rope_route import DecodeQkHeads, DECODE_QK_HEADS


from fixed_decode_verify import FixedRequestReplay, FixedRequestWorker


class C8ExperimentWorker(FixedRequestWorker, Profile32KWorker):
    def flagos_install_host_decode_test(self):
        from decode_host_compat import HostDecodeTest

        self.flagos_host_decode = HostDecodeTest(self)
        return self.rank

    def flagos_select_host_decode_test(self, mode):
        return self.flagos_host_decode.select(mode)

    def flagos_host_decode_status(self):
        return self.flagos_host_decode.status()

    def flagos_host_update_trace(self, enable):
        return self.flagos_host_decode.profile(enable)


    flagos_gate_half = None

    def flagos_gate_half_install(self):
        if os.environ["FLAGOS_32K_GATE_HALF"] == "1":
            from gate_half_vllm_overlay import GateHalf

            self.flagos_gate_half = GateHalf(self.rank)
        return self.rank

    def flagos_swiglu_select(self, mode):
        assert mode in ("vendor", "aiv_fused")
        self.flagos_gate_half.fused = mode == "aiv_fused"
        return self.rank

    def flagos_prefill_swiglu_only(self, enabled):
        assert self.flagos_gate_half.fused
        self.flagos_gate_half.use_prefill_candidate = enabled
        return self.rank

    def flagos_gate_half_state(self):
        return {"rank": self.rank, "calls": 0} if self.flagos_gate_half is None else self.flagos_gate_half.status()

    def flagos_gate_half_start_verify(self):
        self.flagos_gate_half.start_sampling()
        return self.rank

    def flagos_gate_half_verify(self):
        return self.flagos_gate_half.verify()



    def flagos_qkv_select(self, mode):
        from qkv_native_prefill_pass import select
        select(mode)
        return self.rank

    def flagos_qkv_take_status(self):
        from qkv_native_prefill_pass import take_status
        return take_status(self.rank)



    def flagos_build_native_down_ab(self):
        from vllm_ascend.compilation import acl_graph

        report = self.flagos_build_reduce_graphs()
        reducer = self.flagos_tp_sum
        base, params, _, gate = self._flagos_pair_graphs["direct"]
        runner = self.model_runner
        model = runner.model
        model.concrete_aclgraph_entries = {}
        model.graph_pool = torch.npu.graph_pool_handle()
        acl_graph._graph_params = None
        acl_graph.set_graph_params([1])
        self._indexed_gate = gate
        gate.captured = 0
        reducer.capture_mode = "down"
        down = self._native_down
        down.enabled = True
        try:
            used_bytes = runner.capture_model()
            capture = model.concrete_aclgraph_entries
            assert set(capture) == set(base) and gate.captured == down.captured == LAYERS
            assert all(capture[key].aclgraph is not base[key].aclgraph for key in base)
            candidate_params = acl_graph.get_graph_params()
            assert len(candidate_params.attn_params[1]) == len(params.attn_params[1]) == LAYERS
            self._flagos_pair_graphs["down"] = (capture, candidate_params, model.graph_pool, gate)
        finally:
            reducer.capture_mode = None
            self.flagos_pair_select_graph("direct")
        assert reducer.calls == {"native": 97, "direct": 97, "down": 97}, reducer.calls
        return dict(report, reduction_calls=reducer.calls, down_capture_calls=down.captured,
                    down_graph_bytes=used_bytes, additional_weight_bytes=0)

    def flagos_pair_select_graph(self, mode):
        report = super().flagos_pair_select_graph(mode)
        self._native_down.enabled = mode == "down"
        return report

    def flagos_verify_native_down(self):
        return self._native_down.verify()

    def flagos_build_reduce_graphs(self):
        from vllm_ascend.compilation import acl_graph
        from hccl_aiv_out_of_place import DirectAivSum

        reducer = self.flagos_tp_sum
        assert reducer.aiv_group is not None
        reducer.capture_mode = "native"
        report = self.flagos_build_native_graph()
        entries, params, _, gate = self._flagos_pair_graphs["native"]
        assert len(entries) == 1 and len(params.attn_params[1]) == LAYERS
        reducer.direct = DirectAivSum(self.rank, "/aiv-out/hccl_aiv_out_of_place.so")
        value = torch.full((1, 2048), self.rank + 1, device=self.device, dtype=torch.bfloat16)
        assert reducer.direct(value).eq(3).all().item()
        runner = self.model_runner
        model = runner.model
        model.concrete_aclgraph_entries = {}
        model.graph_pool = torch.npu.graph_pool_handle()
        acl_graph._graph_params = None
        acl_graph.set_graph_params([1])
        self._indexed_gate = gate
        gate.captured = 0
        reducer.capture_mode = "direct"
        try:
            used_bytes = runner.capture_model()
            captured = model.concrete_aclgraph_entries
            assert set(captured) == set(entries) and gate.captured == LAYERS
            assert all(captured[key].aclgraph is not entries[key].aclgraph for key in entries)
            new_params = acl_graph.get_graph_params()
            assert len(new_params.attn_params[1]) == len(params.attn_params[1])
            self._flagos_pair_graphs["direct"] = (captured, new_params, model.graph_pool, gate)
        finally:
            reducer.capture_mode = None
            self.flagos_pair_select_graph("native")
        assert reducer.calls == {"native": 97, "direct": 97, "down": 0}, reducer.calls
        return dict(report, reduction_calls=reducer.calls, direct_graph_bytes=used_bytes)

    def flagos_reduction_reference(self, mode):
        return self.flagos_tp_sum.reference(mode)

    def load_model(self):
        from qkv_native_prefill_pass import install
        install()
        self.flagos_tp_sum = GatherSum(self.rank) if GATHER_SUM else None
        super().load_model()
        from native_down_overlay import NativeDownOverlay
        self._native_down = NativeDownOverlay(self)
        self.flagos_qk_heads = DecodeQkHeads(self.rank) if DECODE_QK_HEADS else None
        arm = os.environ["FLAGOS_32K_C8_ARM"]
        self.flagos_c8 = None
        if arm.startswith("c8"):
            from c8_vllm_overlay import C8Overlay

            model = self.model_runner.model
            self.flagos_c8 = C8Overlay(model, self.rank, arm == "c8_verify", int(os.environ["FLAGOS_32K_PACK_ROWS"]), int(os.environ["FLAGOS_32K_C8_PAGE"]))

    def flagos_c8_install_prefill(self):
        if self.flagos_c8 is not None:
            self.flagos_c8.install_prefill()
        return self.rank

    def flagos_c8_writer_select(self, mode, verify=False):
        assert mode in ("post_pack", "shared_native", "shared_fused_rope")
        self.flagos_c8.early_write = mode != "post_pack"
        self.flagos_c8.early_verify = verify and mode == "early_write"
        self.flagos_c8.shared_prefill = mode != "post_pack"
        self.flagos_c8.shared_verify = verify and self.flagos_c8.shared_prefill
        self.flagos_c8.shared_native = mode == "shared_native"
        self.flagos_c8.fused_rope.reset(mode == "shared_fused_rope", verify)
        self.flagos_c8.early_checks = {}
        return self.rank

    def flagos_c8_state(self):
        return {"rank": self.rank, "layers": 0} if self.flagos_c8 is None else self.flagos_c8.status()

    def flagos_qk_heads_verify(self):
        return self.flagos_qk_heads.verify()

    def flagos_tp_sum_verify(self):
        assert self.flagos_tp_sum is not None
        return self.flagos_tp_sum.verify()

    def flagos_c8_verify(self):
        return self.flagos_c8.verify()


def main(output):
    arm = os.environ["FLAGOS_32K_C8_ARM"]
    warmups, rounds = int(os.environ["FLAGOS_32K_WARMUPS"]), int(os.environ["FLAGOS_32K_ROUNDS"])
    timed_trace = os.environ["FLAGOS_32K_TRACE"] == "1"
    engine, ids, sampler, config = setup(
        "w8a8", worker_cls="bench_c8_vllm_32k.C8ExperimentWorker",
        worker_extension="tle_moe_runtime.CombinedBenchmarkWorker",
        scheduler_cls="decode_telemetry.TimedAsyncScheduler")
    expected = json.loads(Path("/mid-ab/expected.json").read_bytes())
    expected["prefill_chunk"] = expected["config"]["max_num_batched_tokens"] = CHUNK
    compared = dict(config, config=dict(config["config"], worker_cls=expected["config"]["worker_cls"]))
    assert compared == expected and len(ids) == INPUT_TOKENS == 32768 and OUTPUT_TOKENS == 128
    assert engine.llm_engine.vllm_config.scheduler_config.async_scheduling
    engine.collective_rpc("flagos_hybrid_select", timeout=90, args=("native",))
    assert CHUNK in (16384, 32768)
    contexts = CONTEXTS[1:] if NATIVE_FIRST else CONTEXTS
    enable(engine, "flagos_mid_select", contexts, contexts[:-1])
    enable(engine, "flagos_c8_install_prefill")
    enable(engine, "flagos_gate_half_install")
    gate_half = os.environ["FLAGOS_32K_GATE_HALF"] == "1"
    capture = get_workers(engine, "flagos_c8_state")
    if arm.startswith("c8"):
        assert all(row["layers"] == LAYERS and min(row["writers"]) > 0 and min(row["reads"]) > 0
                   for row in capture), capture
    else:
        assert all(not row["layers"] for row in capture), capture
    routing = get_workers(engine, "flagos_single_route_state")
    gates = get_workers(engine, "flagos_decode_down_state")
    assert all(row["fast_route"] and row["captured_routes"] >= LAYERS for row in routing)
    assert all(row["down_enabled"] and row["gate_up_enabled"] and row["down_before_replay"] >= LAYERS
               for row in gates)
    requests = 0
    post_count = early_count = 0
    active_attention = os.environ["FLAGOS_ND_SHARED_Q_SHA256"]
    assert active_attention == "07de363cd058edaeb6a9526e476bba0a8831a9dea55d2e07a8b0002159a684b1"
    down_pins = {"direct":"a85a16b3a9738358051ffae5422286e384aaf5d404fd1baf03ab8486d09e3220","resident":"af52af2b3639a3b344b70faa0a78071b7a4c383c03a9af5fe29be09c2c9a4777","half":"b127adb4195bac02e7f48a2a8d750cb430c6bf3b21d80a3bfe6dc0ae5a610d1b"}
    active_down = down_pins["direct"]
    narrow_attention = os.environ["FLAGOS_VREQ8_SCORE_SHA256"]
    assert narrow_attention == "4f0a482bdf26edcb3d68d21439ee0b5b24f5774b04190bde2e15a065cdfb0030"

    def request(label, instrument_lanes=False, verify_attention=False):
        nonlocal requests
        attention = "profile_physical_v" if instrument_lanes else "physical_v"
        if verify_attention:
            attention = "verify_physical_v"
        moe = "verify_tle" if verify_attention else "profile_tle" if instrument_lanes else "tle"
        row, _ = one_request(engine, ids, sampler, arm, attention, moe, label, physical_sha=active_attention,down_sha=active_down)
        if verify_attention:
            report["attention_reference"] = [state["checks"] for state in row["attention_workers"]]
            report["tle_down_reference"] = row["moe_workers"]
            report["native_full_checks"] = [state["native_full_checks"] for state in row["attention_workers"]]
        shared = [state["shared_counts"]["native_8k"] > 0 for state in row["attention_workers"]]
        assert len(set(shared)) == 1, shared
        if shared[0]:
            for state in row["attention_workers"]:
                counts = state["shared_counts"]
                q_total = counts["q_fold"] + counts["q_from_rope"]
                assert (q_total, counts["v_expand"], counts["native_8k"]) == (3 * LAYERS, LAYERS, LAYERS)
                assert counts["q_native"] in (0, 3 * LAYERS)
                assert state["query_cast_launches"] == state["kv_cast_launches"] == state["score_word_updates"] == 0
                assert state["context_binaries"] == {"16384": state["shared_ids"]["f16"],
                                                       "24576": state["shared_ids"]["s8"],
                                                       "32768": state["shared_ids"]["s8"]}
        else:
            assert all(state["query_cast_launches"] == state["kv_cast_launches"] == (len(contexts) - 1) * LAYERS
                       for state in row["attention_workers"])
            narrowing = active_attention == narrow_attention
            assert all(state["score_int8"] == narrowing and
                       state["score_word_updates"] == (4 * LAYERS if narrowing else 0)
                       for state in row["attention_workers"])
            binaries = {str(context): (narrow_attention if narrowing and context >= 24576 else "07de363cd058edaeb6a9526e476bba0a8831a9dea55d2e07a8b0002159a684b1")
                        for context in contexts}
            assert all(state["context_binaries"] == binaries for state in row["attention_workers"])
        requests += 1
        state = get_workers(engine, "flagos_c8_state")
        if arm.startswith("c8"):
            assert all(entry['calibrated'] == LAYERS
                       and set(entry['conversions']) == {post_count}
                       and set(entry['early_writes']) == {early_count}
                       for entry in state), state
        row["c8_workers"] = state
        status = get_workers(engine, "flagos_gate_half_state")
        if gate_half:
            assert all(s["calls"] == requests * (INPUT_TOKENS // CHUNK) * LAYERS for s in status), status
        row["gate_half_workers"] = status
        qkv = get_workers(engine, "flagos_qkv_take_status")
        assert all(s["binary_sha256"] == os.environ["FLAGOS_QKV_SHA256"] for s in qkv)
        assert all(s["graph_calls"] == LAYERS - 1 for s in qkv), qkv
        assert all(s["calls"] == (0 if s["mode"] == "control" else LAYERS - 1) for s in qkv), qkv
        row["qkv_workers"] = qkv
        return row

    def metrics(row):
        return {key: row[key] for key in (*METRICS, "output_token_sha256", "c8_workers", "gate_half_workers", "qkv_workers")}

    report = dict(completed=False, arm=arm, config=config, physical_devices=[6, 7], physical_board=3, capture=capture,
                  warmups=[], samples=[], pack_rows=int(os.environ["FLAGOS_32K_PACK_ROWS"]),
                  page_size=int(os.environ["FLAGOS_32K_C8_PAGE"]))
    report["prefill_down_projection"] = "tle"
    report["native_first_16k"] = NATIVE_FIRST
    report["tp_gather_sum"] = GATHER_SUM
    report["aiv_decode_reduce"] = AIV_DECODE_REDUCE
    report["padded_attention"] = PADDED_ATTN
    report["physical_attention_sha256"] = PHYSICAL_BINARY
    report["decode_qk_heads"] = DECODE_QK_HEADS
    report["communication"] = dict(arm=os.environ["FLAGOS_TEST_COMM_MODE"],
                                   expansion=os.environ.get("HCCL_OP_EXPANSION_MODE", "default"))
    assert gate_half and not timed_trace
    arms = ("vendor", "aiv_fused")
    orderings = ((0,1), (1,0))
    report["graph_pair"] = get_workers(engine,"flagos_build_native_down_ab")
    graphs = engine.collective_rpc("flagos_pair_select_graph",timeout=90,args=("native",))
    assert sorted(r["rank"] for r in graphs) == [0,1]
    assert all(r["graph"] == "native" and r["entries"] == 1 for r in graphs)
    attention_pins = {"shared": active_attention, "narrow": narrow_attention}
    report["attention_binaries"] = attention_pins
    report["physical_attention_sha256"] = active_attention
    report["selected_decode_graph"] = graphs
    enable(engine, "flagos_qkv_select", "control")
    report["qkv_binary_sha256"] = os.environ["FLAGOS_QKV_SHA256"]

    def select(mode, verify=False):
        nonlocal active_down, active_attention
        graphs = engine.collective_rpc("flagos_pair_select_graph", timeout=90, args=("down",))
        assert sorted(row["rank"] for row in graphs) == [0, 1]
        assert all(row["graph"] == "down" and row["entries"] == 1 for row in graphs)
        enable(engine, "flagos_swiglu_select", mode)
        report["decode_graph_for_both_arms"] = "down"
        enable(engine, "flagos_qkv_select", "verify" if verify else "native")
        score, down = "narrow", "half"
        active_attention, active_down = attention_pins[score], down_pins[down]
        scores = engine.collective_rpc("flagos_prefill_nd_shared_scale", timeout=90, args=(score,))
        downs = engine.collective_rpc("flagos_moe_residency_select", timeout=90, args=(down,))
        assert scores == [active_attention] * 2 and downs == [active_down] * 2

    from statistics import median

    control, candidate = "shared_native", "shared_fused_rope"
    arms = (control, candidate)
    select("aiv_fused")
    assert Path("/relinked-rope/rope-qk.o").is_file()
    report["prefill_variants"] = arms
    report["prefill_down_binary"] = active_down

    def run(mode, label, verify=False, instrument_lanes=False):
        nonlocal post_count, early_count
        enable(engine, "flagos_c8_writer_select", mode, verify)
        if mode == "post_pack":
            post_count += 1
        else:
            early_count += 1
        row = request(label, instrument_lanes=instrument_lanes)
        fused = mode == candidate
        shared = mode != "post_pack"
        for worker in row["attention_workers"]:
            counts = worker["shared_counts"]
            expect_fold = 3 * LAYERS if shared and not fused else 0
            assert counts["q_fold"] == counts["q_native"] == expect_fold, counts
            assert counts["q_from_rope"] == (3 * LAYERS if fused else 0), counts
        for status in row["c8_workers"]:
            rope = status["fused_rope"]
            assert rope["enabled"] == fused, rope
            assert rope["launches"] == rope["consumed_layers"] == (LAYERS if fused else 0), rope
            assert 1 <= rope["slot_launches"] <= LAYERS if fused else rope["slot_launches"] == 0
        return row

    report["calibration"] = metrics(run("post_pack", "rope-calibration"))
    write(output, report)
    checked = run(candidate, "rope-real-reference", True)
    report["shared_reference"] = [row["shared_checks"] for row in checked["attention_workers"]]
    report["native_reference"] = [row["native_full_checks"] for row in checked["attention_workers"]]
    report["writeback_reference"] = [row["fused_rope"]["checks"] for row in checked["c8_workers"]]
    assert all(len(rank) == 9 for rank in report["shared_reference"])
    assert all(len(rank) == 3 for rank in report["native_reference"])
    assert all(len(rank) == 3 for rank in report["writeback_reference"])
    errors = [item["same_precision_l2"] for rank in report["shared_reference"] for item in rank]
    errors += [item["q_writeback_l2"] for rank in report["shared_reference"] for item in rank]
    errors += [item["relative_l2"] for rank in report["native_reference"] for item in rank]
    assert max(errors) < .01
    print("FLAGOS_LIVE_ROPE_REFERENCE", max(errors), flush=True)
    write(output, report)


    def get_test_workers(mode):
        value = engine.collective_rpc("flagos_select_host_decode_test", timeout=60, args=(mode,))
        return sorted(value, key=lambda x: x["rank"])


    enable(engine, "flagos_install_host_decode_test")
    get_test_workers("verify")
    checked = run(candidate, "decode-host-argument-reference")
    proof = get_workers(engine, "flagos_host_decode_status")
    assert sorted(x["rank"] for x in proof) == [0, 1]
    assert all(x["graph_calls"] == OUTPUT_TOKENS - 1
               and x["verified_layers"] == (OUTPUT_TOKENS - 1) * LAYERS for x in proof), proof
    report["arg_reference"] = proof
    report["arg_reference_token_sha256"] = checked["output_token_sha256"]
    # Retain the frozen down graph and the arg_cache replay mechanism for both arms.
    report["host_modes"] = ["arg_cache"]
    report["prefill_swiglu_arms"] = ["serial", "pipe8"]
    replay = FixedRequestReplay(engine, config)
    report["trajectory_sha256"] = replay.sha256
    assert replay.sha256 == "cf938f7a6e21ea9b54173c7f8e14f031d94f983f5c931e7dd4364ec466bc045e"
    report["full_tail_reference"] = {}
    modes = ("serial", "pipe8")

    def call(mode, label, audit=False):
        enable(engine, "flagos_prefill_swiglu_only", mode == "pipe8")
        start_gate = sorted(get_workers(engine, "flagos_gate_half_state"), key=lambda x: x["rank"])
        assert [worker["rank"] for worker in start_gate] == [0, 1]
        if audit:
            enable(engine, "flagos_gate_half_start_verify")
        state = get_test_workers("arg_cache")
        enable(engine, "flagos_begin_fixed_decode")
        row = run(candidate, label)
        replaced = get_workers(engine, "flagos_finish_fixed_decode")
        assert sorted(x["rank"] for x in replaced) == [0, 1]
        count = {x["replaced"] for x in replaced}
        assert OUTPUT_TOKENS in count and count <= {0, OUTPUT_TOKENS}
        assert row["output_token_sha256"] == replay.sha256
        end = sorted(get_workers(engine, "flagos_host_decode_status"), key=lambda x: x["rank"])
        for i, (before, after) in enumerate(zip(state, end, strict=True)):
            assert before["rank"] == i == after["rank"]
            assert after["graph_calls"] - before["graph_calls"] == OUTPUT_TOKENS - 1
            assert after["active"] == before["active"]
            assert after["graph_fallbacks"] == before["graph_fallbacks"]
        end_gate = sorted(row["gate_half_workers"], key=lambda x: x["rank"])
        for before, after in zip(start_gate, end_gate, strict=True):
            count = (INPUT_TOKENS // CHUNK) * LAYERS
            assert before["rank"] == after["rank"]
            assert after["fused"] and after["prefill_candidate"] == (mode == "pipe8")
            assert after["fused_calls"] - before["fused_calls"] == count
            assert after["candidate_calls"] - before["candidate_calls"] == (count if mode == "pipe8" else 0)
            assert after["candidate_fallbacks"] == before["candidate_fallbacks"]
        if audit:
            proof = get_workers(engine, "flagos_gate_half_verify")
            assert sorted(w["rank"] for w in proof) == [0, 1]
            assert all(w["prefill_candidate"] == (mode == "pipe8") and len(w["full_checks"]) == 2
                       and len(w["checks"]) == 3 and w["zero_rows"] == 32 for w in proof)
            report["full_tail_reference"][mode] = proof
            print("FLAGOS_PREFILL_SWIGLU_L2", mode,
                  max(c["relative_l2"] for w in proof for c in w["full_checks"]), flush=True)
        return metrics(row) | {"fixed_decode_workers": replaced, "host_workers": end,
                               "decode_graph_replays": OUTPUT_TOKENS - 1}

    for mode in modes:
        call(mode, f"prefill-swiglu-audit-{mode}", audit=True)
        write(output, report)

    for target, count in (("warmups", warmups), ("samples", rounds)):
        for i in range(count):
            order = modes if i % 2 == 0 else modes[::-1]
            pair = {"order": order}
            for mode in order:
                pair[mode] = call(mode, f"prefill-swiglu-{target}-{mode}-{i}")
            report[target].append(pair)
            print("FLAGOS_PREFILL_SWIGLU_PAIR", target, i,
                  {mode: {k: round(pair[mode][k] * 1000, 3) for k in ("prefill_s", "decode_s", "wall_s")}
                   for mode in order}, flush=True)
            write(output, report)

    report["completed"] = True
    write(output, report)
    print("FLAGOS_PREFILL_SWIGLU_COMPLETE", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
