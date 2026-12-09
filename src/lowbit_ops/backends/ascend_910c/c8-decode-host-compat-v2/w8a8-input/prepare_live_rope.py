"""Patch an isolated copy of the accepted vLLM C8 experiment."""

from pathlib import Path
import sys


BASE_NAME = "profile-32k-c8-prefill-source-v4"


def replace(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Expected one match for {before!r}")
    return source.replace(before, after, 1)


def overlay(text):
    text = replace(text, "class C8Overlay:\n", "from live_fused_rope import LiveFusedRope\n\n\nclass C8Overlay:\n")
    text = replace(text, "        assert not self.prefill_installed\n",
                   "        assert not self.prefill_installed\n        self.fused_rope = LiveFusedRope(self)\n")
    text = replace(
        text,
        "                write_prefill((key, value), state.scales, state.packed, self.pack_rows)\n",
        """                if self.fused_rope.active:
                    state.fused_rope = self.fused_rope
                    state.fused_shadow = self.fused_rope.consume(state, query, key, value)
                    write_prefill((key, value), state.scales, state.packed, self.pack_rows, write_key=False)
                    if state.fused_shadow is not None:
                        self.fused_rope.check_writeback(state, query, key, value, state.fused_shadow)
                else:
                    write_prefill((key, value), state.scales, state.packed, self.pack_rows)
""",
    )
    text = replace(text, "                    state.prefill_ready = state.shared_verify = state.shared_native = False\n",
                   "                    state.prefill_ready = state.shared_verify = state.shared_native = False\n"
                   "                    state.fused_rope = state.fused_shadow = None\n")
    return replace(text, "                    early_checks=self.early_checks,\n",
                   "                    early_checks=self.early_checks,\n"
                   "                    fused_rope=self.fused_rope.status() if self.prefill_installed else None,\n")


def consumer(text):
    text = replace(text, "    def attend(self, packed, scales, context, output, mode, observe=False):\n",
                   "    def attend(self, packed, scales, context, output, mode, observe=False, prepared=None):\n")
    text = replace(text, '        scale = self.query.scales if mode == "f16" else self.handoff_scale\n',
                   '        query, fast = (self.query, self.handoff_scale) if prepared is None else prepared\n'
                   '        scale = query.scales if mode == "f16" else fast\n')
    return replace(text, "                self.query, self.fallback_key, None, self.table, self.lengths[context], self.offsets,",
                   "                query, self.fallback_key, None, self.table, self.lengths[context], self.offsets,")


def active_attention(text):
    text = replace(text, "def verify_shared_chunk(state, shared, query, output, context, mode, layer_id):",
                   "def verify_shared_chunk(state, shared, query, output, context, mode, layer_id, prepared):")
    text = replace(text, "    q = SimpleNamespace(codes=codes, scales=scale)\n",
                   """    q = SimpleNamespace(codes=codes, scales=scale)
    q_error = None
    if prepared is not None:
        emitted = prepared[0]
        want = codes.float() * scale[..., None]
        actual = emitted.codes.float() * emitted.scales[..., None]
        q_error = float((want - actual).norm() / want.norm().clamp_min(1e-12))
        assert torch.isfinite(actual).all().item() and q_error < .01, (layer_id, context, q_error)
""")
    text = replace(text, "                same_precision_l2=error, reference_rejected=",
                   "                same_precision_l2=error, q_writeback_l2=q_error, reference_rejected=")
    before = """    native_q = state.shared_native and query.is_contiguous()
    result = shared.run(query, state.packed, state.scales, context, output, mode,
                        stage_value=stage_value, native_q=native_q)
    assert result is output
    runtime.shared_counts["q_fold"] += 1
    runtime.shared_counts["q_native"] += int(native_q)
"""
    after = """    fused = getattr(state, "fused_rope", None)
    prepared = None
    if fused is None:
        native_q = state.shared_native and query.is_contiguous()
        result = shared.run(query, state.packed, state.scales, context, output, mode,
                            stage_value=stage_value, native_q=native_q)
        runtime.shared_counts["q_fold"] += 1
        runtime.shared_counts["q_native"] += int(native_q)
    else:
        prepared = fused.prepared(context)
        if stage_value:
            shared.prepare_value(state.packed[1], state.scales[1])
        result = shared.attend(state.packed, state.scales, context, output, mode, prepared=prepared, observe=check)
        runtime.shared_counts["q_from_rope"] += 1
    assert result is output
"""
    text = replace(text, before, after)
    return replace(text, "        runtime.shared_checks.append(verify_shared_chunk(state, shared, query, result, context, mode, layer_id))",
                   """        reference_query = query
        if fused is not None:
            assert state.fused_shadow is not None
            reference_query = state.fused_shadow[0].view(CONTEXT, HEADS, DIM)[context - QUERY:context]
        runtime.shared_checks.append(
            verify_shared_chunk(state, shared, reference_query, result, context, mode, layer_id, prepared))
""".rstrip())


def mid(text):
    text = replace(text, '        shared = state["shared_counts"]["q_fold"] > 0\n',
                   '        shared = state["shared_counts"]["native_8k"] > 0\n')
    return replace(text, '        assert state["hybrid_final"] == state["launches"] == state["query_quant_launches"] == dispatched, state\n',
                   '        assert state["hybrid_final"] == state["launches"] == dispatched, state\n'
                   '        assert state["query_quant_launches"] + state["shared_counts"]["q_from_rope"] == dispatched, state\n')


def benchmark(text, body):
    text = replace(text, '        assert mode in ("post_pack", "early_write", "shared_kv", "shared_native")\n',
                   '        assert mode in ("post_pack", "shared_native", "shared_fused_rope")\n')
    text = replace(text, '        self.flagos_c8.shared_prefill = mode in ("shared_kv", "shared_native")\n',
                   '        self.flagos_c8.shared_prefill = mode != "post_pack"\n')
    text = replace(text, '        self.flagos_c8.shared_native = mode == "shared_native"\n',
                   '        self.flagos_c8.shared_native = mode == "shared_native"\n'
                   '        self.flagos_c8.fused_rope.reset(mode == "shared_fused_rope", verify)\n')
    text = replace(text, '        shared = [state["shared_counts"]["q_fold"] > 0 for state in row["attention_workers"]]\n',
                   '        shared = [state["shared_counts"]["native_8k"] > 0 for state in row["attention_workers"]]\n')
    text = replace(text,
                   '                assert (counts["q_fold"], counts["v_expand"], counts["native_8k"]) == (3 * LAYERS, LAYERS, LAYERS)\n',
                   '                q_total = counts["q_fold"] + counts["q_from_rope"]\n'
                   '                assert (q_total, counts["v_expand"], counts["native_8k"]) == (3 * LAYERS, LAYERS, LAYERS)\n')
    start = text.index("    from itertools import permutations\n")
    finish = text.index('\n\nif __name__ == "__main__":', start)
    return text[:start] + body.rstrip() + "\n" + text[finish:]


def launcher(text, name):
    text = replace(text, f"name={BASE_NAME}\n", f"name={name}\n")
    text = replace(text, 'input="$root/$name-input"\n', 'input="$root/$name/input"\n')
    text = replace(text, 'mkdir "$output"\ncleanup()', """rope_build="$root/c8-rope-native-vector-build-v5"
test "$(cat "$rope_build/driver.status")" = 0
(cd "$rope_build" && sha256sum --quiet --strict -c result-sha256.txt)
test -d "$output"
cleanup()""")
    text = replace(text, '-v "$native:/native-q-fold:ro"', '-v "$native:/native-q-fold:ro" -v "$rope_build:/relinked-rope:ro"')
    return replace(text, "FLAGOS_32K_ROUNDS=6\n", "FLAGOS_32K_ROUNDS=12\n")


def main(input_dir, name):
    edits = {
        "c8_vllm_overlay.py": overlay,
        "c8_shared_prefill.py": consumer,
        "c8_live_joint.py": active_attention,
        "mid_request.py": mid,
        "hybrid_attention.py": lambda s: replace(s, "dict(q_fold=0, q_native=0, v_expand=0, native_8k=0)",
                                                 "dict(q_fold=0, q_native=0, q_from_rope=0, v_expand=0, native_8k=0)"),
        "bench_c8_vllm_32k.py": lambda s: benchmark(s, (input_dir / "live_rope_body.txt").read_text()),
        "run.sh": lambda s: launcher(s, name),
    }
    for filename, transform in edits.items():
        path = input_dir / filename
        source = transform(path.read_text())
        if filename.endswith(".py"):
            compile(source, filename, "exec")
        path.write_text(source)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
