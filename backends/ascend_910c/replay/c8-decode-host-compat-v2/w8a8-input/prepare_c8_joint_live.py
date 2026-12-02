"""Add the shared K/V consumer to a copy of the retained serving harness."""

from hashlib import sha256
from pathlib import Path
import sys

from prepare_c8_prefill_source import replace


REF_SHA = "5594d3d51cecdd5c9b3ff2cdb4852f7a3159201440002e9540034adb7a976148"
REQUEST_SHA = "91073a3d246d188b82f48a76f7a9c8434e4ecd84aac0f8fb035a06ca66b1b702"


def reference(raw):
    assert sha256(raw).hexdigest() == REF_SHA
    source = raw.decode()
    for before, after in (
        ("from verify_headwise import HEADS, KV_HEADS, PAGE, QUERY, SCALE",
         "HEADS, KV_HEADS, PAGE, QUERY = 16, 2, 128, 8192\nSCALE = PAGE ** -0.5"),
        ("def reference(q, k, v, table, scales, seq_len, dtype):",
         "def reference(q, k, v, table, scales, seq_len, dtype, starts, narrow):"),
        ("    truncated_scale = (ks / 64)", "    step = 1024 if narrow else 64\n    truncated_scale = (ks / step)"),
        ("    for start in range(0, QUERY, 64):", "    for start in starts:"),
        ("        scores = (raw_scores * truncated_scale[:, None, :extent]).half()\n"
         "        scores = scores * (q_scale * 64).half()",
         "        scores = raw_scores * truncated_scale[:, None, :extent]\n"
         "        if narrow:\n"
         "            scores = scores.round().clamp(-128, 127)\n"
         "        scores = scores.half() * (q_scale * step).half()"),
        ("math.exp(40.0)", "math.exp(52.0)"),
        ("fast_output = pv.sum(1) *", "fast_output = pv.sum(1).bfloat16().float() *"),
    ):
        source = replace(source, before, after)
    return source


def hybrid(text):
    text = replace(text, "import resident_key\n", "import resident_key\nfrom c8_live_joint import dispatch_shared\n")
    text = replace(text, '        self.reset("native")\n',
                   '        self.shared_kernel = None\n        self.reset("native")\n')
    text = replace(text, "        self.score_word_updates = 0\n",
                   "        self.score_word_updates = 0\n"
                   '        self.shared_counts = dict(q_fold=0, q_native=0, v_expand=0, native_8k=0)\n'
                   "        self.shared_checks = []\n")
    text = replace(text, '            "q_bitwise_checks": self.q_bitwise_checks,',
                   '            "shared_counts": self.shared_counts,\n'
                   '            "shared_checks": self.shared_checks,\n'
                   '            "shared_ids": {} if self.shared_kernel is None else self.shared_kernel.binary_ids,\n'
                   '            "q_bitwise_checks": self.q_bitwise_checks,')
    text = replace(text, '- sum(self.q_bitwise_checks.values()),',
                   '- sum(self.q_bitwise_checks.values()) + self.shared_counts["q_fold"],')
    text = replace(text, "            profiling = self.mode.startswith(\"profile_\")\n",
                   '            profiling = self.mode.startswith("profile_")\n'
                   '            shared = getattr(impl, "_flagos_c8_overlay", None)\n'
                   '            if hybrid and resident_v and shared is not None and getattr(shared, "prefill_ready", False):\n'
                   '                assert context == COUNT or context in self.selected_contexts\n'
                   '                return dispatch_shared(self, shared, query, key, value, output, native, context, layer_name)\n')
    return text


def c8_overlay(text):
    text = replace(text, "        self.early_verify = False\n",
                   "        self.early_verify = False\n        self.shared_prefill = False\n"
                   "        self.shared_verify = False\n        self.shared_native = False\n")
    return replace(
        text,
        "            result = old(impl, layer, query, key, value, kv_cache, meta, output=output,\n"
        "                         output_scale=output_scale, output_block_scale=output_block_scale)\n",
        "            if early:\n"
        "                state.prefill_ready = self.shared_prefill\n"
        "                state.shared_verify = self.shared_verify\n"
        "                state.shared_native = self.shared_native\n"
        "            try:\n"
        "                result = old(impl, layer, query, key, value, kv_cache, meta, output=output,\n"
        "                             output_scale=output_scale, output_block_scale=output_block_scale)\n"
        "            finally:\n"
        "                if early:\n"
        "                    state.prefill_ready = state.shared_verify = state.shared_native = False\n",
    )


def benchmark(text, body):
    text = replace(text,
                   '        assert mode in ("post_pack", "early_write")\n'
                   '        self.flagos_c8.early_write = mode == "early_write"\n'
                   '        self.flagos_c8.early_verify = verify\n',
                   '        assert mode in ("post_pack", "early_write", "shared_kv", "shared_native")\n'
                   '        self.flagos_c8.early_write = mode != "post_pack"\n'
                   '        self.flagos_c8.early_verify = verify and mode == "early_write"\n'
                   '        self.flagos_c8.shared_prefill = mode in ("shared_kv", "shared_native")\n'
                   '        self.flagos_c8.shared_verify = verify and self.flagos_c8.shared_prefill\n'
                   '        self.flagos_c8.shared_native = mode == "shared_native"\n')
    start = text.index('        assert all(state["query_cast_launches"] == state["kv_cast_launches"]')
    end = text.index("        requests += 1\n", start)
    prior = text[start:end]
    checks = '''        shared = [state["shared_counts"]["q_fold"] > 0 for state in row["attention_workers"]]
        assert len(set(shared)) == 1, shared
        if shared[0]:
            for state in row["attention_workers"]:
                counts = state["shared_counts"]
                assert (counts["q_fold"], counts["v_expand"], counts["native_8k"]) == (3 * LAYERS, LAYERS, LAYERS)
                assert counts["q_native"] in (0, 3 * LAYERS)
                assert state["query_cast_launches"] == state["kv_cast_launches"] == state["score_word_updates"] == 0
                assert state["context_binaries"] == {"16384": state["shared_ids"]["f16"],
                                                       "24576": state["shared_ids"]["s8"],
                                                       "32768": state["shared_ids"]["s8"]}
        else:
'''
    text = text[:start] + checks + "".join("    " + line for line in prior.splitlines(keepends=True)) + text[end:]
    head = '    from statistics import median\n\n    arms = ("post_pack", "early_write")'
    begin = text.index(head)
    finish = text.index('\n\nif __name__ == "__main__":', begin)
    return text[:begin] + body.rstrip() + "\n" + text[finish:]


def mid(raw):
    assert sha256(raw).hexdigest() == REQUEST_SHA
    text = raw.decode()
    text = replace(text, '        assert state["shadow_early"] == shadow_early, state',
                   '        shared = state["shared_counts"]["q_fold"] > 0\n'
                   '        assert state["shadow_early"] == (0 if shared else shadow_early), state')
    return replace(text, "        if active_attention:\n            assert state[\"sidecar_layers\"]",
                   "        if active_attention and not shared:\n            assert state[\"sidecar_layers\"]")


def launcher(text, native_q):
    text = replace(text, 'mkdir "$output"\ncleanup()', '''shared="$root/c8-shared-main-k-build-v2"
test "$(cat "$shared/driver.status")" = 0
(cd "$shared" && sha256sum --quiet --strict -c result-sha256.txt)
mkdir "$output"
cleanup()''')
    text = replace(text, '-v "$input:/mid-ab:ro"', '-v "$input:/mid-ab:ro" -v "$shared:/shared-scalar:ro"')
    if native_q:
        text = replace(text, 'mkdir "$output"\ncleanup()', '''native="$root/c8-native-q-fold-build-v1"
test "$(cat "$native/driver.status")" = 0
(cd "$native" && sha256sum --quiet --strict -c result-sha256.txt)
mkdir "$output"
cleanup()''')
        text = replace(text, '-v "$shared:/shared-scalar:ro"', '-v "$shared:/shared-scalar:ro" -v "$native:/native-q-fold:ro"')
        text = replace(text, 'cp -an "$validated/cache/." "$output/cache/"', '''cp -an "$validated/cache/." "$output/cache/"
if [[ -d "$root/profile-32k-c8-prefill-source-v3/paired/cache" ]]; then
    cp -an "$root/profile-32k-c8-prefill-source-v3/paired/cache/." "$output/cache/"
fi''')
    return text


def native(text):
    text = replace(text, "assert tokens == 16384 and heads", "assert tokens in (8192, 16384) and heads")
    return replace(text, "rows = torch.tensor([0, 1, 4095, 8191, 8192, 8193, 12287, 16383])",
                   "rows = torch.tensor([0, 1, 4095, 8191] if tokens == 8192 else\n"
                   "                        [0, 1, 4095, 8191, 8192, 8193, 12287, 16383])")


def prepare(directory, ref_source, use_native=False):
    directory = Path(directory)
    updates = {
        "hybrid_attention.py": hybrid((directory / "hybrid_attention.py").read_text()),
        "c8_vllm_overlay.py": c8_overlay((directory / "c8_vllm_overlay.py").read_text()),
        "bench_c8_vllm_32k.py": benchmark((directory / "bench_c8_vllm_32k.py").read_text(),
                                         (directory / "c8_joint_live_body.txt").read_text()),
        "native_first_prefill.py": native((directory / "native_first_prefill.py").read_text()),
        "mid_request.py": mid((directory / "mid_request.py").read_bytes()),
        "c8_joint_torch_reference.py": reference(Path(ref_source).read_bytes()),
        "run.sh": launcher((directory / "run.sh").read_text(), use_native),
    }
    for name, source in updates.items():
        if name.endswith(".py"):
            compile(source, name, "exec")
    for name, source in updates.items():
        (directory / name).write_text(source)


if __name__ == "__main__":
    prepare(*sys.argv[1:3], use_native="--native-q" in sys.argv[3:])
