"""Derive the C8 writer A/B from the verified fixed-request serving harness."""

from hashlib import sha256
from pathlib import Path
import sys


ORIGINAL = {
    "hybrid_attention.py": "fb3a631eb3ec59d9d03fbd0f53119d4004589e92f46dbbd957932d7c7947f6d5",
    "c8_vllm_overlay.py": "f4a17e76dec897a19da4a3c4aaddb5f522bd137ca90dc93fef1599787bc419d3",
    "bench_c8_vllm_32k.py": "3278556df0ac2f905e1f11a6c284dab4ce211ff8cef50b71ff5a82b6fecdc53b",
}
NAME = "profile-32k-c8-prefill-source-"


def replace(source, before, after):
    matches = source.count(before)
    assert matches == 1, (before, matches)
    return source.replace(before, after)


def overlay(source):
    source = replace(
        source,
        "import c8_logical_pages\n",
        "import c8_logical_pages\nfrom c8_prefill_source import verify_prefill, write_prefill\n",
    )
    source = replace(
        source,
        "        self.conversions = 0\n",
        "        self.conversions = 0\n        self.early_writes = 0\n",
    )
    source = replace(
        source,
        "        self.prefill_installed = False\n",
        "        self.prefill_installed = False\n"
        "        self.early_write = False\n"
        "        self.early_verify = False\n"
        "        self.early_checks = {}\n",
    )
    before = """            result = old(impl, layer, query, key, value, kv_cache, meta, output=output,
                         output_scale=output_scale, output_block_scale=output_block_scale)
            state = getattr(impl, "_flagos_c8_overlay", None)
            if (state is not None and meta is not None and meta.num_prefills and meta.num_decodes == 0
                    and meta.num_actual_tokens == CHUNK and tuple(meta.seq_lens_list) == (INPUT_TOKENS,)):
                state.finalize_prefill(kv_cache, meta, self.pack_rows)
            return result"""
    after = """            state = getattr(impl, "_flagos_c8_overlay", None)
            final_prefill = (
                state is not None and meta is not None and meta.num_prefills
                and meta.num_decodes == 0 and meta.num_actual_tokens == CHUNK
                and tuple(meta.seq_lens_list) == (INPUT_TOKENS,)
            )
            fixed_request = final_prefill and meta.num_prefills == 1 and CHUNK == INPUT_TOKENS
            early = fixed_request and self.early_write and state.calibrated
            if early:
                assert self.page_size == 512 and state.dense_nd is None
                assert state.logical_table is not None and meta.num_actual_tokens == meta.max_query_len
                write_prefill((key, value), state.scales, state.packed, self.pack_rows)
            result = old(impl, layer, query, key, value, kv_cache, meta, output=output,
                         output_scale=output_scale, output_block_scale=output_block_scale)
            if final_prefill:
                if early:
                    state.early_writes += 1
                    index = int(layer.layer_name.split(".")[2])
                    if self.early_verify:
                        self.early_checks[str(index)] = verify_prefill(
                            state, (key, value), kv_cache, meta, self.pack_rows,
                            c8_logical_pages.pack_pages_flat, reference_codes, index in VERIFY_LAYERS,
                        )
                else:
                    state.finalize_prefill(kv_cache, meta, self.pack_rows)
            return result"""
    source = replace(source, before, after)
    return replace(
        source,
        "conversions=[self.states[i].conversions for i in range(LAYERS)],",
        "conversions=[self.states[i].conversions for i in range(LAYERS)],\n"
        "                    early_writes=[self.states[i].early_writes for i in range(LAYERS)],\n"
        "                    early_checks=self.early_checks,",
    )


def bench(source, body):
    source = replace(
        source,
        "    def flagos_c8_state(self):",
        '    def flagos_c8_writer_select(self, mode, verify=False):\n'
        '        assert mode in ("post_pack", "early_write")\n'
        '        self.flagos_c8.early_write = mode == "early_write"\n'
        '        self.flagos_c8.early_verify = verify\n'
        '        self.flagos_c8.early_checks = {}\n'
        '        return self.rank\n\n'
        '    def flagos_c8_state(self):',
    )
    source = replace(
        source,
        "            assert all(entry[\"calibrated\"] == LAYERS and set(entry[\"conversions\"]) == {requests}\n"
        "                       for entry in state), state",
        "            assert all(entry['calibrated'] == LAYERS\n"
        "                       and set(entry['conversions']) == {post_count}\n"
        "                       and set(entry['early_writes']) == {early_count}\n"
        "                       for entry in state), state",
    )
    source = replace(source, "    requests = 0\n", "    requests = 0\n    post_count = early_count = 0\n")
    start = source.index('    select("vendor")\n    dispatch = request("qkv-dispatch-smoke")')
    end = source.index('\n\nif __name__ == "__main__":', start)
    return source[:start] + body.rstrip() + "\n" + source[end:]


def prepare(directory, version, body):
    assert version.startswith("v") and version[1:].isdigit()
    for filename, expected in ORIGINAL.items():
        assert sha256((directory / filename).read_bytes()).hexdigest() == expected, filename

    run = directory / "run.sh"
    source = replace(run.read_text(), "name=profile-32k-aiv-swiglu-prefill-ab-v1", f"name={NAME}{version}")
    source = replace(source, "FLAGOS_32K_WARMUPS=2 FLAGOS_32K_ROUNDS=8",
                     "FLAGOS_32K_WARMUPS=2 FLAGOS_32K_ROUNDS=6")
    updates = {
        "run.sh": source,
        "c8_vllm_overlay.py": overlay((directory / "c8_vllm_overlay.py").read_text()),
        "bench_c8_vllm_32k.py": bench((directory / "bench_c8_vllm_32k.py").read_text(), body),
    }
    for filename, source in updates.items():
        if filename.endswith(".py"):
            compile(source, filename, "exec")
    for filename, source in updates.items():
        (directory / filename).write_text(source)


if __name__ == "__main__":
    directory, version, body = sys.argv[1:]
    prepare(Path(directory), version, Path(body).read_text())
