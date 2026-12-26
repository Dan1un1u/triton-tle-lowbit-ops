"""Record the actual projection outputs entering the unmodified 48-layer handoff."""

import json
from collections import Counter
from pathlib import Path

from bw1000_official_aiter_graph import publish, sample_request
from pv_common import BASE, inputs, install, rpc, sampler


def build_audit():
    import torch
    from bw1000_attention_wave_worker import pipeline
    from bw1000_decode_load_worker import Audit as BaseAudit

    class Audit(BaseAudit):
        def arm_pv_input_capture(self):
            from vllm_hcu.v1.attention.backends.flash_attn import FlashAttentionImpl

            target = Path("/captured")
            assert target.is_dir()
            trace = self._bw_trace = Counter()
            old = FlashAttentionImpl.forward
            write = pipeline.shared.write_paged_kv

            def cpu(x):
                assert x.dtype == torch.bfloat16
                return x.detach().to("cpu", memory_format=torch.contiguous_format)

            def capture_kv(k, v, *rest, **kwargs):
                if k.shape[0] == 8192:
                    assert v.shape == k.shape == (8192, 4, 128)
                    index = trace["kv"]
                    assert index == trace["q"]
                    layer = index % 48
                    chunk = 1 + index // 48
                    torch.save((cpu(k), cpu(v)), target / f"kv-{chunk}-{layer}.pt")
                    trace["kv"] += 1
                return write(k, v, *rest, **kwargs)

            def capture_q(owner, layer, query, key, value, kv_cache, attn_metadata, *args, **kwargs):
                if attn_metadata is not None and attn_metadata.max_query_len == 8192:
                    index = trace["q"]
                    names = layer.layer_name.split(".")
                    lid = int(names[names.index("layers") + 1])
                    chunk = attn_metadata.max_seq_len // 8192
                    assert index == (chunk - 1) * 48 + lid and trace["kv"] == index + 1, (
                        index,
                        lid,
                        chunk,
                        trace,
                    )
                    assert query.shape == (8192, 32, 128)
                    if chunk > 1:
                        torch.save(cpu(query), target / f"q-{chunk}-{lid}.pt")
                    trace["q"] += 1
                return old(owner, layer, query, key, value, kv_cache, attn_metadata, *args, **kwargs)

            FlashAttentionImpl.forward = capture_q
            pipeline.shared.write_paged_kv = capture_kv
            return True

        def capture_hits(self):
            return dict(self._bw_trace)

    return Audit


if __name__ == "pv_capture":
    Audit = build_audit()


def main():
    from vllm import LLM

    options = dict(
        json.loads((BASE / "w8a8.json").read_bytes())["options"],
        worker_cls="bw1000_decode_load_worker.Worker",
        worker_extension_cls="pv_capture.Audit",
    )
    engine = LLM(**options)
    report = install(engine, True, False)
    assert rpc(engine, "arm_pv_input_capture")
    fixed, _ = inputs()
    report["diagnostic_only"] = sample_request(engine, fixed, sampler(), 0)
    report["counts"] = rpc(engine, "capture_hits")
    assert report["counts"] == {"kv": 192, "q": 192}
    report["complete"] = True
    publish(Path("/captured/inputs.json"), report)
    print(report["counts"], flush=True)


if __name__ == "__main__":
    main()
