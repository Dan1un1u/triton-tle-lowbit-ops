"""Opt-in vLLM bridge for the QKV producer. One in-flight request, TP=1.

Do not materialize Q or K in floating point outside the CTA. Their original
projection views carry shape and identity only until the vLLM KV update offers
the real slot mapping. Both the writer and the immediately following query
consumer must prove aliasing, on every layer. Dummy forwards keep the old path.
"""
from pathlib import Path

import torch
import bw1000_norm_rope_worker as norm
from bw1000_decode_load_worker import Worker as Frozen
from moe_next import binary_id
from qkv_device import produce

pipe = norm.pipeline
shared = pipe.shared


def raw(page):
    return page.codes.as_strided((page.codes.size(0), page.codes.stride(0)),
                                 (page.codes.stride(0), 1)).view(torch.uint8)


def confirm(data, pages, q, base, qa):
    from qkv_replay import check, reference

    assert torch.equal(q.codes, qa.codes) and torch.equal(q.scales, qa.scales), "Query codes / scales"
    for x, y in zip(base, pages, strict=True):
        assert torch.equal(raw(x), raw(y)), "Physical cache bytes or scale plane"
    value = check(data, pages, q, reference(data))
    assert all(0 <= x < .01 for x in value.values()), value
    return value


class Producer:
    def __init__(self, setting, layout="round"):
        from qkv_study import MODES
        assert layout in MODES
        self.prefill_method = layout
        self.known = {}
        assert setting in ("both", "prefill", "decode")
        assert not norm._encode_decode_query
        self.setting = setting
        self.method = "round"
        self.decode = setting != "prefill"
        self.prefill = setting != "decode"
        self.hits = self.graph = 0
        self.pending = self.encoded = None
        self.check = False
        self.values = []
        self.ids = {}
        self.base = norm.normalize_and_rotate_qk
        self.writer = shared.write_paged_kv
        self.encoder = shared.quantize_token_heads
        self.o_rows=None
        if Path("/work/o-row-plan").exists():
            from o_live import OutputRows
            plan=Path("/work/o-row-plan").read_text().strip()
            assert plan in ("audit","normal") and setting=="both"
            self.o_rows=OutputRows(pipe,self,plan=="audit")
        if self.decode:
            # Compile before graph capture. No model data used for this step.
            from qkv_replay import make, empty_cache
            pages, _ = empty_cache(520)
            for t in (torch.int64, torch.int32):
                produce(*make(1, 520, t, 157), *pages, self.method)
        norm.normalize_and_rotate_qk = self.defer
        shared.write_paged_kv = self.update
        shared.quantize_token_heads = self.consume

    def defer(self, *args, **layout):
        qkv = args[0]
        n = qkv.shape[0]
        active = (n == 8192 and shared._RECORD_PREFILL and (self.prefill or self.check)) or (
            n == 1 and self.decode and shared._COUNT_CAPTURE and torch.cuda.is_current_stream_capturing())
        if not active:
            return self.base(*args, **layout)
        assert not layout.get("encode_query") and layout["round_products"]
        assert self.pending is None and self.encoded is None and len(args) == 7
        assert not norm._verify_prefill
        self.pending = args
        return qkv[:, :4096], qkv[:, 4096:4608]

    def validate(self, data, pages, q, old):
        from qkv_replay import dispatch, empty_cache
        n = len(data[-1])
        base, _ = empty_cache(pages[0].codes.size(0))
        for a, b in zip(base, old, strict=True):
            raw(a).copy_(b)
        ctrl, _ = dispatch(data, base, "control")
        test = dict(index=self.hits, rows=n, prefill=confirm(data, pages, q, base, ctrl))
        # Replay a real projected row with the exact Decode geometry, without
        # modifying live pages or making any claim that it is a generated token.
        piece = list(data)
        for i in (0, 3, 7):
            piece[i] = piece[i][-1:]
        y, _ = empty_cache(520)
        z, _ = empty_cache(520)
        one, code = produce(*piece, *y, self.method)
        other, _ = dispatch(piece, z, "control")
        test.update(row=confirm(piece, y, one, z, other), row_binary=binary_id(code))
        self.values.append(test)

    def update(self, key, value, slots, k, v, *, value_head_scales=None):
        if self.pending is None:
            return self.writer(key, value, slots, k, v, value_head_scales=value_head_scales)
        assert value_head_scales is None and self.encoded is None
        x = self.pending[0]
        assert key.shape == value.shape == (len(x), 4, 128)
        assert key.data_ptr() == x.data_ptr() + 4096 * 2 and value.data_ptr() == x.data_ptr() + 4608 * 2
        data = (*self.pending, slots)
        old = [raw(w).clone() for w in (k, v)] if self.check else None
        n = len(x)
        self.encoded, handle = produce(*data, k, v, self.prefill_method if n>1 else self.method)
        if n not in self.ids or self.check:
            ident = binary_id(handle)
            assert self.ids.setdefault(n, ident) == ident
        if self.check:
            self.validate(data, (k, v), self.encoded, old)
        if n > 1:
            assert pipe._prefill_feature("prefill_kv_encode")
            pipe._record_feature("prefill_kv_encode")

    def consume(self, q, bits=8):
        if self.pending is None:
            return self.encoder(q, bits=bits)
        x = self.pending[0]
        assert q.data_ptr() == x.data_ptr() and q.shape == (len(x), 32, 128) and bits == 8
        assert self.encoded is not None
        result = self.encoded
        self.pending = self.encoded = None
        if len(x) > 1:
            self.hits += 1
            assert pipe._prefill_feature("prefill_q_encode")
            pipe._record_feature("prefill_q_encode")
        else:
            self.graph += 1
        return result

    def set_prefill_layout(self, layout):
        from qkv_study import MODES
        assert layout in MODES and self.setting == "both" and self.graph==48
        assert self.pending is None and self.encoded is None and not self.check
        if 8192 in self.ids:
            value = self.ids.pop(8192)
            assert self.known.setdefault(self.prefill_method,value)==value
        self.values.clear()
        self.prefill_method = layout
        if layout in self.known:
            self.ids[8192]=self.known[layout]
        return layout

    def finish(self):
        assert self.pending is None and self.encoded is None
        assert self.graph == (48 if self.decode else 0)
        assert self.hits == (192 if self.prefill or self.check else 0)
        return dict(method=self.prefill_method, setting=self.setting, calls=self.hits,
                    captured=self.graph, binary=dict(self.ids), checked=self.check,
                    **({"out_rows":self.o_rows.report()} if self.o_rows is not None else {}))

    def check_result(self):
        assert self.check and [x["index"] for x in self.values] == list(range(192))
        self.check = False
        binaries = {x["row_binary"]["sha256"] for x in self.values}
        assert len(binaries) == 1
        if self.decode:
            assert self.ids[1]["sha256"] in binaries, (self.ids[1], binaries)
        return dict(calls=192, producer=dict(self.ids), records=list(self.values), query_exact=True, page_bytes_exact=True,
                    prefill_layout=self.prefill_method, decode_layout=self.method)


class Worker(Frozen):
    def load_model(self, *args, **kwargs):
        result = super().load_model(*args, **kwargs)
        self._joint_producer = Producer(*Path("/work/producer-plan").read_text().strip().split("/"))
        return result
