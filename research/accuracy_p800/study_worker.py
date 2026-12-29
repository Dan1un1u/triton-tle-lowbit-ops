"""Observe real pages and the worker-side PV tables, outside measured RPCs.

Only imported by private copies of the two handoff drivers, after graph setup.
The four-table switchback is modelled on the previous crossover.py control.
"""
import hashlib
import json
from pathlib import Path


def stamp(obj):
    return hashlib.sha256(json.dumps(obj, separators=(",", ":")).encode()).hexdigest()


def config():
    return json.loads(Path("/probe/study.json").read_bytes())


class PageAudit:
    def trace_start(self, spec):
        from trace_hooks import Trace
        self._probe = Trace(self,spec)
        self._probe.start()
        return 0

    def trace_end(self):
        rows = self._probe.finish()
        self._probe = None
        return rows

    def pages_start(self, enabled):
        assert getattr(self, "_audit_pages", None) is None
        if not enabled:
            return 0
        [[group]] = self.model_runner.attn_groups
        builder = group.get_metadata_builder(0)
        original = builder.build
        pages = []

        def watch(*args, **kwargs):
            meta = original(*args, **kwargs)
            if meta.num_prefill_tokens == 8192 or len(pages) == 4:
                count = (int(meta.max_kv_len) + 127) // 128
                # Metadata buffers are reused. Keep only the 5 small slices.
                pages.append(meta.block_tables[0, :count].clone())
            return meta

        self._audit_pages = builder, original, pages
        builder.build = watch
        return 0

    def pages_end(self):
        if getattr(self, "_audit_pages", None) is None:
            return None
        builder, original, snapshots = self._audit_pages
        builder.build = original
        self._audit_pages = None
        pages = [p.cpu().tolist() for p in snapshots]
        assert list(map(len, pages)) == [64, 128, 192, 256, 257]
        last = pages[-1]
        assert len(set(last)) == 257 and all(p == last[:len(p)] for p in pages)
        if hasattr(self,"_orders") and last not in self._orders:
            self._orders.append(last)
        return stamp(last)


class Switch:
    def register_matrix(self):
        import compact_full as full
        import pv_features as pv

        assert pv.POLICY == full.POLICY == 29 and pv.MODE == 3
        assert (pv.MERGE, pv.TARGETED, pv.GUARD_OVERLAP) == (1, 8, 1)
        original = full._budgets
        self._observed = None
        self._norm_probe = config()["arms"] in ("U","Z","ZU","n")

        def observed(device, policy):
            assert self._observed is not None and self._observed[0] == policy
            table = original(device, policy)
            self._observed[1] += 1
            self._observed[2] = table
            return table

        full._budgets = observed
        return {k: stamp(pv.budget_matrix(k)) for k in (24, 29)}

    def start_overwrite(self):
        self._replace_counts.clear()
        if hasattr(self,"_representation"):
            self._representation.clear()
        if hasattr(self,"_shadow_prefill"):
            self._shadow_prefill.clear()
        self._stable_enabled = True
        return 0

    def read_overwrite(self, arm):
        counts = dict(self._replace_counts)
        assert counts == {t: 48 for t in (8192, 16384, 24576, 32768)}, counts
        assert len(self._capture_layers) == (48 if arm in ("C","M","N","m","n") else 0)
        proof = {}
        if arm in ("M","N","m","n"):
            ops = {"M":("expert",),"m":("qkv","o")}.get(arm,("expert","qkv","o"))
            assert self._shadow_prefill == {op:192 for op in ops},self._shadow_prefill
            graph={op:sum(k==op for k,_ in self._shadow_graph) for op in ops}
            assert graph == {op:48 for op in ops},graph
            proof = dict(prefill=dict(self._shadow_prefill),capture=graph)
        if arm == "D":
            assert len(self._stable_checks) == 4
        if arm in "GILSWVQ":
            mask=dict(G="qk",I="q",L="k",S="qv",W="kv",V="v",Q="qkv")[arm]
            proof=dict(replaced=dict(self._representation))
            assert proof["replaced"]=={k:192 for k in mask}
        receipt=[]
        if arm in ("C","M","N","m","n"):
            from study_attention import check_o_replay
            receipt=check_o_replay(self)
        return dict(layers=counts,decode_layers=len(self._capture_layers),stable=self._stable_checks,
                    upstream=proof,o_consumer=receipt)

    def switch_policy(self, key):
        import compact_full as full
        import pv_features as pv

        assert self._observed is None and key in (24, 29)
        pv.POLICY = full.POLICY = key
        self._observed = [key, 0, None]
        return stamp(pv.budget_matrix(key))

    def observed_matrix(self):
        import pv_features as pv

        key, hits, table = self._observed
        self._observed = None
        assert table.shape == (48, 4) and hits == 96 and key == pv.POLICY
        target = pv.budget_matrix(key)
        # 24-bit bitfields are exactly representable in fp32.
        assert table.cpu().tolist() == [list(row) for row in target]
        panels = [sum(count for layer in range(48) for _, count in pv.intervals(layer, ctx))
                  for ctx in (24576, 32768)]
        assert (panels == [0, 0]) == (key == 24)
        receipt = dict(key=key, reads=hits, table=stamp(target), panels=panels)
        if self._norm_probe:
            from backends.kunlun_p800 import raw_prefill as raw
            # projection_sample calls set_p800_sram_norm_codes before every request.
            assert raw.PREFILL_SCHEDULED_NORM and raw.PREFILL_SRAM_NORM_CODES
            n = raw.PREFILL_SRAM_NORM_CODE_CALLS
            assert n == 4*(48+47), n
            receipt["norm_calls"] = n
        return receipt


if config()["engine"] == "portable":
    from portable_timeline_worker import PortableTimelineWorker

    class ResearchWorker(PageAudit, Switch, PortableTimelineWorker):
        pass
else:
    from timeline_worker import OfficialTimelineWorker

    class ResearchWorker(PageAudit, OfficialTimelineWorker):
        pass
