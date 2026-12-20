"""Full update-to-output timing for 96 captured 910C layer/rank pairs."""

import sys
from functools import partial
from hashlib import sha256
from pathlib import Path

import torch
import torch_npu
from center_d3 import Center as ShortCenter
from center_runtime import Center
from sweep_device import (
    BASELINE,
    BASELINE_SHA,
    C8_PAGE,
    CFG,
    CONTEXT,
    PINS,
    QUERY,
    ROOT,
    PagedInt8PVLink,
    Replay,
    SharedNZPrefill,
    capture,
    graph_samples,
    save,
    write_prefill,
)
from test_writeback import vendor

START = CONTEXT - QUERY


def get(path):
    return torch.load(path, weights_only=True, mmap=True, map_location="cpu")


def fingerprint(t):
    return sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def error(y, ref):
    a, b = y.float(), ref.float()
    d2 = float((a - b).square().sum(dtype=torch.float64))
    n2 = float(b.square().sum(dtype=torch.float64))
    assert d2 >= 0 and n2 > 0 and d2 / n2 < 1e20
    return {"d2": d2, "n2": n2, "l2": (d2 / n2) ** 0.5}


def delta(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    return int((a != b).sum())


class Reference:
    # Same FP16 implementation, page table and update as test_writeback.cann_calls.
    # Here persistent input buffers let all layers reuse a single device graph.
    def __init__(self, replay):
        self.q, self.k, self.v = (
            x.to(torch.float16) for x in (replay.q, replay.k, replay.v)
        )
        self.kp, self.vp = (
            torch.zeros_like(x, dtype=torch.float16) for x in replay.native
        )
        self.slots = replay.slots
        self.ready = vendor.cann_fp16(
            [replay.device_table], {"tables_ptr": 0}, (self.q, self.kp, self.vp)
        )
        for offset in range(0, CONTEXT, QUERY):
            self.write(offset)

    def write(self, start):
        part = slice(start, start + QUERY)
        torch_npu._npu_reshape_and_cache(
            key=self.k[part],
            value=self.v[part],
            key_cache=self.kp,
            value_cache=self.vp,
            slot_indices=self.slots[part],
        )

    def set_data(self, q, k, v):
        for dst, src in zip((self.q, self.k, self.v), (q, k, v), strict=True):
            dst.copy_(src)
        for idx in range(0, START, QUERY):
            self.write(idx)

    def complete(self):
        self.write(START)
        self.output = self.ready()


class Study:
    def __init__(self, out):
        self.base = Replay(Path("/real-fixtures"), 0, out.parent)
        base = self.base
        assert base.sha == PINS[0] and BASELINE == "s8" and C8_PAGE == 512
        self.q, self.k, self.v = (t.contiguous() for t in (base.q, base.k, base.v))
        device = self.q.device
        bins = {BASELINE: Path("/shared-scalar/shared-s8.o")}
        bins.update({k: ROOT / (k + ".o") for k in CFG["names"]})
        self.binary = {
            name: sha256(path.read_bytes()).hexdigest() for name, path in bins.items()
        }
        assert self.binary == {BASELINE: BASELINE_SHA, **CFG["binaries"]}
        shared = self.shared = SharedNZPrefill(
            base.module, device, out.parent / "all-layers", bins
        )
        self.kv = tuple(
            torch.zeros((65, 2, 4, 512, 32), device=device, dtype=torch.int8)
            for _ in range(2)
        )
        self.scales = tuple(
            torch.ones((2, 128), device=device, dtype=torch.bfloat16) for _ in range(2)
        )
        self.outputs = {n: torch.empty_like(self.q) for n in bins}
        self.centers = {
            "three": ShortCenter(self.kv[1], self.scales[1]),
            "pv8": Center(self.kv[1], self.scales[1]),
        }
        for n, center in self.centers.items():
            link = PagedInt8PVLink(shared.links[n], center.storage, self.scales[1])
            center.bind(link, wide=False)
            shared.links[n] = link
        shared.links["probe"] = PagedInt8PVLink(
            shared.links["probe"], self.kv[1], self.scales[1]
        )
        self.vendor = Reference(base)
        self.graphs = {}
        self.flags = {}

    def custom(self, n):
        write_prefill(
            (self.k[START:], self.v[START:]), self.scales, self.kv, 64, begin=START
        )
        if n == BASELINE:
            self.shared.prepare_value(self.kv[1], self.scales[1], begin=START)
        elif n in self.centers:
            self.centers[n].prepare()
            self.centers[n].write(START)
        self.shared.run(
            self.q,
            self.kv,
            self.scales,
            CONTEXT,
            self.outputs[n],
            n,
            native_q=True,
            observe=True,
        )

    def capture(self):
        for n in self.outputs:
            self.graphs[n] = capture(partial(self.custom, n))
            self.flags[n] = self.shared.reject_flags
        self.graphs["cann"] = capture(self.vendor.complete)
        self.vendor_output = self.vendor.output
        assert list(self.graphs) == ["s8", "probe", "three", "pv8", "cann"]

    def load(self, rank, layer):
        path = Path(f"/live/pv-r{rank}")
        raw = get(path / f"rows-{layer}-32768.pt")
        cache = get(path / f"cache-{layer}.pt")
        inputs = (
            raw["query"],
            get(path / f"key-{layer}.pt"),
            get(path / f"value-{layer}.pt"),
        )
        assert torch.equal(raw["index"], torch.arange(QUERY))
        for src, dst in zip(inputs, (self.q, self.k, self.v), strict=True):
            assert src.shape == dst.shape and src.dtype == dst.dtype == torch.bfloat16
            dst.copy_(src)
        for s, k in zip(self.scales, ("sk", "sv"), strict=True):
            s.copy_(cache[k])
        # Only historical pages are excluded from the timer. Build all pages
        # once, then destroy and verify the 8K tail independently for each graph.
        write_prefill((self.k, self.v), self.scales, self.kv, 64)
        self.shared.prepare_value(self.kv[1], self.scales[1])
        for c in self.centers.values():
            c.prepare()
            c.write(0)
        self.vendor.set_data(self.q, self.k, self.v)
        self.shared.prepare_query(self.q, self.scales[0], BASELINE, native_q=True)
        return raw, cache, inputs

    def run(self, rank, layer):
        raw, cache, inputs = self.load(rank, layer)
        if not self.graphs:
            self.capture()
        # Independent direct results support checks on freshly updated graph inputs.
        self.vendor.complete()
        fp = self.vendor.output.cpu()
        assert (
            fp.dtype == torch.float16
            and fp.shape == raw["bf"].shape
            and fp.isfinite().all()
        )
        self.custom(BASELINE)
        cached = [t[:64].cpu() for t in self.kv]
        code = self.shared.query.codes.cpu()
        scales = self.shared.query.scales.cpu()
        direct = self.outputs[BASELINE].cpu()
        qkv_delta = {
            "qc": delta(code, raw["qc"]),
            "qs": delta(scales, raw["qs"]),
            "k": delta(cached[0], cache["k"]),
            "v": delta(cached[1], cache["v"]),
        }
        details = {
            "rank": rank,
            "layer": layer,
            "policy": "pv8" if layer in CFG["policy"]["layers"]["32768"] else "three",
            "qkv_differences": qkv_delta,
            "qkv": [fingerprint(t) for t in (*inputs, cache["sk"], cache["sv"])],
            "frozen_vs_saved": error(direct, raw["bf"]),
            "saved": fingerprint(raw["bf"]),
            "measures": {},
        }
        if not any(qkv_delta.values()):
            assert direct.equal(raw["bf"])
        for n, target in self.outputs.items():
            if n != BASELINE:
                self.custom(n)
            expected = target.cpu()
            self.kv[0][48:64].zero_()
            self.kv[1][48:64].zero_()
            self.shared.query.codes.zero_()
            self.shared.query.scales.zero_()
            if n in self.centers:
                c = self.centers[n]
                c.storage[48:64].zero_()
                c.center.zero_()
                c.packed.zero_()
            if n == BASELINE:
                self.shared.values_bf16[-64:].zero_()
            target.zero_()
            self.graphs[n]()
            y = target.cpu()
            assert y.equal(expected) and y.isfinite().all(), (
                n,
                rank,
                layer,
                "tail replay",
            )
            assert self.shared.query.codes.cpu().equal(code)
            assert self.shared.query.scales.cpu().equal(scales)
            for j, t in enumerate(self.kv):
                assert t[:64].cpu().equal(cached[j])
            mask = self.flags[n].cpu().bool()
            details["measures"][n] = {
                "rejects": int((~mask.all(1)).sum()),
                "flags": fingerprint(mask),
                "output": fingerprint(y),
                **error(y, direct),
            }
        self.vendor_output.zero_()
        self.graphs["cann"]()
        assert self.vendor_output.cpu().equal(fp)
        details["cann"] = fingerprint(fp)
        # Equal number of each cyclic ordering. Exclude every host transfer and check.
        for call in self.graphs.values():
            call()
        torch.npu.synchronize()
        details["times"] = graph_samples(self.graphs, CFG["rounds"])
        for n, x in self.outputs.items():
            assert fingerprint(x.cpu()) == details["measures"][n]["output"]
        assert self.vendor_output.cpu().equal(fp)
        return details


@torch.inference_mode()
def main(out):
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = False
    torch.set_num_threads(4)
    assert torch.npu.device_count() == 1 and __debug__
    s = Study(out)
    r = {"config": CFG, "completed": False, "kernels": s.binary, "records": []}
    for layer in range(CFG["layers"]):
        for rank in (0, 1):
            t = s.run(rank, layer)
            print(
                "REAL",
                rank,
                layer,
                t["qkv_differences"],
                t["policy"],
                [round(100 * v["l2"], 4) for v in t["measures"].values()],
                flush=True,
            )
            r["records"].append(t)
        if layer % 8 == 0:
            save(out, r)
    r["completed"] = True
    save(out, r)
    print("DONE", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
