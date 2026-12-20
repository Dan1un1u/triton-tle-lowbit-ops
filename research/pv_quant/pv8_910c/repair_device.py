"""Check a guarded layer on both ranks with identical prefix and K/V packing."""

import inspect
import sys
from functools import partial
from statistics import median

from boundary_device import (
    CFG, Path, Study, capture, error, fingerprint, graph_samples, save, sha256, torch,
)
from guard_workers import distribute

SOURCE = "25c8fa1bd896004c6a18f25e05000ace96179ff522d09787987a1fee5e3af4ae"


def check(module):
    p = Path(inspect.getfile(module.token_prefill_grouped_output.fn))
    digest = sha256(p.read_bytes()).hexdigest()
    assert digest == SOURCE
    body = inspect.getsource(module.token_prefill_grouped_output.fn)
    assert body.count("tl.load(enabled + worker)") == 1
    assert "if (left == 0) | (right == 0):" in body
    return digest


def one(s, name, span, hits):
    with distribute(s.shared, span, hits):
        s.custom(name)


def measure(s, name, graphs, flags, rank, layer, raw, cache, tensors):
    values = {}
    assert all(
        torch.equal(t[:64].cpu(), cache[k])
        for t, k in zip(s.kv, ("k", "v"), strict=True)
    )
    # A new tail must be written on each replay. Check with zeroed buffers.
    ref = None
    for span, graph in graphs.items():
        s.kv[0][48:64].zero_()
        s.kv[1][48:64].zero_()
        s.outputs[name].zero_()
        graph()
        y = s.outputs[name].cpu()
        mask = flags[span].cpu()
        if ref is None:
            ref, old = y, mask
        assert torch.equal(y, ref) and torch.isfinite(y).all()
        assert torch.equal(mask, old)
        assert torch.equal(s.shared.query.codes.cpu(), raw["qc"])
        assert torch.equal(s.shared.query.scales.cpu(), raw["qs"])
        assert all(
            torch.equal(t[:64].cpu(), cache[k])
            for t, k in zip(s.kv, ("k", "v"), strict=True)
        )
        values[span] = fingerprint(y)
    assert name != "s8" or ref.equal(raw["bf"])
    rejects = (~old.bool().all(1)).nonzero().flatten().tolist()
    for graph in graphs.values():
        graph()
    torch.npu.synchronize()
    times = graph_samples(graphs, CFG["rounds"])
    assert s.outputs[name].cpu().equal(ref)
    for span, graph in graphs.items():
        graph()
        assert s.outputs[name].cpu().equal(ref)
        assert flags[span].cpu().equal(old)
    print("TIMED", rank, name, len(rejects),
          [(k, round(median(v), 4)) for k, v in times.items()], flush=True)
    return {
        "rank": rank, "layer": layer, "name": name,
        "qkv": [fingerprint(t) for t in (*tensors, cache["sk"], cache["sv"])],
        "saved": fingerprint(raw["bf"]), "output": values, "rejects": rejects,
        "flags": fingerprint(old.bool()), "times": times, **error(ref, raw["bf"])
    }


@torch.inference_mode()
def main(out):
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = False
    torch.set_num_threads(4)
    assert torch.npu.device_count() == 1 and __debug__
    layer = 2
    assert layer not in CFG["policy"]["layers"]["32768"]
    s = Study(out)
    rec = {"config": CFG, "completed": False, "kernels": s.binary,
           "source": check(s.shared.module), "records": [], "hits": {}}
    save(out, rec)
    for name in ("s8", "three"):
        graphs, flags = {}, {}
        hits = []
        for rank in (1, 0):
            src = s.load(rank, layer)
            if not graphs:
                for span in CFG["spans"]:
                    graphs[str(span)] = capture(partial(one, s, name, span, hits))
                    flags[str(span)] = s.shared.reject_flags
                    print("CAPTURE", name, span, flush=True)
                assert sorted(set(hits)) == sorted(CFG["spans"][1:])
                rec["hits"][name] = list(hits)
            rec["records"].append(measure(s, name, graphs, flags, rank, layer, *src))
            save(out, rec)
    rec["completed"] = True
    save(out, rec)
    print("DONE", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
