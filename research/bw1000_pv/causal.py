"""Hold a prefix fixed and change only an unseen Q, K or V on the same device graph."""

import argparse
import json
import math
from pathlib import Path

import torch
from fixtures import encode
from operator_base import Fixture, distance
from pv_op import Candidate
from pv_stage import Native, token_rescue
from stress import cumulative


@torch.no_grad()
def probe(api, f, variant):
    q, k, v = f.q.clone(), f.k.clone(), f.v.clone()
    c = Candidate(f, api, 256, variant)
    graph = torch.cuda.CUDAGraph()
    st = torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        c()
        c()
        with torch.cuda.graph(graph, stream=st):
            out = c()
    torch.cuda.current_stream().wait_stream(st)
    strict = token_rescue(variant)

    def replay():
        graph.replay()
        before = out.clone()
        graph.replay()
        # Keep the old implementation as a negative control only. A
        # matching NaN is still a failure; record its count and location.
        if strict:
            assert torch.isfinite(out).all() and torch.equal(out, before)
        else:
            assert torch.equal(before.view(torch.int16), out.view(torch.int16))
        return before

    def actual_v():
        codes, scales = encode(f.v)
        return (codes.float() * scales[..., None]).half()

    evidence = []

    def compare(case, i, before, ref, heads=slice(None), one=False):
        y = replay()
        until = i + 1 if one else len(y)
        changes = (y[:i] != before[:i]).any(-1)
        ids = torch.nonzero(changes.any(-1)).flatten()
        after = int(torch.count_nonzero(y[until:] != before[until:])) if one else 0
        e = distance(y[i:until, heads], ref[i:until, heads].to(y.dtype))
        flags = c.flags.cpu().int()
        assert int(torch.count_nonzero(flags)) > 0
        evidence.append(
            dict(
                case=case,
                position=i,
                prior_tokens_changed=len(ids),
                earliest=int(ids[0]) if len(ids) else None,
                prior_elements_changed=int(torch.count_nonzero(y[:i] != before[:i])),
                later_changes_if_isolated=after,
                nonfinite=int((~torch.isfinite(y)).sum()),
                nonfinite_in_prefix=int((~torch.isfinite(y[:i])).sum()),
                affected_l2=e if math.isfinite(e) else None,
                repaired_waves=int(torch.count_nonzero(flags)),
                repaired_tokens_per_kv_head=sum(int(x).bit_count() for x in flags.flatten())
                if strict
                else None,
            )
        )
        print(variant, evidence[-1], flush=True)
        if strict:
            assert not evidence[-1]["nonfinite"]
            assert not len(ids) and after == 0 and e < 0.01, evidence[-1]
            expected = (1 if one else 8192 - i) * (1 if case == "value" else 4)
            assert evidence[-1]["repaired_tokens_per_kv_head"] == expected

    try:
        start = replay()
        f.q.zero_()
        f.k.fill_(1.0)
        f.extend(f.keys)
        original = replay()
        vals = actual_v()
        avg = cumulative(vals)
        for i in (8191, 4099):
            f.q[i].fill_(16.0)
            compare("query", i, original, avg, one=True)
            f.q[i].zero_()
        f.q.fill_(16.0)
        f.k.zero_()
        f.extend(f.keys)
        original = replay()
        for i in (8191, 4099):
            f.k[-8192 + i].fill_(1)
            target = vals[-8192 + i].repeat_interleave(8, 0)[None].expand_as(f.q)
            compare("key", i, original, target)
            f.k[-8192 + i].zero_()
        f.q.zero_()
        f.v.copy_(v * 0.01)
        f.extend(f.keys)
        original = replay()
        for i in (8191, 4099):
            f.v[-8192 + i, 1, :].fill_(1024.0)
            compare("value", i, original, cumulative(actual_v()), slice(8, 16))
            f.v[-8192 + i, 1, :].copy_(v[-8192 + i, 1, :] * 0.01)
    finally:
        f.q.copy_(q)
        f.k.copy_(k)
        f.v.copy_(v)
        f.extend(f.keys)
    assert torch.equal(start, replay())
    return evidence


def front_probe(api, f, variant):
    from bench_five import capture
    from pv_stage import FRONT

    lead = FRONT[variant]
    f.q.zero_()
    c = Candidate(f, api, 256, variant)
    graph, out = capture(c)
    old = f.v.clone()
    initial = out.clone()
    assert torch.isfinite(initial).all()
    tests = []
    # An injection inside the fitting interval changes its distribution.
    # No earlier output may change, even by one bit. Use a uniform query so
    # the last visible token is guaranteed to be observable.
    for i in (15, 255, 256, lead // 2 + 7, lead - 1, lead, lead + 17, 8191):
        f.v[i].fill_(32)
        graph.replay()
        future = out.clone()
        assert torch.isfinite(future).all()
        prev = int(torch.count_nonzero(future[:i].view(torch.int16) != initial[:i].view(torch.int16)))
        later = int(torch.count_nonzero(future[i:] != initial[i:]))
        assert prev == 0 and later > 0, (variant, i, prev, later)
        tests.append(
            dict(
                case="front_value", position=i, prior_elements_changed=prev, visible_elements_changed=later
            )
        )
        f.v.copy_(old)
        graph.replay()
        assert torch.equal(out, initial)
    return tests


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variants", type=int, nargs="+", required=True)
    p.add_argument("--front", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(4)
    api = Native()
    report = dict(binary=api.digest, stage=api.source, complete=False, tests=[])
    for dt in (torch.float16, torch.bfloat16):
        fixture = Fixture(47, 8192 if args.front else 32768, dt, vendor=False)
        for v in args.variants:
            stage = front_probe(api, fixture, v) if args.front else probe(api, fixture, v)
            report["tests"].append(dict(dtype=str(dt), variant=v, token_mask=token_rescue(v), checks=stage))
            Path("causal.json").write_text(json.dumps(report, indent=2) + "\n")
    report["complete"] = True
    Path("causal.json").write_text(json.dumps(report, indent=2) + "\n")
