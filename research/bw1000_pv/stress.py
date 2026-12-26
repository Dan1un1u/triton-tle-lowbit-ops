"""Real graph stress cases with independent PyTorch rescue oracles."""

import argparse
import json
from pathlib import Path

import torch
from fixtures import encode
from operator_base import Fixture, distance
from pv_op import Candidate
from pv_stage import Native, policy, refit, shift_limits, v_guard


def cumulative(v, missing=False):
    s = v.float().cumsum(dim=0)
    den = torch.arange(1, len(v) + 1, device=v.device, dtype=torch.float32)
    if missing:
        s = s - v[192:256].float().sum(0)
        den -= 64
    rows = s[-8192:] / den[-8192:, None, None]
    return rows.repeat_interleave(8, dim=1)


def test(api, variant, dtype):
    f = Fixture(47, 32768, dtype, vendor=False)
    c = Candidate(f, api, 256, variant)
    size = policy(variant)[1] * 16
    all_flags = 65536 * 4 // size
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        x = c().clone()
        c()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph, stream=stream):
            out = c()
    torch.cuda.current_stream().wait_stream(stream)

    def play(flags):
        graph.replay()
        y = out.clone()
        count = int(torch.count_nonzero(c.flags))
        assert flags == count, (flags, count)
        assert torch.isfinite(y).all()
        graph.replay()
        assert torch.equal(y, out)
        return y

    raw = f.v
    codes, scales = encode(raw)
    values = (codes.float() * scales[..., None]).half()
    ref = cumulative(values)
    reports = []

    def compare(name, expected, flags):
        y = play(flags)
        delta = distance(y, expected.to(dtype))
        if name in {"original", "restored"}:
            assert flags == 0 and torch.equal(y, expected)
        assert delta < 0.01, (name, delta)
        reports.append(dict(test=name, flags=flags, elements=y.numel(), l2=delta))

    compare("original", x, 0)
    q, k = f.q.clone(), f.k.clone()
    # All visible keys are equal. Even when every logit underflows the
    # expected FP16-V result is the mean over the valid causal prefix.
    f.k.fill_(1.0)
    f.extend(f.keys)
    f.q.fill_(-16.0)
    compare("uniform_underflow", ref, all_flags)
    f.q.fill_(16.0)
    compare("uniform_overflow", ref, all_flags)
    stored = f.table[0, 3].clone()
    f.table[0, 3] = -1
    compare("missing_interior_page", cumulative(values, True), all_flags)
    f.table[0, 3] = stored
    # Only one historical slab has large logits. The FP16 online path
    # rounds all other exp2(-261...) weights to zero.
    f.k.zero_()
    f.k[256:8192].fill_(1.0)
    f.extend(f.keys)
    focused = values[256:8192].float().mean(0).repeat_interleave(8, 0)
    compare("interior_peak", focused[None, :, :].expand_as(f.q).contiguous(), all_flags)
    # Mix one large-query wave per head with the ordinary P127 path.
    # On retained rows, changing Q elsewhere cannot alter a single bit.
    f.q.fill_(0.0)
    regular = play(0)
    n = size // 8
    f.q[:n].fill_(16.0)
    regular[:n] = focused.to(dtype)
    compare("one_wave_per_head", regular, 4)
    keep = f.table.clone()
    f.table.fill_(-1)
    compare("no_readable_pages", torch.zeros_like(x), all_flags)
    f.table.copy_(keep)
    if variant in (608, 609, 610) or v_guard(variant):
        original = f.v.clone()
        f.q.zero_()
        f.k.zero_()
        f.v.zero_()
        f.v[8192:, 1, :].fill_(1.0)
        f.extend(f.keys)
        expected = cumulative(f.v)
        if v_guard(variant):
            if refit(variant):
                # An old step is visible to this estimator. It should no longer
                # provoke any overflow or rescue. A genuinely unseen one must.
                compare("visible_step_in_history", expected, 0)
                for shift in (0, 4096):
                    f.v.zero_()
                    f.v[f.keys - 8192 + shift :, 1, :].fill_(1.0)
                    f.extend(f.keys)
                    compare("unseen_step_at_" + str(shift), cumulative(f.v), (8192 - shift) * 8 // size)
            else:
                compare("constant_then_step_one_head", expected, all_flags // 4)
        else:
            graph.replay()
            z = out.clone()
            reports.append(
                dict(
                    test="unprotected_constant_then_step_one_head",
                    nonfinite=int((~torch.isfinite(z)).sum()),
                    flags=int(torch.count_nonzero(c.flags)),
                )
            )
        if variant >= 773:
            # A moderate step is representable in FP16. It can nevertheless
            # saturate an entire group of INT8 codes. The new kernel extends
            # its FP16 window, without forcing any full-wave rescue.
            for shift in (0, 4096):
                f.v.zero_()
                f.v[:, 1, :] = 1.0
                f.v[f.keys - 8192 + shift :, 1, :] = 3.0
                f.extend(f.keys)
                expected = cumulative(f.v).to(dtype)
                out_shift = play(0)
                err = distance(out_shift, expected)
                if shift_limits(variant)[0]:
                    assert err < 0.01
                    position = c.prepare(f.q8)[-1][1028:1032].tolist()
                    assert position == [65536, f.keys - 8192 + shift, 65536, 65536]
                reports.append(
                    dict(test="moderate_step_at_" + str(shift), flags=0, elements=expected.numel(), l2=err)
                )
        f.v.copy_(original)
    f.k.copy_(k)
    f.q.copy_(q)
    f.extend(f.keys)
    compare("restored", x, 0)
    return reports


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--variant", type=int, required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    api = Native()
    data = dict(binary=api.digest, stage=api.source, variant=args.variant, tests={})
    for dtype in [torch.float16, torch.bfloat16]:
        data["tests"][str(dtype)] = test(api, args.variant, dtype)
        print(dtype, data["tests"][str(dtype)], flush=True)
    Path("stress.json").write_text(json.dumps(data, indent=2) + "\n")
