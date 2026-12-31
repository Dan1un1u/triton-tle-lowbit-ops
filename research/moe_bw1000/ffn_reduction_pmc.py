"""M263. Same buffers, program, grid and math as the clock experiment.

Only the launch allocation changes. Hardware counters come from the original
programs without timestamps. Operator times come separately from M247d.
"""
from copy import copy

import torch

from ffn_elf_capacity import bound
from ffn_pmc import profile, _copy_128
from ffn_residency import Program
from ffn_wave_area import study as reconstruct
from moe_next import binary_id


def study(paths, report, args, load, oracle, check):
    assert args.pmc and not (args.decode or args.map_ir or args.message_pmc or args.edge_pmc)
    assert args.gate_schedule == args.down_schedule == "write_s"
    assert args.wave_pmc in (0, 60, 120)
    d = load(paths[args.wave_pmc // 60])
    assert d["call"] == args.wave_pmc and "next_gamma" in d
    assert report["device"]["warp_size"] == 64

    def prepare(record, original, r):
        pending = {}
        def observe(key, k, n, inputs, reference, *_):
            assert key not in pending
            inputs = list(inputs)
            if key == "gate":
                codes = inputs[0]
                assert codes.stride() == (2112, 1) and not codes.storage_offset()
                inputs[0] = codes.as_strided((8192, 2112), (2112, 1))
                inputs[0][:, 2048:].zero_()
            sizes = [k.metadata.shared]
            sizes += [36864] if key in ("gate", "down") else [16384, 20480, 32768]
            assert sizes == sorted(set(sizes))
            # The standard replay loader hashes the final output and reserves
            # the other outputs as independent device buffers. Check every
            # valid byte of every output first at each dynamic allocation.
            replay = Program(k, n, inputs, reference)
            scratch = [torch.full_like(t.view(torch.uint8), 185 + i) for i, t in enumerate(reference[:-1])]
            entries = []
            pending[key] = []
            try:
                for lds in sizes:
                    dst = replay.launch(lds)()
                    assert len(dst) == len(reference)
                    for i, (y, ref) in enumerate(zip(dst, reference)):
                        if key == "post" and i == 0:
                            y, ref = y[:, :2048], ref[:, :2048]
                        assert torch.equal(y.view(torch.uint8), ref.view(torch.uint8)), (key, i, lds)
                    ctrl = copy(k)
                    ctrl.metadata = k.metadata._replace(shared=lds)
                    assert binary_id(k) == binary_id(ctrl)
                    cap = bound(k, n, lds)
                    assert cap["waves_per_cu"] == replay.limits[str(lds)]["waves"]
                    name = key + "_" + str(lds)
                    entries.append(dict(name=name, capacity=cap, exact=True))
                    pending[key].append((name, n, ctrl, inputs + scratch, reference[-1]))
            finally:
                replay.close()
            return entries

        reconstruct((original,), r, args, lambda x: x, oracle, check, observer=observe)
        assert r["verified"] and len(r["tests"]) == 1
        assert r["tests"][0]["correct"]["exact"] and r["tests"][0]["correct"]["ok"]
        # Interleave kernel types. All six graph launches alternate forward and
        # reverse on the same operands. Report both orders to reveal cache bias.
        keys = ("post", "gate", "encode", "down", "joint")
        assert set(pending) == set(keys)
        order = []
        for i in range(4):
            for key in keys:
                if i < len(pending[key]):
                    rec = pending[key][i]
                    order.append(rec[0])
                    record(*rec)
        assert len(order) == len(set(order)) == 16
        rand = torch.Generator(device="cuda").manual_seed(263)
        source = torch.randint(-(2**30), 2**30, (2**25,), device="cuda",
                               generator=rand, dtype=torch.int32)
        target = torch.empty_like(source)
        kernel = _copy_128[(8192,)](source, target, num_warps=4, num_stages=1)
        assert torch.equal(target, source)
        record("copy128", 8192, kernel, [source], target)
        r["paired_lds"] = dict(order=order, reference=r["ref"], site=r["tests"][0])
    profile(d, report, custom=prepare)
