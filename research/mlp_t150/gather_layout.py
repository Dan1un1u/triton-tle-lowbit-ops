"""Control address pattern independently of the matrix arithmetic and load type."""

import torch
from functools import partial
import candidate
import fanout
import gather
import micro as m


def activate(c, expand):
    data = (
        (c.ec, c.es)
        if not expand
        else fanout.expand(c.codes, c.scales, c.inv, 1, 512, 1)
    )
    return candidate.activation(c, *data, c.counts, torch.bfloat16, "dual_plan")


def main():
    p = m.arguments()
    p.add_argument("--counters", action="store_true")
    opts = p.parse_args()
    rows = []
    for ch in opts.chunks.split(","):
        c = m.setup(m.prepare(m.load(opts.rank, int(ch))))
        r = m.describe(c)
        fns = {
            "dense_only": partial(activate, c, False),
            "dense_expansion": partial(activate, c, True),
        }
        res = r["resources"] = {}
        for bk in (64,):
            perm = c.codes.view(8192, -1, bk).transpose(0, 1).contiguous()
            for lay in [4, 3, 0, 2, 1]:
                for packed in [False, True]:
                    if lay == 4 and packed:
                        continue
                    tag = [
                        "sparse",
                        "striped_total",
                        "striped_only",
                        "dense_ptr",
                        "dense_block",
                    ][lay] + ("_i32" if packed else "_i8")
                    fn = fns[tag] = partial(
                        gather.gathered,
                        c,
                        layout=lay,
                        packed=packed,
                        bk=bk,
                        cached=perm,
                        audit_ir=True,
                        res=res.setdefault(tag, {}),
                    )
                    q, s = fn()
                    assert torch.equal(q, c.q) and torch.equal(s, c.s), (ch, tag)
                    print("CHECK", tag, res[tag]["regs"], flush=True)
        t = r["timings"] = m.paired(fns, opts.repeats)
        print(
            "RESULT", c.layer, {k: round(v["ms"], 4) for k, v in t.items()}, flush=True
        )
        rows.append(r)
        m.dump(rows)
        if opts.counters:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            for tag in (
                "dense_only",
                "dense_block_i8",
                "dense_ptr_i8",
                "sparse_i8",
                "striped_only_i8",
                "sparse_i32",
            ):
                fns[tag]()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            return


if __name__ == "__main__":
    main()
