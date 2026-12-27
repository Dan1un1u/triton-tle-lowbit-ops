"""Compare same route assignments and complete input-to-local-output path."""

from functools import partial
import torch
import micro as m
import candidate
import order


def main():
    p = m.arguments()
    p.add_argument("--atomic", action="store_true")
    p.add_argument("--scantail", action="store_true")
    a = p.parse_args()
    out = []
    for k in a.chunks.split(","):
        c = m.setup(m.prepare(m.load(a.rank, int(k))))
        gold = torch.sort(c.ids.flatten().cpu(), stable=True)
        stable = torch.equal(gold.indices.to(c.routes.dtype), c.routes.cpu())
        hist = {}
        methods = dict(vendor=partial(m.route, c))
        configs = [
            (128, 1),
            (256, 1),
            (256, 2),
            (512, 1),
            (512, 2),
            (512, 4),
            (1024, 4),
        ]
        for b, w in configs:
            for r in [1, 2, 4] if a.scantail else [1]:
                key = str((b, w, r))
                fn = methods[key] = partial(order.sort, c.ids, b, w, not a.atomic, r)
                inv, ix, cnt, (ends, g, d) = fn()
                assert torch.equal(cnt, c.counts.flatten())
                assert torch.equal(
                    inv[ix.long()], torch.arange(65536, device=ix.device)
                )
                assert torch.equal(c.ids.flatten()[ix.long()].cpu(), gold.values)
                assert torch.equal(g, c.gb[1]) and torch.equal(d, c.db[1])
                hist[key] = int((ix != c.routes).sum())
                if not a.atomic:
                    assert torch.equal(ix.cpu(), gold.indices.to(ix.dtype))
        times = m.paired(methods, a.repeats, inner=5)
        print(
            "RESULT",
            k,
            "stable",
            stable,
            [(n, round(x["ms"] * 1000, 2)) for n, x in times.items()],
        )

        def chain(fn, r):
            y = candidate.products(
                c, c.codes, c.scales, c.ids, r, torch.bfloat16, "dual_flow"
            )
            return m.reduce(c, y)

        blocks = {}
        for name in ["vendor"] + [
            v[1]
            for v in sorted((x["ms"], n) for n, x in times.items() if n != "vendor")[:2]
        ]:
            r = (
                m.ixf.moe_compute_token_index
                if name == "vendor"
                else lambda ids, experts, fn=methods[name]: fn()
            )
            blocks[name] = partial(chain, name, r)
            assert torch.equal(blocks[name](), c.out)
        full = m.paired(blocks, a.repeats)
        print("RESULT", k, "path", [(n, round(x["ms"], 4)) for n, x in full.items()])
        out.append(
            dict(
                **m.describe(c), stable=stable, timings=times, reordered=hist, full=full
            )
        )
        m.dump(out)


if __name__ == "__main__":
    main()
