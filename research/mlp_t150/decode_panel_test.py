"""Compare weights in K slabs vs the same unmodified code and original Decode kernels."""

import torch
import micro as m
import decode_test as dt
import decode_verify as dv
import decode_kernels as dk
import decode_panel as dp


def main():
    ap = m.arguments()
    ap.add_argument("--keys", default="g,d")
    ap.add_argument("--counters", action="store_true")
    ap.add_argument("--extended", action="store_true")
    a = ap.parse_args()
    cases = dt.data(a.rank, False)
    report = dict(rank=a.rank, layers=[c.layer for c in cases], bench={})
    if a.counters:
        cases = cases[-1:]
    for key in a.keys.split(","):
        xs = [getattr(c, key) for c in cases]
        gold = [dv.independent(xx) for xx in xs]

        def frozen(xs=xs, key=key):
            return [dt.apply(x, None if key == "g" else dk.DOWN) for x in xs]

        assert all(torch.equal(x, y) for x, y in zip(gold, frozen()))
        configs = (
            [
                (2, 32, 1),
                (4, 32, 1),
                (2, 64, 1),
                (4, 64, 1),
                (4, 128, 1),
                (4, 128, 2),
                (4, 256, 2),
                (8, 32, 2),
                (8, 64, 2),
                (8, 128, 4),
                (2, 128, 1),
            ]
            if key == "g"
            else [
                (8, 32, 1),
                (8, 16, 1),
                (16, 16, 1),
                (8, 8, 1),
                (16, 8, 1),
                (16, 32, 2),
                (4, 16, 1),
                (4, 32, 1),
                (32, 16, 2),
            ]
        )
        if a.extended:
            configs = (
                [
                    (4, 16, 1),
                    (8, 16, 1),
                    (8, 32, 1),
                    (8, 64, 1),
                    (4, 256, 1),
                    (8, 128, 2),
                    (16, 32, 2),
                ]
                if key == "g"
                else [
                    (8, 4, 1),
                    (16, 4, 1),
                    (8, 32, 2),
                    (16, 8, 2),
                    (16, 32, 1),
                    (32, 8, 2),
                ]
            )
        if a.counters:
            configs = configs[:2]

        def prepare(b, words):
            return [dp.pack(x[1], b, words) for x in xs]

        rows = []
        for b, words, w in configs:
            rec = dict(b=b, words=words, w=w, devices={})
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            packed = prepare(b, words)
            end.record()
            end.synchronize()
            rec["repack_per_layer_ms"] = start.elapsed_time(end) / len(xs)

            def run(buf, cfg, res=None):
                return [
                    dp.apply(x, p if buf else None, cfg, res)
                    for x, p in zip(xs, packed)
                ]

            ops = {"current": frozen}
            for g, ch in [(1, True), (16, True), (1, False)]:
                if (768 if key == "g" else 2048) % (b * g):
                    continue
                for buf in (False, True):
                    name = ("panels" if buf else "row") + str(g) + ("c" if ch else "a")
                    cfg = b, words, w, g, ch
                    res = rec["devices"].setdefault(name, {})
                    out = run(buf, cfg, res)
                    assert all(torch.equal(u, v) for u, v in zip(out, gold)), (
                        cfg,
                        name,
                    )
                    ops[name] = lambda buf=buf, cfg=cfg: run(buf, cfg)
            if a.counters:
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStart()
                for name in ("current", "row1c", "panels1c"):
                    ops[name]()
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStop()
                continue
            rec["times"] = m.paired(ops, a.repeats, a.inner)
            rec["us"] = {k: v["ms"] * 1000 / len(xs) for k, v in rec["times"].items()}
            rows.append(rec)
            print(
                "RESULT",
                key,
                b,
                words,
                w,
                rec["us"]["current"],
                sorted(rec["us"].items(), key=lambda kv: kv[1])[:2],
                flush=True,
            )
            report["bench"][key] = rows
            m.dump(report)
            del ops


if __name__ == "__main__":
    with torch.inference_mode():
        main()
