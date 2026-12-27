"""Time 4 independent weight matrices. Validate every partial, not only the expert ID."""

from functools import partial
import torch
import micro as m
import router_pack as pk
import router_split as sp


def main():
    p = m.arguments()
    p.add_argument("--rows", type=int, default=1024)
    a = p.parse_args()
    layers = torch.load(
        f"/fixtures/decode-r{a.rank}.pt", weights_only=True, map_location="cpu"
    )
    cases = []
    for ch in a.chunks.split(","):
        c = m.load(a.rank, int(ch))
        w = layers[c.layer]["router_weight"].cuda()
        x = c.x[: a.rows].clone().contiguous()
        d = sp.partials(x, w)
        cases.append((x, [pk.pack(w, j) for j in range(3)], d))

    def abc(cfg, full=False):
        if cfg is None:
            return [sp.combined(x[:1], ws[0]) for x, ws, _ in cases]
        return [pk.joint(x[:1], ws[cfg[0]], *cfg) for x, ws, _ in cases]

    checks = {}
    trials = []
    for mode in [0, 1, 2]:
        for row, block, pid, deli, bn, warps in [
            (False, False, False, False, 16, 1),
            (True, False, False, False, 16, 1),
            (False, True, False, False, 16, 1),
            (False, False, True, False, 16, 1),
            (False, False, False, True, 16, 1),
            (True, False, True, False, 16, 1),
            (False, False, False, False, 32, 1),
            (True, False, False, False, 32, 1),
            (False, False, False, False, 16, 2),
            (True, False, False, False, 16, 2),
        ]:
            if block and mode == 2:
                continue
            cfg = (mode, bn, row, block, pid, deli, warps)
            trials.append(cfg)
    raw = {}
    for split in range(0, len(trials), 15):
        fns = {"current": partial(abc, None)}
        for cfg in trials[split : split + 15]:
            key = str(cfg)
            diff = checks[key] = sum(
                int((pk.project(x, ws[cfg[0]], *cfg) != d).sum()) for x, ws, d in cases
            )
            if not diff:
                fns[key] = partial(abc, cfg)
        data = m.paired(fns, a.repeats, inner=8)
        raw.update(data)
        print(
            "RESULT",
            split,
            "base",
            data["current"]["ms"] * 1000 / len(cases),
            sorted((round(v["ms"] * 1000 / len(cases), 4), k) for k, v in data.items())[
                :5
            ],
        )
        m.dump(dict(mismatch=checks, times=raw, layers=len(cases), rows=a.rows))


if __name__ == "__main__":
    main()
