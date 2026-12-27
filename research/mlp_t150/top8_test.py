import torch
import torch.nn.functional as F
import micro as m
import decode_routing as dr
import top8


def run():
    p = m.arguments()
    p.add_argument("--no-bitonic", action="store_true")
    a = p.parse_args()
    torch.manual_seed(909)
    layers = torch.load(
        f"/fixtures/decode-r{a.rank}.pt", weights_only=True, map_location="cpu"
    )
    cache = [d["logits"].cuda() for d in layers]
    choices = [(False, False), (True, False)]
    if not a.no_bitonic:
        choices += [(False, True), (True, True)]
    results = {}

    def check(name, logits):
        base = dr.matched(logits, 2)
        cur = results[name] = {"rows": len(logits)}
        for win, bit in choices:
            k = str((win, bit))
            w, i, stats = top8.apply(logits, win, bit, report=True)
            stats["ids"] = int((i != base[1]).sum())
            stats["weight"] = int((w != base[0]).sum())
            stats["err"] = float((w - base[0]).abs().max())
            cur[k] = stats
        print("CHECK", name, cur)

    check("decode", torch.cat(cache))
    for k in (0, 1, 2, 3):
        c = m.load(a.rank, k)
        check("real" + str(k), F.linear(c.x, layers[c.layer]["router_weight"].cuda()))
        del c
    for scale in (0.0, 0.0001, 0.01, 1.0, 8.0, 24.0, 220.0):
        check(str(scale), (torch.randn((16384, 128), device="cuda") * scale).bfloat16())
    check("tied", torch.randint(-8, 8, (4096, 128), device="cuda").bfloat16())
    cases = {"original": lambda: [dr.matched(x, 2) for x in cache]}
    for w, b in choices:
        cases[str((w, b))] = lambda w=w, b=b: [top8.apply(x, w, b) for x in cache]
    results["latency"] = m.paired(cases, a.repeats, inner=3)
    print("RESULT", [(k, t["ms"] * 1000 / 48) for k, t in results["latency"].items()])
    m.dump(results)


if __name__ == "__main__":
    run()
