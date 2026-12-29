"""Paired estimates. All EM and EM differences are fractions, not percent."""
import json
import math
from pathlib import Path

import numpy as np

DOMAINS = ("hotpot", "squad", "lookup")
HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1] / "baselines/kunlun_p800/qwen3-30b-20261229/independent.json"


def interval(draws):
    return np.quantile(draws, [0.025, 0.975]).tolist()


def mcnemar(lost, gained):
    n = lost + gained
    return min(1., 2 * sum(math.comb(n, k) for k in range(min(lost, gained) + 1)) / (1 << n))


def compare(dom, a, b, draws=20000, seed=291222):
    """B - A, preserving the released macro definition rather than pooling EM."""
    rng = np.random.default_rng(seed)
    assert set(dom) == set(DOMAINS) and len(a) == len(b) == len(dom)
    x, y = np.asarray(a, dtype=int), np.asarray(b, dtype=int)
    assert set(x) | set(y) <= {0, 1}
    bootstrap = np.zeros(draws)
    result = {}
    for name in DOMAINS:
        ix = np.array(dom) == name
        diff = (y-x)[ix]
        n = int(ix.sum())
        lost, gained = int((diff < 0).sum()), int((diff > 0).sum())
        samples = rng.multinomial(n, [lost/n, gained/n, (n-lost-gained)/n], size=draws)
        delta = (samples[:, 1] - samples[:, 0]) / n
        bootstrap += delta / 3
        result[name] = dict(n=n, left=int(x[ix].sum()), right=int(y[ix].sum()),
                            lost=lost, gained=gained, change=float(diff.mean()),
                            ci=interval(delta), discordance_exact_p=mcnemar(lost, gained))
    scores = [sum(v[k]/v["n"] for v in result.values())/3 for k in ("left", "right")]
    return dict(by_domain=result, left=scores[0], right=scores[1],
                change=scores[1]-scores[0], ci=interval(bootstrap))


def previous():
    p = json.loads(OLD.read_bytes())
    dom = [dict(H="hotpot", S="squad", L="lookup")[d] for d in p["domain_order"]]
    by = {arm: list(map(int, p["scores"][key]["by_item"])) for arm, key in
          zip("ABF", ["bf16", "w8a8", "portable"], strict=True)}
    pairs = {a+b: compare(dom, by[a], by[b]) for a, b in ("AB", "BF", "AF")}
    return dict(order=p["input_order_sha256"], previous=by, domains=dom, pairs=pairs)


if __name__ == "__main__":
    print(json.dumps(previous()["pairs"], indent=2))
