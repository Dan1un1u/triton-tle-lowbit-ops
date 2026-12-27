"""Check the two receive orders before running a real two-rank operation."""

import torch

import micro as m
import tp_codec as tc
from tp_codec_test import contract
import reference as ref


def main():
    a = m.arguments().parse_args()
    report = []
    for ci in a.chunks.split(","):
        p = [m.setup(m.prepare(m.load(r, int(ci)))) for r in (0, 1)]
        for f, g in [(9, 4), (9, 8), (9, 16), (12, 512)]:
            gold = sum(contract(c.out, f, g) for c in p)
            if f == 9:
                gold = gold * (1.0 / 127.0)
            gold = gold.bfloat16()
            code = [tc.encode(c.y, c.weights, f, g) for c in p]
            total = code[0] + code[1]
            raw = tc.restore(torch.cat(code), f, g)
            x, y = [tc.unpack_sum(z, total, f, g) for z in code]
            before = [tc.unpack_sum(z, total, f, g, delay=False) for z in code]
            status = dict(
                early_mismatch=int((before[0] != before[1]).sum()),
                chunk=int(ci),
                mode=[f, g],
                sum_diff=int((x != y).sum()),
                exchange0=int((x != raw).sum()),
                exchange1=int((y != raw).sum()),
                error0=ref.compare(x, gold),
                error1=ref.compare(y, gold),
            )
            print("RESULT", status)
            assert status["sum_diff"] == status["exchange0"] == status["exchange1"] == 0
            report.append(status)
        m.dump(report)
        del p


if __name__ == "__main__":
    main()
