"""CPU-only V controls on identical C8 captures and identical sampled queries.

Use after score_path.py. Keep the two anchors or more of V before cache
rounding. Widen all V scales by 2x or 4x in two separate diagnostics.
No run-time policy is selected and no device code is modified.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

from threshold_variant import one

BASE = Path(__file__).resolve().parent
INPUT = "48ae57cf9deed185a825b3f3cbc36c9b1c57e5aa061bb57e373ae7c3a48a4e06"
PREFIXES = (2, 16, 128)
FACTORS = (2, 4)

PREPARE = """
        prefix = {}
        for n in (2, 16, 128):
            # Splice directly to avoid any cancellation from subtracting partial PVs.
            prefix[f"first_{n}"] = torch.cat((v0[:n], v1[n:]))
            clipped_prefix[n] += int((unbounded[:n] != v[:n]).sum())
        for n in (2, 4):
            candidate = sv * n
            codes = (v0 / candidate).round()
            new_clip[n] += int((codes.abs() > 127).sum())
            prefix[f"scale_{n}"] = (codes.clamp(-127, 127) * candidate).bfloat16().float()
"""

EVALUATE = """
                logits = score_reference(dot, qs, False)
                frozen = prob(torch.where(reject, full, logits))
                group = {
                    "reference": original @ v0,
                    "v_only": original @ v1,
                    "no_v_limit": original @ unlimited,
                    "s8_1024": frozen @ v1,
                    "s8_no_v_limit": frozen @ unlimited,
                    "s8_exact_v": frozen @ v0,
                }
                for name, value in prefix.items():
                    group["v_" + name] = original @ value
                    group["s8_" + name] = frozen @ value
"""

RESULT = """
    print("checked", layer, rank, rows, flush=True)
    return dict(rank=rank, layer=layer, rows=rows, fallback=diverted, clip_v=clip_v,
                prefix=clipped_prefix, wide=new_clip, score=error, reference=record["saved"])
"""


def transform(source):
    if hashlib.sha256(source).hexdigest() != INPUT:
        raise RuntimeError("Use the verified CPU reference")
    text = source.decode("utf8")
    text = one(text, "    clip_v = 0", """    clip_v = 0
    clipped_prefix = dict.fromkeys((2, 16, 128), 0)
    new_clip = dict.fromkeys((2, 4), 0)""")
    marker = "        for h in range(g * 8, (g + 1) * 8):"
    text = one(text, marker, PREPARE + marker)
    begin = text.index("                key = prob((q @ k1.T)")
    finish = text.index("                for key_name, data in group.items():", begin)
    text = text[:begin] + "                full = dot * (qs * inv)\n" + EVALUATE + text[finish:]
    text = text[:text.index("    adjacent = {")] + RESULT + text[text.index("\n\ndef main():"):]
    compile(text, "prefix_probe.py", "exec")
    return text.encode("utf8")


def stage(dest):
    result = transform((BASE / "score_path.py").read_bytes())
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    for p in ("contract.py", "full_reference.py"):
        shutil.copyfile(BASE / p, dest / p)
    (dest / "prefix_probe.py").write_bytes(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    stage(parser.parse_args().dest)
