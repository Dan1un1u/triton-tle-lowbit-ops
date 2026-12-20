"""Generate the unchanged C8 tail body with a device-provided iteration order."""

import argparse
from hashlib import sha256
from pathlib import Path

SOURCE = "25c8fa1bd896004c6a18f25e05000ace96179ff522d09787987a1fee5e3af4ae"
RELATIVE = Path("qk-prefill-resident-all-valid-full-v2/attention_sparse_fallback.py")


def make(text):
    content = text.replace("\r\n", "\n")
    if sha256(content.encode("utf8")).hexdigest() != SOURCE:
        raise ValueError("Expected the original all-valid C8 repair")
    start = content.rindex("@triton.jit", 0, content.index("def token_prefill_grouped_output("))
    end = content.index("\n@triton.jit", content.index("def token_prefill_grouped_output("))
    body = content[start:end]
    old = """    start = worker * SPAN
    stop = tl.minimum(start + SPAN, STATE_TASKS)
    if tl.load(enabled + worker) != 0:
        for logical in range(start, stop):
"""
    new = """    stop = tl.load(rejected_count)
    if worker < stop:
        for repair_index in range(worker, stop, SPAN):
            logical = tl.load(task_ids + repair_index)
"""
    # Never shadow the inner Cube or Vector slot. FlagTree will otherwise
    # generate a loop-carried ub.poison that cannot be lowered by HIVM.
    assert "repair_index" not in body
    assert body.count(old) == 1 and body.count("enabled") == 2
    assert body.count("logical % TILES") == 1 and body.count("tl.program_id(0)") == 1
    assert "if (left == 0) | (right == 0):" in body
    out = body.replace(old, new).replace("token_prefill_grouped_output(", "ordered_repair(")
    out = out.replace("    enabled, output,", "    task_ids, rejected_count, output,")
    assert out.count("task_ids") == out.count("rejected_count") == 2
    assert out.split(new, 1)[1] == body.split(old, 1)[1]
    compile(out, "private_repair.py", "exec")
    return out


def stage(stage, root):
    src = (root / RELATIVE).read_text(encoding="utf8")
    result = make(src).encode("utf8")
    target = stage / "private_repair.py"
    with target.open("xb") as out:
        out.write(result)
    return sha256(result).hexdigest()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original", type=Path)
    p.add_argument("stage", type=Path)
    a = p.parse_args()
    print(stage(a.stage, a.original))
