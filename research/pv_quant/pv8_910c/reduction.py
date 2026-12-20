"""Generate private CCE variants for the A3 Softmax reduction ablation.

The exponent range, page selection and dispatch remain fixed. Run with an existing
three- or six-page study directory as source, and one empty destination per
test. Only the reduction in the vector source changes.
"""

import argparse
import shutil
from pathlib import Path


def rewrite(result: str, mode: str) -> str:
    changes = [
        (
            "M",
            """        vmax(a, x, x + 128, 64, 1, 1, 1, 8, 32, 32);
        vmax(b, x + 256, x + 384, 64, 1, 1, 1, 8, 32, 32);
        pipe_barrier(PIPE_V);
        vmax(a, a, b, 64, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vcmax(mx, a, 64, 1, 1, 8, Order_t::ONLY_VALUE);
""",
            """        // 64 rows x (512/16) block maxima. Each repeat emits eight half values.
        vcgmax(a, x, 128, 1, 1, 8);
        vcgmax(a + 1024, x + 16384, 128, 1, 1, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(0, 0xffffffffULL);
        vcmax(mx, a, 64, 1, 1, 2, Order_t::ONLY_VALUE);
""",
        ),
        (
            "S",
            """        vadd(a, x, x + 128, 64, 1, 1, 1, 8, 32, 32);
        vadd(b, x + 256, x + 384, 64, 1, 1, 1, 8, 32, 32);
        pipe_barrier(PIPE_V);
        vadd(a, a, b, 64, 1, 1, 1, 8, 8, 8);
        if (!fine) {
            vadds(x, x, static_cast<__fp16>(-127.5f), 128, 1, 1, 8, 8);
            vadds(x + 16384, x + 16384, static_cast<__fp16>(-127.5f), 128, 1, 1, 8, 8);
        }
        pipe_barrier(PIPE_V);
        vmuls(a, a, static_cast<__fp16>(.5f), 64, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vcadd(rs, a, 64, 1, 1, 8, 0);
""",
            """        // Keep half of the page sum below 65504. The order of summation differs.
        vcgadd(a, x, 128, 1, 1, 8);
        vcgadd(a + 1024, x + 16384, 128, 1, 1, 8);
        pipe_barrier(PIPE_V);
        vmuls(a, a, static_cast<__fp16>(.5f), 16, 1, 1, 8, 8);
        if (!fine) {
            vadds(x, x, static_cast<__fp16>(-127.5f), 128, 1, 1, 8, 8);
            vadds(x + 16384, x + 16384, static_cast<__fp16>(-127.5f), 128, 1, 1, 8, 8);
        }
        pipe_barrier(PIPE_V);
        set_vector_mask(0, 0xffffffffULL);
        vcadd(rs, a, 64, 1, 1, 2, 0);
        set_vector_mask(Mask, Mask);
""",
        ),
    ]
    for key, old, new in changes:
        if key in mode:
            if result.count(old) != 1:
                raise ValueError("Expected original Softmax reduction: " + key)
            result = result.replace(old, new)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("mode", choices=["M", "S", "MS"])
    cli.add_argument("dest", type=Path)
    a = cli.parse_args()
    src = a.source.resolve(strict=True)
    member = Path("kernels/c8_paged_int8_pv_vector.cce")
    edited = rewrite((src / member).read_text(encoding="utf8"), a.mode)
    a.dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    (a.dest / "kernels").mkdir()
    for group in (src, src / "kernels"):
        for f in group.iterdir():
            if f.suffix not in {".py", ".h", ".cce"} or not f.is_file():
                continue
            name = f.relative_to(src)
            if name == member:
                (a.dest / name).write_bytes(edited.encode("utf8"))
            else:
                shutil.copyfile(f, a.dest / name)


if __name__ == "__main__":
    main()
