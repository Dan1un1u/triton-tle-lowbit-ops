"""AIC-only template inserted in the pinned 910C lowerer by carry_study."""

import re
from textwrap import indent


def transform(base, call, sync, run_qk, run_pv, *, fused):
    """Advance an old PV drain into the next query task on the same site.

    A released slot carries the next task's QK whose page number equals the
    slot index. Its score and the old result are disjoint. The AIV continues
    to receive PV pages in order, and consumes QK only after that old drain.
    """
    launch = "scf.for %launch_id = %site to %tasks step %sites : i32 {\n"
    assert base.count(launch) == 1
    header, body = base.split(launch)
    layout = body[: body.index("  %old_ctrl = ")]
    assert "%bands =" in layout and "%kvhead =" in layout
    init = body[: body.index("  scf.for %band = ")]
    # Re-evaluate exactly the actual task permutation. A site's previous
    # launch is not generally the previous head or the previous query tile.
    symbols = set(re.findall(r"(%\w+) = ", layout)) | {"%launch_id"}
    prev = re.sub(
        r"%\w+",
        lambda m: "%old_" + m[0][1:] if m[0] in symbols else m[0],
        layout,
    )
    first = (
        "scf.for %band = %zero to %three step %one : i32 {\n"
        + indent(run_qk(True), "  ")
        + "}\n"
    )
    hot = (
        "scf.for %band = %three to %bands step %one : i32 {\n"
        + indent(
            "%previous = arith.subi %band, %three : i32\n"
            + run_pv(True, "%previous").split("func.call")[0]
            + call(
                "mix",
                "%key",
                "%value",
                "%scratch",
                "%site",
                "%band",
                "%kvhead",
                "%visible",
            )
            + run_qk(True).split("func.call")[0]
            + sync("qk", 4, 5, sending=True),
            "  ",
        )
        + "}\n"
    )

    def fill(name, paired):
        # Wait P from the previous task before touching either half of the
        # score/P slot. Send the previous PV and next QK on distinct events.
        tag = name + "_even"
        normal = run_pv(True, name)
        if paired:
            fill = (
                normal.split("func.call")[0]
                + call(
                    "carry",
                    "%key",
                    "%value",
                    "%scratch",
                    "%site",
                    name,
                    "%old_kvhead",
                    "%old_bands",
                    "%kvhead",
                )
                + sync("pv", 9, 10, sending=True, even=tag)
            )
        else:
            fill = normal.replace("%kvhead", "%old_kvhead").replace(
                "%visible", "%old_visible"
            )
            fill += call(
                "qk",
                "%key",
                "%scratch",
                "%site",
                name + "_parity",
                "%kvhead",
                "%visible",
            )
        return fill + sync("qk", 4, 5, sending=True, even=tag)

    release = sync("release", 12, sending=False)
    carry = (
        "%old_launch_id = arith.subi %launch_id, %sites : i32\n"
        + prev
        + "%carry_first = arith.subi %old_bands, %three : i32\n"
        + "%carry_last = arith.subi %old_bands, %one : i32\n"
        + "scf.for %stitch = %carry_first to %carry_last step %one : i32 {\n"
        + indent(fill("%stitch", fused), "  ")
        + "}\n"
        + fill("%carry_last", False)
        + release
    )
    # The last page remains on the masked, striped FP16 implementation.
    # A site's final task has no successor; drain all three using the
    # original source, including the last release acknowledgement.
    start = body.index("  %earlier = ")
    end = body.index("  func.call @flagos_paged_pv_cube_end", start)
    drain = body[start:end]
    assert drain.count("func.call @flagos_paged_pv_product") == 3
    assert body.count(indent(release, "  ")) == 1
    return (
        header
        + launch
        + init
        + "  %first_task = arith.cmpi eq, %launch_id, %site : i32\n"
        + "  scf.if %first_task {\n"
        + indent(first, "    ")
        + "  } else {\n"
        + indent(carry, "    ")
        + "  }\n"
        + indent(hot, "  ")
        + "  %next_launch = arith.addi %launch_id, %sites : i32\n"
        + "  %last_task = arith.cmpi sge, %next_launch, %tasks : i32\n"
        + "  scf.if %last_task {\n"
        + indent(drain, "  ")
        + indent(release, "    ")
        + "  }\n"
        + body[end:].replace(indent(release, "  "), "")
    )
