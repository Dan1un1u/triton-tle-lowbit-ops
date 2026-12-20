"""Rotate the 16-lane threshold groups between 512-key PV pages.

Two disjoint padding areas in the C8 scale tensor are enough for a full
cycle plus an eight-group wrap window. The kernel loads them once per
tile into the UB space released by selecting Q scales. No new workspace,
no random state, and no repeated global load for each page.
"""

from hashlib import sha256
from struct import pack

import phase_policy

PAGED = ("roll", "orbit")
CHOICES = (*phase_policy.NAMES, *PAGED)


def order(name):
    if name not in PAGED:
        raise ValueError(name)
    # For a group of sixteen keys, each phase k/16 is used exactly once.
    # The first table only cycles through the 8 even offsets. The second
    # uses all 16 offsets in two interleaved runs.
    shifts = list(range(0, 16, 2))
    if name == "orbit":
        shifts.extend(range(1, 16, 2))
    shifts += shifts[:8]
    return tuple((5 * i + shift) % 16 for shift in shifts for i in range(16))


def offsets(name):
    return tuple(k / 16 - 128 for k in order(name))


def fingerprint(name):
    if name not in PAGED:
        return phase_policy.fingerprint(name)
    values = offsets(name)
    return sha256(pack(f"<{len(values)}e", *values)).hexdigest()


def deploy(cfg, name, center):
    """Write disjoint padding only, before graph capture or production timing."""
    import torch

    mode = cfg.get("phase_controls", {}).get(name, cfg["thresholds"])
    expected = cfg.get("control_tables", {}).get(name, cfg["threshold_sha256"])
    assert expected == fingerprint(mode)
    if mode not in PAGED:
        phase_policy.apply(center, mode)
        return
    assert center.packed.shape == (2, 384) and center.packed.dtype == torch.bfloat16
    ref = torch.tensor(offsets(mode), dtype=torch.float16).view(torch.bfloat16)
    dest = center.packed[0, 128:384]
    dest.copy_(ref[:256])
    actual = dest.detach().cpu().view(torch.int16).numpy().tobytes()
    if mode == "orbit":
        extra = center.packed[1, 128:256]
        extra.copy_(ref[256:])
        actual += extra.detach().cpu().view(torch.int16).numpy().tobytes()
    assert sha256(actual).hexdigest() == expected


def validate(cfg):
    if "thresholds" in cfg:
        assert cfg["threshold_sha256"] == fingerprint(cfg["thresholds"])
    if cfg.get("phase_controls"):
        assert cfg["thresholds"] == "orbit"
        assert cfg["phase_controls"] == {
            "legacy": "legacy",
            "rotate": "rotate",
            "roll": "roll",
        }
        assert cfg["control_tables"] == {
            k: fingerprint(v) for k, v in cfg["phase_controls"].items()
        }


def check_live(cfg, requested):
    """Table-only trials may use an original v3 binary, paged ones may not."""
    validate(cfg)
    actual = cfg.get("thresholds", phase_policy.DEFAULT)
    if (requested in PAGED or actual in PAGED) and requested != actual:
        raise ValueError(
            "The paged offset strides in the compiled kernel and host must agree."
        )
    if requested != phase_policy.DEFAULT:
        assert cfg["advance_tiles"] and not cfg.get("tune")


def specialize(source, name):
    """Patch only the private build copy. Baseline sources remain byte exact."""
    if name not in PAGED:
        raise ValueError(name)
    text = source.read_text()
    old = "    auto *order = scratch<__fp16>(QueryStage + 1024);"
    copy = """               copy_gm_to_ubuf(scratch<__fp16>(QueryStage + 1024),
                               reinterpret_cast<__gm__ __fp16 *>(bf16 + Dim), 0, 1, 8, 0, 0);"""
    assert text.count(old) == text.count(copy) == 1
    offset, step, groups = (768, 5, 16) if name == "orbit" else (1024, 3, 8)
    select = f"""    static_assert(PV_BROADCAST == 0 && PV_PAIR_DEN == 0);
    // Rotate one 128-half vector, at aligned sixteen-key boundaries.
    auto *order = scratch<__fp16>(QueryStage + {offset}) + ((band * {step}) & {groups - 1}) * 16;"""
    load = f"""               copy_gm_to_ubuf(scratch<__fp16>(QueryStage + {offset}),
                               reinterpret_cast<__gm__ __fp16 *>(bf16 + Dim), 0, 1, 16, 0, 0);"""
    if name == "orbit":
        # Two padding areas are separated by the second KV head's scales.
        load += """
               copy_gm_to_ubuf(scratch<__fp16>(QueryStage + 1280),
                               reinterpret_cast<__gm__ __fp16 *>(bf16 + 4 * Dim), 0, 1, 8, 0, 0);"""
    assert offset + 32 * (groups + 8) == 1536
    source.write_text(text.replace(old, select).replace(copy, load))
