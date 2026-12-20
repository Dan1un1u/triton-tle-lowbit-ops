"""Fixed, answer-independent INT8 PV threshold schedules. No RNG in the worker."""

from hashlib import sha256
from struct import pack

# All policies preserve the 16 FP16 offsets, with 8 occurrences of each per
# 128-column stripe. Only their assignment to key positions changes.
DEFAULT = "legacy"
NAMES = (DEFAULT, "rotate", "xor", "mirror")


def codes(name):
    if name not in NAMES:
        raise ValueError(name)
    ans = []
    for i in range(128):
        c = i * 5 % 16
        g = i // 16
        if name == "rotate":
            c = (c + 2 * g) % 16
        elif name == "xor":
            c ^= 2 * g
        elif name == "mirror":
            # Pair adjacent 16-column groups, reversing the phase of the
            # second. Spread the four pairs evenly across a 128-key stripe.
            c = (c + 2 * (g // 2)) % 16
            if g % 2:
                c = 15 - c
        ans.append(c)
    return tuple(ans)


def offsets(name):
    return tuple(c / 16 - 128.0 for c in codes(name))


def fingerprint(name):
    return sha256(pack("<128e", *offsets(name))).hexdigest()


def apply(center, name):
    """Called once per worker, outside capture. Only the offset slice is mutable."""
    import torch

    if tuple(center.packed.shape) != (2, 384) or center.packed.dtype != torch.bfloat16:
        raise ValueError("unexpected C8 metadata layout")
    dest = center.packed[0, 128:256]
    ref = torch.tensor(offsets(name), dtype=torch.float16).view(torch.bfloat16)
    dest.copy_(ref)
    verify(center, name)


def verify(center, name):
    import torch

    data = center.packed[0, 128:256].detach().cpu()
    assert sha256(
        data.view(-1).view(torch.int16).numpy().tobytes()
    ).hexdigest() == fingerprint(name)


def compare(center, shared, call, buf, ref, flags, impl, layer, context):
    """Untimed, paired diagnostic on the identical Q/K/V and frozen output."""
    from document_proof import paired_mixed

    verify(center, DEFAULT)
    rows = {}
    link = shared.links[impl]
    for name in NAMES[1:]:
        apply(center, name)
        before = link.launches
        call(impl, buf, True)
        assert link.launches == before + 1
        rows[name] = paired_mixed(
            ref,
            buf,
            flags,
            shared.reject_flags.cpu().bool(),
            shared.binary_ids[impl],
            layer,
            context,
        )
        rows[name]["threshold_sha256"] = fingerprint(name)
    apply(center, DEFAULT)
    return rows
