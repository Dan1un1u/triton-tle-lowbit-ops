"""Static W8A8 experimental dispatch for the 48-layer, 4-chunk Qwen3-30B workload.

Each entry names a physical implementation per layer. No table depends on a
sample's logits, future tokens, the reference output or measured latency.
"""

from typing import NamedTuple

CONTEXTS = (8192, 16384, 24576, 32768)
LAYERS = 48


class Plan(NamedTuple):
    # Prefix and suffix count 128-token logical pages, including the causal page.
    prefix: int = 2
    suffix: int = 2
    phase: int = 5
    debias: bool = False
    float_interior: bool = False
    alu_fence: bool = False


PLANS = {
    "relay": Plan(debias=True, alu_fence=True),
    "relay4": Plan(debias=True, alu_fence=True, suffix=4),
    "relay8": Plan(debias=True, alu_fence=True, suffix=8),
    "relay16": Plan(debias=True, alu_fence=True, suffix=16),
    "win2": Plan(float_interior=True),
    "win8": Plan(suffix=8, float_interior=True),
    "win16": Plan(suffix=16, float_interior=True),
    "nearest": Plan(phase=1),
    "round16": Plan(),
    "guard8": Plan(suffix=8),
    "guard16": Plan(suffix=16),
    "guard32": Plan(suffix=32),
    "trim": Plan(phase=14),
    "smooth": Plan(phase=12),
    "round128": Plan(phase=97),
    "damp": Plan(debias=True),
    "damp4": Plan(debias=True, suffix=4),
    "damp8": Plan(debias=True, suffix=8),
    "damp16": Plan(debias=True, suffix=16),
    "soft": Plan(phase=14, debias=True),
}


def part(key, count=LAYERS, rest="fast"):
    if not 0 <= count <= LAYERS:
        raise ValueError(count)
    return (key,) * count + (rest,) * (LAYERS - count)


def chunks(short, long, mid=None):
    return (short, mid or short, long, long)


FP = part("fast")
R42 = part("round16", 42)
LATE = part("round16", 43, "bfp")[:47] + ("round16",)

# Layers are zero based. For guard45, the single exception was selected
# with archive and source fixtures only, by the extra squared error per ms.
REACH = part("damp", 42, "damp16")
GUARD45 = REACH[:45] + ("fast",) + REACH[46:]
RELAY = part("relay", 42, "relay16")
KEPT = RELAY[:45] + ("fast",) + RELAY[46:]

# Additional window experiment. Fixed from squared PV errors on the two
# calibration traces (archive and source), prior to any new text generation.
# The 16K baseline already uses FP16. For that block rank candidate layers
# by absolute excess SSE. For long blocks keep consistent errors across both.
MID_RISK = (27, 34, 36, 37, 38, 39, 40, 41)
LONG_RISK = (22, 27, 34, 36, 37, 39)


def protect(layers, switch, replacement):
    assert all(layers[i] == "relay" for i in switch)
    return tuple(replacement if i in switch else t for i, t in enumerate(layers))


POLICY = {
    "select": chunks(
        FP,
        protect(KEPT, LONG_RISK, "relay8"),
        protect(part("relay", 42), MID_RISK, "relay16"),
    ),
    "reserve": chunks(
        FP,
        protect(KEPT, LONG_RISK, "relay16"),
        protect(part("relay", 42), MID_RISK, "fast"),
    ),
    # The same rounded codes as long and early45. Use an ALU fence at the
    # former shared-memory gather, keeping the tile synchronization intact.
    "pilot": chunks(FP, RELAY),
    "pilot45": chunks(FP, KEPT),
    "mid": chunks(FP, RELAY, part("relay", 36)),
    "mid45": chunks(FP, KEPT, part("relay", 36)),
    "wide": chunks(FP, RELAY, part("relay", 42)),
    # 16K coverage from wide. In longer contexts protect the same single
    # layer as early45, without changing the page layout or other layers.
    "wide45": chunks(FP, KEPT, part("relay", 42)),
    "safe": chunks(FP, KEPT, part("relay4", 32)),
    # Prefetch controls. fast = FP16 online PV and bfp = guarded BF16 PV.
    "fixed": chunks(FP, FP),
    "guarded": chunks(FP, part("bfp")),
    "edges": chunks(FP, part("win2", 42, "win16")),
    "matched": chunks(FP, part("bfp", 42)),
    # Rounding, window and layer ablations.
    "exact16": chunks(FP, part("nearest", 42), part("nearest", 42)),
    "even": chunks(FP, R42, R42),
    "always": chunks(R42, R42),
    "equal": chunks(FP, R42),
    "phaseall": chunks(FP, part("round16")),
    "phase": chunks(FP, LATE),
    "dense16": chunks(FP, part("round16"), part("round16")),
    "speed": chunks(part("round16", 43), LATE),
    "recent": chunks(part("guard8", 32), R42),
    "deeper": chunks(part("guard8", 36), R42[:47] + ("guard16",)),
    # Same long-block implementation as reach. The two short contexts retain
    # the frozen numerical contract. No layer of any long block bypasses INT8.
    "long": chunks(FP, part("damp", 42, "damp16")),
    # Compensated rounding.
    "shield": chunks(part("damp4", 32), part("damp4", 42)),
    "reach": chunks(part("damp", 36), REACH),
    "guard45": chunks(part("damp", 36), GUARD45),
    "early45": chunks(FP, GUARD45),
    "rush": chunks(part("damp", 40), part("damp", 42, "bfp")[:47] + ("damp",)),
}


# Counterfactual for select. Resolve the exact same protected page set at
# every layer. Replace only the interior INT8 PV path (including staging and
# its scheduling) with the paired BF16 floating_window implementation.
TO_FLOAT = {"fast": "fast", "relay": "win2", "relay8": "win8", "relay16": "win16"}
POLICY["windowbf"] = tuple(
    tuple(TO_FLOAT[tier] for tier in chunk) for chunk in POLICY["select"]
)


# Signed positive 127, with the original dynamic V cache and protection windows.
SIGNED = {"fast": "fast", "relay": "s127", "relay8": "s127w8", "relay16": "s127w16"}
for tier, target in SIGNED.items():
    if tier != "fast":
        PLANS[target] = PLANS[tier]._replace(phase=0, debias=False)
POLICY["dyn127"] = tuple(tuple(SIGNED[t] for t in chunk) for chunk in POLICY["select"])


# Frozen from source only (transfer_summary.signed_layers, max_ratio=1.05).
# Keep original dynamic select on layers sensitive to coarsening the P grid.
KEEP_SELECT = {
    8192: tuple(range(48)),
    16384: (22, 29, 30, 32, 33, 34, 35, 36, 37, 38, 40, 41, 42, 43, 44, 45, 46, 47),
    24576: (38, 40, 41, 43, 44, 45, 46, 47),
    32768: (40, 41, 44, 45, 47),
}
POLICY["mix127"] = tuple(
    tuple(t if i in KEEP_SELECT[n] else SIGNED[t] for i, t in enumerate(chunk))
    for n, chunk in zip(CONTEXTS, POLICY["select"])
)


for trial in ("direct127", "center127", "block127"):
    POLICY[trial] = POLICY["dyn127"]

for trial in ("ak", "av", "akv", "direct", "center", "block255"):
    POLICY[trial] = POLICY["select"]


def resolve(name, layer, context):
    if not 0 <= layer < LAYERS or context not in CONTEXTS:
        raise ValueError(f"Unsupported layer {layer}, context {context}")
    if name in POLICY:
        return POLICY[name][CONTEXTS.index(context)][layer]
    if name not in PLANS and name not in ("bf", "fast", "bfp"):
        raise ValueError(f"Unknown PV plan {name}")
    return name
