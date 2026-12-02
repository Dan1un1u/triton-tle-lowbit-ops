import hashlib
import json
import math
from pathlib import Path
import struct
import sys

source, output, proof = map(Path, sys.argv[1:])
original = source.read_bytes()
source_sha = hashlib.sha256(original).hexdigest()
assert source_sha == "52c1645e47fb93e1b83a3a24dc18717ee04a39e623c350f1c6d1b58c8e04831e"
old = b"constexpr float mass_max = 2.3538526683702e17f;"
new = b"constexpr float mass_max = 3.831008000716577e22f;"
assert original.count(old) == 1
candidate = original.replace(old, new)
output.write_bytes(candidate)
fp32_up = struct.unpack(">f", struct.pack(">f", math.exp(52.0)))[0]
fp32_down = struct.unpack(">f", struct.pack(">f", math.exp(-40.0)))[0]
binary32_max = (2.0 - 2.0**-23) * 2.0**127
# Allow separate FP32 rounding budgets for the mass and Cube accumulator.
# This deliberately overbounds a 32K-row sequence of individual FP32 sums.
fp32_steps = 32768
fp32_factor = (1.0 + 2.0**-24) ** fp32_steps
mass_bound = fp32_up * fp32_factor
probability_l1_bound = mass_bound * (1.0 + 2.0**-8) + fp32_steps * 2.0**-134
absolute_cube_bound = 127.0 * probability_l1_bound * fp32_factor
inverse_scale_bound = 2.0**64 / fp32_down
assert max(absolute_cube_bound, inverse_scale_bound) < binary32_max
proof.write_text(json.dumps({
    "scope": "BF16 P, signed symmetric INT8 V code, FP32 Cube accumulation, 32K keys",
    "old_guard_upper_log": 40.0,
    "new_guard_upper_log": 52.0,
    "unchanged_guard_lower_log": -40.0,
    "new_guard_upper_fp32": fp32_up,
    "new_guard_upper_fp32_hex": struct.pack(">f", fp32_up).hex(),
    "p_l1_bound": probability_l1_bound,
    "abs_cube_bound": absolute_cube_bound,
    "scaled_inverse_bound": inverse_scale_bound,
    "fp32_max": binary32_max,
    "original_epilogue_source_sha256": source_sha,
    "candidate_epilogue_source_sha256": hashlib.sha256(candidate).hexdigest(),
}, indent=2) + "\n")
