"""Period stress for the actual P8 floor. This is NOT model output L2."""

import collections
import itertools
import json
import math
import struct
from functools import lru_cache

import phase_policy


def f16(x):
    return struct.unpack("<e", struct.pack("<e", x))[0]


def trial_table(name, count=16384):
    if name in phase_policy.NAMES:
        return list(itertools.islice(itertools.cycle(phase_policy.codes(name)), count))

    # Cyclic page tables. Model the key addresses independently of the device kernel.
    def code(i):
        c = i % 128
        g = c // 16
        p = i // 512
        if name == "roll":
            return (5 * c + (g + 3 * p) * 2) % 16
        if name == "orbit":
            q = (g + 5 * p) % 16
            return (5 * c + 2 * (q % 8) + q // 8) % 16
        raise ValueError(name)

    return [code(i) for i in range(count)]


@lru_cache(maxsize=1)
def shifts():
    # FP16 values in (0,1) at 1024 exactly representable midpoints.
    # In this range floor(half(e - 128 + c/16))+128 is a 0/1 code.
    switch = []
    for c in range(16):
        a = [
            math.floor(f16((j + 0.5) / 1024 + (-128.0 + c / 16))) + 128
            for j in range(1024)
        ]
        cut = a.index(1)
        assert a[:cut] == [0] * cut and a[cut:] == [1] * (1024 - cut)
        switch.append(cut)
    return switch


def stress(codes, period):
    """Deviation in P-code units for a fixed fractional part in each column."""
    offsets = shifts()
    histograms = (collections.Counter(codes[i::period]) for i in range(period))
    lengths = collections.Counter(
        tuple(hist[k] for k in range(16)) for hist in histograms
    )
    worst = 0.0
    ss = 0.0
    coverage = 16
    for counts, weight in lengths.items():
        coverage = min(coverage, sum(n > 0 for n in counts))
        for j in range(1024):
            observed = sum(n for k, n in enumerate(counts) if j >= offsets[k]) / sum(
                counts
            )
            err = observed - (j + 0.5) / 1024
            worst = max(worst, abs(err))
            ss += err * err * weight
    return {
        "distinct_min": coverage,
        "rms_code": math.sqrt(ss / (period * 1024)),
        "max_abs_code": worst,
    }


def report():
    periods = (16, 18, 32, 64, 128, 512)
    return {
        k: {str(p): stress(trial_table(k), p) for p in periods}
        for k in (*phase_policy.NAMES, "roll", "orbit")
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
