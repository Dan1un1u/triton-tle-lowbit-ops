"""Optional R44 precision policies. No dependence on future keys or score labels."""
LENGTHS = (8192, 16384, 24576, 32768)
GUARDS = (4, 14, 45)
POLICIES = {"crest", "front", "crestfront"}
EARLY = tuple(i for i in range(13) if i not in GUARDS)


def policy(name):
    flags = name.split("-")
    marked = [f for f in flags if f in POLICIES]
    if not marked:
        return None
    # The rebase assumes E4M3, a wide eight-lane guard and the R44 epilogue.
    required = {"eanchor", "wide", "join", "postexp", "k3", "v3", "twin", "bypass"}
    if (len(marked) != 1 or flags[0] != "e4" or not required.issubset(flags)
            or flags[-3:] != [marked[0], "epi", "g1x0"]):
        raise ValueError("Expected one R44 accuracy policy immediately before -epi-g1x0")
    return marked[0]


def window(name):
    return policy(name) in ("front", "crestfront")


def protected_at(guards, context, early=False):
    if context not in LENGTHS:
        raise ValueError("Expected a 32K request with 8K chunks")
    if context == LENGTHS[0]:
        return list(range(48))
    if early and context == LENGTHS[1]:
        return sorted(set(guards).union(EARLY))
    return sorted(guards)


def check_window(pv):
    """Check *which* layers ran, including wide and zero-center exceptions."""
    if not window(pv["variant"]) or not pv["active"] or pv["matched"]:
        raise ValueError("Window evidence requires the active front or crestfront kernel")
    assert pv["protected"] == list(GUARDS)
    assert pv["calibrations"] == 45 and pv["postponed"] == list(EARLY)
    fp = {c: protected_at(GUARDS, c, True) for c in LENGTHS}
    mixed = {c: [i for i in range(48) if i not in fp[c]] for c in LENGTHS[1:]}
    expected = {"fp_used": fp, "used": mixed,
                "zero_center": {24576: [0], 32768: [0]},
                "v_range16": {c: [22, 23, 24, 25] for c in LENGTHS[1:]}}
    for field, by_chunk in expected.items():
        actual = pv[field]
        assert len(actual) == len(by_chunk) and {int(c): v for c, v in actual.items()} == by_chunk, field


def crest_softmax(source):
    """Replace only R44's rare rebase. Keep the original sum test and FP32 denominator."""
    original = """        if (peak > __float_as_uint(limit)) {
          int shift = int(peak>>23) - 127 - 5;
          const float factor = __uint_as_float((127-shift)<<23);
          row_max(i) += float(shift);"""
    # The outer warp vote stays in place. All lanes shuffle before branching
    # by row. The rescale factor updates the old numerator and denominator.
    replacement = """        bool pivot_active = peak > __float_as_uint(limit);
          peak = 0u;
          MUTE_UNROLL
          for (int j = 0; j < size<1>(acc_qk_mn); ++j)
            peak = max(peak, __float_as_uint(acc_qk_mn(i,j)));
          for_each(make_seq<red_rank>{}, [&](auto r) {
            MUTE_UNROLL
            for (int j=1; j<shape<r>(reduction_target_qk); j*=2)
              peak = max(peak,__shfl_xor_sync(uint32_t(-1),peak,stride<r>(reduction_target_qk)*j));
          });
        if (pivot_active) {
          const float pivot = __uint_as_float(peak);
          const float factor = __fdividef(32.f, pivot);
          row_max(i) += log2f(pivot) - 5.f;"""
    if "peak_any" not in source or source.count(original) != 1:
        raise ValueError("Expected one R44 wide rebase site inside the warp vote")
    return source.replace(original, replacement)
