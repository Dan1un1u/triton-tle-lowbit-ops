"""Overlap the previous page's PV with next scores, never release K early."""
from generate import replace


def delay_wait(s,sm,mode):
    # Only the steady-state loop has two committed SQMMA groups. The first
    # group (QK) is consumed after wait<1>, the second before any acc_pv use.
    # A branch across a pending TCE group is not legal with the pinned mcc.
    i=s.index("    auto advance =")
    j=s.index("    int tile = first_tile + 1;",i)
    inner=s[i:j]
    assert inner.count("mate::warpsquad_commit_batch();")==2
    assert "F y = __musa_mul_f_bst4_vv" in s
    assert not s.startswith("#define FLAGOS_KEEP_K_UNTIL_SCORES_READY")
    inner=replace(inner,"      mate::warpsquad_wait<0>();","      mate::warpsquad_wait<1>();")
    if mode=="postscale":
        inner=replace(inner,"#if defined(FLAGOS_KEEP_K_UNTIL_SCORES_READY)",
            "      mate::warpsquad_wait<0>();\n#if defined(FLAGOS_KEEP_K_UNTIL_SCORES_READY)")
    else:
        assert mode=="postexp"
        inner=replace(inner,"step_uniform<false>(","step_uniform<false, true>(")
        sm=replace(sm,"template <bool DoFusion, class AccQK, class TiledMmaQK, class State, class AccPV, class TiledMmaPV, class IndexQK, class ProblemSize, class QueryScales, class ScaledAnchor>",
            "template <bool DoFusion, bool DrainPV=false, class AccQK, class TiledMmaQK, class State, class AccPV, class TiledMmaPV, class IndexQK, class ProblemSize, class QueryScales, class ScaledAnchor>")
        pos=sm.index("    if (__any_sync(uint32_t(-1),",sm.index("    constexpr float limit = 448.f;"))
        sm=sm[:pos]+"    if constexpr (DrainPV) __musa_tce_wait_group(0);\n"+sm[pos:]
    return s[:i]+inner+s[j:],sm
