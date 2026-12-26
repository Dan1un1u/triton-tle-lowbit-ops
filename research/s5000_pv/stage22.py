"""Reduce per-page voting and check whether it can pay without changing math."""
from generate import replace


def vote(sm,flag):
    assert "unsigned peak = __float_as_uint(page_sum(i));" in sm
    if flag in ("intvote","maxvote","bypass"):
        sm=replace(sm,"    bool grow = false;","    unsigned peak_any = 0;")
        if flag=="intvote":
            expr="peak_any |= unsigned(__float_as_uint(add) > __float_as_uint(limit));"
            pred="peak_any"
        else:
            expr="peak_any = max(peak_any,__float_as_uint(add));"
            pred="peak_any > __float_as_uint(limit)"
        sm=replace(sm,"grow |= add > limit;",expr)
        sm=replace(sm,"if (__any_sync(uint32_t(-1), grow)) {",
                   f"if (__any_sync(uint32_t(-1), {pred})) {{")
        if flag=="bypass":
            # Uniform warp test, no skip of lanes inside a shuffle.
            sm=replace(sm,"        unsigned peak = __float_as_uint(page_sum(i));","""
        unsigned peak = __float_as_uint(page_sum(i));
        if (!__any_sync(uint32_t(-1), peak > __float_as_uint(limit))) continue;""")
    elif flag=="warpcheck":
        sm=replace(sm,"    bool grow = false;","")
        sm=replace(sm,"        grow |= add > limit;","")
        sm=replace(sm,"    if (__any_sync(uint32_t(-1), grow)) {","    {")
        sm=replace(sm,"        unsigned peak = __float_as_uint(page_sum(i));","""
        unsigned peak = __float_as_uint(page_sum(i));
        if (!__any_sync(uint32_t(-1), peak > __float_as_uint(limit))) continue;""")
    elif flag=="sum4":
        # Same pairwise order for the eight exponents of each lane.
        a=sm.index("        float4 v4f32_sum_current =",sm.index("    constexpr float limit = 448.f;"))
        b=sm.index("        page_sum(i) = add;",a)
        sm=sm[:a]+"""
        static_assert(size<1>(acc_qk_mn)==8);
        using Group = float __attribute__((ext_vector_type(4)));
        Group a = {acc_qk_mn(i,0),acc_qk_mn(i,1),acc_qk_mn(i,2),acc_qk_mn(i,3)};
        Group b = {acc_qk_mn(i,4),acc_qk_mn(i,5),acc_qk_mn(i,6),acc_qk_mn(i,7)};
        Group sum = __musa_add_f_bst4_vv(a,b);
        float add=(sum[0]+sum[2])+(sum[1]+sum[3]);
"""+sm[b:]
    else:
        raise ValueError(flag)
    return sm
