"""Probe the instruction dependency chain between QK scale, P encoding and PV."""
from generate import replace


def change(s,sm,flag):
    if flag=='p4':
        # Four encoded exponents per lane fragment, adapt K TME permutation
        # accordingly, preserving 64-token pages and 8 scores per query/lane.
        s=replace(s,'SmemLayoutK, StrideK, 64>', 'SmemLayoutK, StrideK, 32>')
        s=replace(s,'FragmentSize = 64 /','FragmentSize = 32 /')
        s=replace(s,'using FragmentType = mute::uint_bit_t<64>','using FragmentType = mute::uint_bit_t<32>')
        i=s.index('        uint64_t frag;')
        j=s.index('        UniversalCopy<FragmentType>::copy(frag,',i)
        s=s[:i]+'''        F4 x = {src[0],src[1],src[2],src[3]};
        auto bits=__musa_f2e4m3_rn_bst4(x);
        uint32_t frag=reinterpret_cast<uint32_t&>(bits);
'''+s[j:]
    elif flag in ('pwords','pvec'):
        i=s.index('        uint64_t frag;')
        j=s.index('      }\n      __syncwarp();',i)
        body="""        F4 x0={src[0],src[1],src[2],src[3]};
        F4 x1={src[4],src[5],src[6],src[7]};
        auto b0=__musa_f2e4m3_rn_bst4(x0);
        auto b1=__musa_f2e4m3_rn_bst4(x1);
        auto *dst=reinterpret_cast<uint32_t*>(&target_fragments(i));
"""
        if flag=='pwords':
            body+="""        reinterpret_cast<volatile uint32_t*>(dst)[0]=reinterpret_cast<uint32_t&>(b0);
        reinterpret_cast<volatile uint32_t*>(dst)[1]=reinterpret_cast<uint32_t&>(b1);
"""
        else:
            body+="""        using Words = unsigned __attribute__((ext_vector_type(2)));
        *reinterpret_cast<Words*>(dst)=Words{reinterpret_cast<uint32_t&>(b0),reinterpret_cast<uint32_t&>(b1)};
"""
        s=s[:i]+body+s[j:]
    elif flag.startswith('pl'):
        n=int(flag[2:])
        assert n in (0,1,2,3,5,6,7)
        s=replace(s,'float pre[4];',f'float pre[{max(n,1)}];',2)
        s=replace(s,'jj<4;jj++) pre',f'jj<{n};jj++) pre',2)
        s=replace(s,'(j+n < 4) ? pre',f'(j+n < {n}) ? pre')
    elif flag=='interleave':
        # Decouple the two row reductions by emitting both exponent groups
        # first. Do not change their sum tree or move the consumer release.
        i=sm.index('      // update sum within thread',sm.index('    constexpr float limit = 448.f;'))
        sm=sm[:i]+"""    }
    asm volatile("" ::: "memory");
    MUTLASS_PRAGMA_UNROLL
    for(int i=0;i<size<0>(acc_qk_mn);++i) {
"""+sm[i:]
    elif flag=='fullks':
        s=replace(s,'const volatile float* scales, bool page_valid','const float* scales, bool page_valid')
        s=replace(s,'-> const volatile float*','-> const float*')
    elif flag=='diagfloat':
        # Isolate the dependence on conversion of int32 accumulator fragments
        # in a synthetic projected range. Never use for a valid output.
        s=replace(s,"raw[n]=float(raw_mn(i,j+n));",
                 "raw[n]=__int_as_float((raw_mn(i,j+n)&0xffff)|0x49800000);")
    else:
        raise ValueError(flag)
    return s,sm
