"""Schedule FP16 protected pages without moving the history/tail boundary.

All supported requests have complete 64-token pages and compacted positive
scales. The bottom-right causal mask and head scales are never removed.
"""
from generate import replace


def apply(s, variant, has_prefix):
    opts={
        60:('dense',),
        61:('paired',),
        62:('paired','dense'),
        63:('paired','dense','prefix'),
        64:('paired','dense','prefix','late'),
        65:('paired','dense','prefix','shift'),
        66:('paired','dense','prefix','vector'),
        67:('paired','dense','prefix','earlyread'),
        68:('paired','dense','prefix','pairread'),
        69:('paired','dense','prefix','cold'),
    }[variant]
    if 'dense' in opts:
        s=replace(s, '      if (all_valid) {', '      if (true) {')
    if 'prefix' in opts and has_prefix:
        # For the mixed arm the first causal-kernel page is the virtual
        # prefix. With no prefix, preserve the normal first-page mask.
        s=replace(s, 'mute::bool_constant<!WritesHistory>{}, first_tile', 'mute::false_type{}, first_tile')
    if 'paired' in opts:
        j=s.index('    auto advance =')
        f=s[j:]
        f=replace(f,'      mate::warpsquad_wait<0>();\n      auto scores',
                  '      mate::warpsquad_wait<1>();\n      auto scores')
        needle=('      pipeline_v.consumer_release(smem_pipe_v_read);'
                if 'late' in opts else '      auto correction = softmax.template step_uniform<false>(')
        f=replace(f,needle,'      mate::warpsquad_wait<0>();\n'+needle)
        s=s[:j]+f
    if 'shift' in opts:
        s='#define FLAGOS_HISTORY_SHIFTED_ANCHOR 1\n'+s
    if 'vector' in opts:
        # Multiplication order matches raw * (query_scale * key_scale).
        j=s.index("        MUTLASS_PRAGMA_UNROLL",s.index("      auto rescale ="))
        i=s.index("      };",j)
        start=s.index('          MUTLASS_PRAGMA_UNROLL',j)
        tail=s[s.index("            if constexpr (decltype(causal_mask)::value) {",start):i]
        s=s[:start]+"""          MUTLASS_PRAGMA_UNROLL
          for (int n=0;n<size<1>(coords_mn);n+=4) {
            using F = float __attribute__((ext_vector_type(4)));
            F q,k,x;
            MUTLASS_PRAGMA_UNROLL
            for (int j=0;j<4;j++) {
              q[j]=row_scales(i);
              k[j]=col_scales(n+j);
              x[j]=float(raw_mn(i,n+j));
            }
            F y=__musa_mul_f_bst4_vv(x,__musa_mul_f_bst4_vv(q,k));
            MUTLASS_PRAGMA_UNROLL
            for (int j=n;j<n+4;j++){
            float value=y[j-n];
"""+tail+"          }\n"+s[i:]
    if 'earlyread' in opts or 'pairread' in opts:
        i=s.index('    // The first page')
        j=s.index('    auto advance =',i)
        b=s[i:j]
        b=replace(b,'          transfer_state(mute::false_type{}, mute::true_type{}, mute::false_type{});\n','')
        cmd='      if (first_tile!=0) transfer_state(mute::false_type{},mute::true_type{},mute::false_type{});\n'
        if 'earlyread' in opts:
            b=cmd+b
        else:
            b=replace(b,'      mate::warpsquad_wait<0>();',cmd+'      mate::warpsquad_wait<0>();')
        s=s[:i]+b+s[j:]
    if 'cold' in opts:
        s=replace(s,'        if (correction(r) != ElementAccumulator{1}) {','        if (true) {')
    return s
