"""Exchange history numerators in bands. No change to physical cache or tile order."""
from generate import replace

MODES={'wide2':'epi40','wide8':'epi41','short2':'epi42','short4':'epi43','short8':'epi44'}


def bridge(s,mode,tail):
    if tail:
        mode,=[k for k,v in MODES.items() if v==mode]
    size=int(mode[-1])
    narrow=mode.startswith("short")
    assert size in (2,4,8)
    n=size if narrow else min(size,4)
    a=s.index("    auto transfer_state =")
    b=s.index("      if constexpr (decltype(numerator)::value) {" if tail else "      MUTLASS_PRAGMA_UNROLL",a)
    c=s.index("      if constexpr (decltype(statistics)::value) {" if tail else "      MUTLASS_PRAGMA_UNROLL",b+20)
    src="""
      static_assert(NumeratorValues==32);
      if constexpr (ENABLE) {
        using Slot = TYPE __attribute__((ext_vector_type(N)));
        auto *slots=reinterpret_cast<Slot*>(ptr-thread_idx);
        MUTE_UNROLL
        for(int i=0;i<NumeratorValues/N;++i) {
          Slot temp;
          if constexpr(decltype(write)::value) {
            MUTE_UNROLL
            for(int j=0;j<N;++j) temp[j]=CAST;
            slots[i*Lanes+thread_idx]=temp;
          } else {
            temp=slots[i*Lanes+thread_idx];
            MUTE_UNROLL
            for(int j=0;j<N;++j) acc_pv(i*N+j)=RELOAD;
          }
        }
      }
"""
    src=src.replace("ENABLE","decltype(numerator)::value" if tail else "true")
    src=src.replace("TYPE","_Float16" if narrow else "float")
    # Bound after 32768 positions: 32768*448*448/(256*512) < FP16 max.
    src=src.replace("CAST","(_Float16)(acc_pv(i*N+j)*(1.f/131072.f))" if narrow else "acc_pv(i*N+j)*(1.f/256.f)")
    src=src.replace("RELOAD","float(temp[j])*512.f" if narrow else "temp[j]")
    import re
    src=re.sub(r"\bN\b",str(n),src)
    s=s[:b]+src+s[c:]
    return s
