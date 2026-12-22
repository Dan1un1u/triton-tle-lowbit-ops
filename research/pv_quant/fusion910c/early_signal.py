"""Release QK before the old page's PV writeback.

AIV still waits for a separate PV completion before reading the old partial.
The three score and result slots, every P dependency, and page math stay the
same. 'gate' recompiles the same split with both notifications *after* PV.
"""


def one(s,a,b):
    assert s.count(a)==1, a
    return s.replace(a,b)


def patch(source,x,c,key):
    assert key in ("gate","early")
    assert "#define PV_INNER_FLOAT" not in c
    lower=source/"lower_c8_paged_int8_pv.py"
    t=lower.read_text()
    t=one(t,'    "mix": ("AIC",','''    "publish": ("AIC", ("%scratch", "i32", "i32", "i32"), "()"),
    "score_dma": ("AIV", ("%scratch","%phase","i32","i32","i32","i32","i32","i32"), "()"),
    "mix": ("AIC",''')
    # Parity respects the separation of three iterations between QK and PV.
    t=one(t,'        + sync\n        + call(\n            "probability",','''        + sync
        + call("score_dma","%scratch","%phase","%head_pair","%site","%band","%tile","%sub","%absolute")
        + "%pending = arith.cmpi sgt, %band, %two : i32\\nscf.if %pending {\\n"
        + indent(synchronization("pv", 9, 10, sending=False), "  ") + "}\\n"
        + call(
            "probability",''')
    replacement='head + send + finish' if key=="early" else 'finish + head + send'
    t=one(t,'            + indent(start + prior + mixed + head + send, "  ")',
          '            + indent(start + prior + mixed + '+replacement+' + complete, "  ")')
    t=one(t,'        send = synchronization("qk", 4, 5, sending=True)',
          '''        send = synchronization("qk", 4, 5, sending=True)
        finish = call("publish","%scratch","%site","%band","%visible")
        complete = synchronization("pv",9,10,sending=True)''')
    compile(t,str(lower),"exec")
    lower.write_text(t)
    i=c.index("        set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);",c.index("            fused_stripe(score,"))
    end=c.index("#endif",i)
    # Closed out by the new function. The protected first page has already
    # been written by protected_product and needs no second Fixpipe write.
    c=c[:i]+'''#endif
    }
extern "C" [aicore] __attribute__((always_inline)) void
    _mlir_ciface_flagos_paged_pv_publish(Bytes *workspace, int32_t core, int32_t band, int32_t visible) {
        const int prev = band - 3;
#if PV_FIRST
        if (prev == 0) return;
#endif
        auto *prob = slot(address(workspace), core, prev) + ScoreBytes;
        bool last = (band + 1) * LD >= visible;
'''+c[i:end]+c[end+len("#endif"):]
    i=x.index('extern "C" [aicore] __attribute__((always_inline)) void _mlir_ciface_flagos_paged_pv_probability(')
    j=x.index("    tick(0);",i)
    h=x.index("    // Merge the page produced three slots earlier.",j)
    prefix=x[i:j]
    x=x[:i]+x[i:h].replace("_pv_probability(","_pv_score_dma(")+"}\n"+prefix+'''
    auto *table = reinterpret_cast<__gm__ float *>(address(workspace) + paged::MaskOffset);
#ifdef PV8_OVERLAP
    const bool upper = ((absolute_start / Keys - band) & 1) == 0;
#endif
'''+x[h:]
    return x,c
