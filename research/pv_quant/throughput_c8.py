"""Performance probe for fixed-scale INT8 probability codes, frozen C8 replay only."""
from adaptive_c8 import change


def specialize(src, stage, opt, b):
    assert opt.keys == 512 and opt.rows == 16 and opt.fast and opt.wide and not opt.renorm
    carry = opt.opt == 'carry'
    vector = src/'c8_paged_int8_pv_vector.cce'
    v = vector.read_text()
    a = v.index('    auto *sum =', v.index('void reduce_statistics'))
    z = v.index('\n}', a)
    v = v[:a]+'''    auto *sum = scratch<float>(Reduce);
    auto *mid = sum + Elements / 8;
    auto *last = mid + Elements / 64;
    auto *sums = scratch<float>(PvFloat);
    set_vector_mask(0, Mask);
    vcgadd(sum, weights, Elements / FloatLanes, 1, 1, 8);
    pipe_barrier(PIPE_V);
    vcgadd(mid, sum, Elements / (8 * FloatLanes), 1, 1, 8);
    pipe_barrier(PIPE_V);
    vcgadd(last, mid, 2, 1, 1, 8);
    pipe_barrier(PIPE_V);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(sums),
          reinterpret_cast<__ubuf__ uint32_t *>(last), 1, 8, 2);
    pipe_barrier(PIPE_V);
    vadd(mass, mass, sums, 2, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);''' + v[z:]
    a = v.index('    vmul(weights+0')
    z = v.index('    vconv_f322f16r(logits', a)
    v = v[:a]+'''    vmins(weights,weights,127.f,Elements/FloatLanes,1,1,8,8);
    pipe_barrier(PIPE_V);
''' + v[z:]
    a = v.index('    vmul(part32, part32, steps')
    z = v.index('    pipe_barrier(PIPE_ALL);', a)
    v = v[:a]+('' if carry else '    vadd(acc, acc, part32, Channels / FloatLanes, 1, 1, 1, 8, 8, 8);\n')+v[z:]
    if carry:
        v = change(v, 'vconv_f162f32(part32, part16,', 'vconv_f162f32(acc, part16,')
        v = change(v,'    vector_dup(scratch<float>(Numerator), 0.f, Channels / FloatLanes, 1, 1, 8, 0);','')
    v = change(v,'    vconv_bf162f32(value32, value16, DimRepeats, 1, 1, 8, 4);',
               '''    vconv_bf162f32(value32, value16, DimRepeats, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    vmuls(value32,value32,DIVISOR.f,DimRepeats,1,1,8,8);'''.replace('DIVISOR', '32768' if carry else '512'))
    if opt.stream:
        v = stream(v)
    if opt.double_ub:
        v = double_ub(v)
    if opt.sat:
        v = change(v, '    vmins(weights,weights,127.f,Elements/FloatLanes,1,1,8,8);','')
    vector.write_text(v)
    if carry:
        # L0C 0..64KiB holds a QK page. PV's 128x128 tile owns 64..128KiB.
        helper = src/'c8_band_pv_cube.cce'
        helper.write_text(change(helper.read_text(),'mad(reinterpret_cast<__cc__ int32_t *>(0),',
                                 'mad(reinterpret_cast<__cc__ int32_t *>(65536),'))
        cube = src/'c8_paged_int8_pv_cube.cce'
        c = change(cube.read_text(),'first + step, step == 0);','first + step, band == 0 && step == 0);')
        c = change(c,'    set_quant_pre(0x3b000000ULL);','''    if ((band+1)*BandKeys < visible) return;
    set_quant_pre(0x38000000ULL);''')
        c = change(c,'reinterpret_cast<__cc__ int32_t *>(0), 0, Dim','reinterpret_cast<__cc__ int32_t *>(65536), 0, Dim')
        if opt.overlap:
            c = overlap(helper, c)
            if opt.chain:
                c = chain(c)
                if opt.lookahead:
                    c = lookahead(c)
                if opt.late_fix:
                    c = late_fix(c)
                if opt.half_page:
                    c = half_page(c)
        cube.write_text(c)
        lower = src/'lower_c8_paged_int8_pv.py'
        lower.write_text(change(lower.read_text(),'    if cube:\n        return (parity + synchronization("p",',
                    '''    if band == "%previous":
        if not cube:
            return ""
        return (parity + synchronization("p", 8, 11, sending=False, even=even)
                + call("product", "%value", "%scratch", "%site", band, "%kvhead", "%visible"))
    if cube:
        return (parity + synchronization("p",'''))
        if opt.deep:
            b=deepen(src,stage,lower,cube,b)
    # Each 512-column dot is exact in FP32. Sum bands in double to model INT32.
    a = b.index('                peak = weights.amax')
    z = b.index('            valid =',a)
    b = b[:a]+'''                quantized = weights.clamp_max(127).half().round().float()
''' + ('''                num = num.double() + (quantized @ values).double()
            num = (num / 32768).half().float() * 32768
''' if carry else '''                num += (quantized @ values / BAND).half().float() * BAND
''')+b[z:]
    b = change(b,'    want_p = (weight * (127 / peak)).clamp_max(127).half().round()',
               '    want_p = weight.clamp_max(127).half().round()')
    if carry:
        b = change(b,'    want_mass = weights.sum(-1)', '''    all_codes = weights.clamp_max(127).half().round().float()
    want_product = ((all_codes.double() @ vc[:end,kvhead].double())/32768).half()
    want_mass = weights.sum(-1)''')
    b = change(b,'    q, k, v, _ = reference_arguments', '''    print("STATIC_CHECK",handoff,flush=True)
    q, k, v, _ = reference_arguments''')
    # Profile the vendor path independently of our custom symbol filter.
    b = change(b,'        record["profiles"] = {}','''        record["profiles"] = {}
        if DIRECT:
            direct_vendor, = profile_graph(ready_vendor, out.parent/"profiles"/"vendor"/"direct", "PipeUtilization")
            record["profiles"]["cann"] = {"direct":direct_vendor}
        for metric in ("PipeUtilization", "MemoryAccess"):
            row, = profile_graph(graphs["ready_cann"], out.parent/"profiles"/"vendor"/metric, metric)
            record["profiles"].setdefault("cann", {})[metric] = row''')
    if opt.stream:
        return b.replace("if DIRECT:", "if True:")
    start = b.index("        if DIRECT:")
    return b[:start]+b[b.index('        for metric in ("PipeUtilization", "MemoryAccess"):',start):]


def stream(v):
    # Preserve 64 partial FP32 sums per row in the otherwise unused numerator
    # space. Before the only PV read, reduce 64 -> 8 -> 1 and broadcast.
    a = v.index('    auto *sum =',v.index('void reduce_statistics'))
    z = v.index('\n}',a)
    v = v[:a]+'''    auto *sum = scratch<float>(Reduce);
    auto *lanes = scratch<float>(Numerator)+(mass-scratch<float>(Mass))*8;
    set_vector_mask(0,Mask);
    vcgadd(sum,weights,128,1,1,8);
    pipe_barrier(PIPE_V);
    vadd(lanes,lanes,sum,16,1,1,1,8,8,8);
''' + v[z:]
    v = change(v,'    vector_dup(scratch<float>(Mass), 0.f, VectorRows * BlockFloats / FloatLanes, 1, 1, 8, 0);',
                 '    vector_dup(scratch<float>(Numerator), 0.f, 64, 1, 1, 8, 0);')
    v = change(v,'    copy_gm_to_ubuf(part16,','''    auto *mid=scratch<float>(Reduce);
    auto *last=mid+512;
    set_vector_mask(0,Mask);
    vcgadd(mid,acc,64,1,1,8);
    pipe_barrier(PIPE_V);
    vcgadd(last,mid,8,1,1,8);
    pipe_barrier(PIPE_V);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(scratch<float>(Mass)),
          reinterpret_cast<__ubuf__ uint32_t *>(last),1,8,8);
    pipe_barrier(PIPE_V);
    copy_gm_to_ubuf(part16,''')
    # PvFloat provides an entire 64x512 INT8 input/output ring.
    v=change(v,'    auto *codes = scratch<int8_t>(Raw);','    auto *codes = scratch<int8_t>(PvFloat) + group*Keys;')
    a=v.index('    copy_gm_to_ubuf(codes')
    z=v.index('#ifdef FLAGOS_PAGED_TIMING',a)
    v=v[:a]+'''    switch(group/Rows) {
    case 0: wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0); break;
    case 1: wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID1); break;
    case 2: wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID2); break;
    default: wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID3); break;
    }
''' +v[z:]
    v=change(v,'    pipe_barrier(PIPE_ALL);\n}\n}  // namespace','    pipe_barrier(PIPE_V);\n}\n}  // namespace')
    loads=''.join(f'''    copy_gm_to_ubuf(scratch<int8_t>(PvFloat)+{i}*Elements, storage+sub*VectorRows*Keys+{i}*Elements,0,1,Elements/BlockBytes,0,0);
    set_flag(PIPE_MTE2,PIPE_V,EVENT_ID{i});
''' for i in range(4))
    loop='    for (int group = 0; group < VectorRows; group += Rows) {'
    v=change(v,loop,loads+'#pragma unroll\n'+loop)
    v=change(v,'probe, trace);\n    }','probe, trace);\n    }\n    pipe_barrier(PIPE_ALL);')
    return v


def overlap(helper, c):
    # Each QK tile has disjoint L1 and L0B. Reuse QK at L0C offset 0
    # only after Fixpipe releases it. Persistent PV occupies the other 64 KiB.
    c=change(c,'    auto *local = reinterpret_cast<__cbuf__ int8_t *>(0);',
             '    auto *local = reinterpret_cast<__cbuf__ int8_t *>((page%4)*16384);')
    c=change(c,'    auto *right = reinterpret_cast<__cb__ int8_t *>(0);',
             '    auto *right = reinterpret_cast<__cb__ int8_t *>((page%4)*16384);')
    a=c.index('    // The next GM load')
    z=c.index('    set_flag(PIPE_MTE1, PIPE_M,',a)
    c=c[:a]+c[z:]
    a=c.index('    // The next L0B')
    z=c.index('    set_flag(PIPE_M, PIPE_FIX',a)
    c=c[:a]+c[z:]
    # PV uses L1 [0,128KiB) and both 32KiB halves of L0A/L0B.
    code=helper.read_text()
    a=code.index('void int8_product(')
    z=code.index('\n}',a)
    body=code[a:z]
    body=change(body,'__cbuf__ int8_t *>(0);','__cbuf__ int8_t *>((pair%2)*65536);')
    body=change(body,'__cbuf__ int8_t *>(kElements);','__cbuf__ int8_t *>((pair%2)*65536+kElements);')
    body=change(body,'__ca__ int8_t *>(0);','__ca__ int8_t *>((pair%2)*32768);')
    body=change(body,'__cb__ int8_t *>(0);','__cb__ int8_t *>((pair%2)*32768);')
    body=change(body,'    pipe_barrier(PIPE_ALL);','')
    helper.write_text(code[:a]+body+code[z:])
    return change(c,'    if ((band+1)*BandKeys < visible) return;',
                  '    pipe_barrier(PIPE_ALL);\n    if ((band+1)*BandKeys < visible) return;')


def chain(c):
    # QK(i) uses L1 160..224 KiB, PV(i-1) uses 0..128 KiB. Keep full
    # barriers across the initial pair of QKs and the final pair of PVs.
    c = change(c,'__cbuf__ int8_t *>((page%4)*16384);',
               '__cbuf__ int8_t *>(163840+(page%4)*16384);')
    c = change(c,'''    pipe_barrier(PIPE_ALL);
}

extern "C" [aicore] __attribute__((always_inline))
void _mlir_ciface_flagos_paged_pv_product''','''    if (band==0) {
        pipe_barrier(PIPE_ALL);
    } else {
        set_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID4);
        set_flag(PIPE_M,PIPE_MTE1,EVENT_ID3);
        wait_flag(PIPE_M,PIPE_MTE1,EVENT_ID3);
    }
}

extern "C" [aicore] __attribute__((always_inline))
void _mlir_ciface_flagos_paged_pv_product''')
    # After the PV prefetch, K(i) must have left L1 before K(i+1)
    # can overwrite it. Drain outstanding PV loads before reusing PV L1.
    c = change(c,'''    pipe_barrier(PIPE_ALL);
    if ((band+1)*BandKeys < visible) return;''','''    if ((band+1)*BandKeys < visible) {
        wait_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID4);
        if ((band+2)*BandKeys >= visible) {
            pipe_barrier(PIPE_ALL);
        } else {
            set_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID5);
            wait_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID5);
            set_flag(PIPE_M,PIPE_MTE1,EVENT_ID6);
            wait_flag(PIPE_M,PIPE_MTE1,EVENT_ID6);
        }
        return;
    }
    pipe_barrier(PIPE_ALL);''')
    return c


def half_page(c):
    # 128x64 INT32 scores, two slots at [0,32) and [32,64) KiB.
    # PV remains in [64,128) KiB. L0B uses 8 separate 8 KiB slices.
    c=change(c,'constexpr int QueryL1Address', '''constexpr int Stripe = 64;
static_assert(2*Stripe*TileRows*sizeof(int32_t)==65536);
constexpr int QueryL1Address''')
    c=c.replace('PageKeys','Stripe').replace('page / 4','page / 8').replace('page % 4','page % 8')
    c=c.replace('(page%4)*16384','(page%8)*8192')
    c=change(c,'    auto *accum = reinterpret_cast<__cc__ int32_t *>(0);',
             '    auto *accum = reinterpret_cast<__cc__ int32_t *>(0) + (page%2)*8192;')
    c=change(c,'int kvhead, int page) {','int kvhead, int page, int pages) {')
    c=change(c,'kvhead, first + page);','kvhead, first + page, pages);')
    c=change(c,'    mad(accum, left, right,', '''    if (page%8>=2) {
        if (page%2==0) wait_flag(PIPE_FIX,PIPE_M,EVENT_ID1);
        else wait_flag(PIPE_FIX,PIPE_M,EVENT_ID2);
    }
    mad(accum, left, right,''')
    c=change(c,'    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);\n    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);',
             '''    if (page%8+2 < pages) {
        if (page%2==0) set_flag(PIPE_FIX,PIPE_M,EVENT_ID1);
        else set_flag(PIPE_FIX,PIPE_M,EVENT_ID2);
    }''')
    # Wait for the last two score writes before using their slots in the next band.
    return change(c,'    if (band==0) {','''    set_flag(PIPE_FIX,PIPE_M,EVENT_ID0);
    wait_flag(PIPE_FIX,PIPE_M,EVENT_ID0);
    if (band==0) {''')


def lookahead(c):
    # PV L1 must be free by the following PV prefetch, not by the K load.
    # PV(0) first signals after QK(1), QK(2) consumes it after its K loads.
    c=change(c,'            wait_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID5);\n','')
    return change(c,'        set_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID4);',
        '''        if (band>=2) wait_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID5);
        set_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID4);''')


def late_fix(c):
    # Last stripe of QK(i) writes from L0C 0. PV(i-1) only uses
    # L0C 64 KiB. The last slot must be released before QK(i+1).
    c=change(c,'int kvhead, int page) {','int kvhead, int page, bool delay) {')
    c=change(c,'kvhead, first + page);','kvhead, first + page, band>0 && page+1==pages);')
    c=change(c,'    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);\n    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);',
             '''    if (delay) {
        set_flag(PIPE_FIX,PIPE_M,EVENT_ID3);
    } else {
        set_flag(PIPE_FIX,PIPE_M,EVENT_ID0);
        wait_flag(PIPE_FIX,PIPE_M,EVENT_ID0);
    }''')
    return change(c,'        wait_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID4);',
                  '''        wait_flag(PIPE_FIX,PIPE_M,EVENT_ID3);
        wait_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID4);''')


def double_ub(v):
    # Two rings occupy PvHalf and PvFloat plus spare tail. Neither array is
    # needed for the epilogue until all probability blocks have been consumed.
    v=change(v,'constexpr int PvFloat =','static_assert(PvHalf+65536<=192*1024);\nconstexpr int PvFloat =')
    v=v.replace('scratch<int8_t>(PvFloat)','scratch<int8_t>(PvHalf+(band%2)*32768)')
    v=change(v,'    copy_gm_to_ubuf(scratch<int8_t>(PvHalf+(band%2)*32768)+0',
               '''    if (band>=2) {
        if (band%2==0) wait_flag(PIPE_MTE3,PIPE_MTE2,EVENT_ID4);
        else wait_flag(PIPE_MTE3,PIPE_MTE2,EVENT_ID5);
    }
    copy_gm_to_ubuf(scratch<int8_t>(PvHalf+(band%2)*32768)+0''')
    return change(v,'probe, trace);\n    }\n    pipe_barrier(PIPE_ALL);',
                  '''probe, trace);
    }
    if ((band+2)*Keys < absolute_start+TileTokens) {
        if (band%2==0) set_flag(PIPE_MTE3,PIPE_MTE2,EVENT_ID4);
        else set_flag(PIPE_MTE3,PIPE_MTE2,EVENT_ID5);
    } else {
        pipe_barrier(PIPE_ALL);
    }''')


def deepen(src, stage, lower, cube, b):
    # The fixed 24K prefix guarantees at least two bands.
    layout = src/'c8_paged_int8_pv_layout.h'
    l=change(layout.read_text(),'2 * Sites * SlotBytes','3 * Sites * SlotBytes')
    layout.write_text(change(l,'core * 2 + band % 2','core * 3 + band % 3'))
    runtime=stage/'c8_paged_int8_pv_runtime.py'
    runtime.write_text(change(runtime.read_text(),'SITES * 2 * (2 *','SITES * 3 * (2 *'))
    b=change(b,'WORKSPACE_BYTES // (2 * SITES)','WORKSPACE_BYTES // (3 * SITES)')
    b=change(b,'2 * site + band % 2','3 * site + band % 3')
    c=change(cube.read_text(),'if (band==0) {','if (band<2) {')
    c=c.replace('if (band>=2) wait_flag','if (band>=3) wait_flag')
    c=change(c,'if ((band+1)*BandKeys < visible) {','if ((band+2)*BandKeys < visible) {')
    c=change(c,'if ((band+2)*BandKeys >= visible) {','if ((band+3)*BandKeys >= visible) {')
    c=change(c,'    set_quant_pre(0x38000000ULL);','''    if ((band+1)*BandKeys < visible) return;
    set_quant_pre(0x38000000ULL);''')
    cube.write_text(c)
    x=change(lower.read_text(),'one=1, two=2,','one=1, two=2, three=3,')
    x=change(x,'(4, 5, 8, 9, 10, 11, 12)','(4, 5, 6, 7, 8, 9, 10, 11, 12)')
    x=change(x,'    if second is None:',r'''    if event in ("qk","p"):
        rem = "%parity" if even=="%even" else even[:-5]+"_parity"
        mark = even+"_mid_"+event
        other = message(6 if event=="qk" else 7)
        branch = (f"{mark} = arith.cmpi eq, {rem}, %one : i32\nscf.if {mark} {{\n"
                  + indent(message(second), "  ") + "} else {\n" + indent(other,"  ") + "}\n")
        return f"scf.if {even} {{\n" + indent(message(first),"  ") + "} else {\n" + indent(branch,"  ") + "}\n"
    if second is None:''')
    x=x.replace(', %two : i32\\n%even',', %three : i32\\n%even').replace(', %two : i32\\n{even}',', %three : i32\\n{even}')
    x=change(x,'if band == "%previous":','if band != "%last_band":')
    x=change(x,'arith.cmpi sgt, %band, %zero','arith.cmpi sgt, %band, %one')
    x=change(x,'arith.subi %band, %one','arith.subi %band, %two')
    x=change(x,'    body += "%last_band =',r'''    body += "%tail = arith.subi %bands, %two : i32\n" + run_pv(cube, "%tail")
    body += "%last_band =''')
    lower.write_text(x)
    return b
