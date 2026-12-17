"""Preserve the C8 ABI and specialize private copies created by shared_c8.py."""
import math


def change(text, old, new):
    assert text.count(old)==1,old
    return text.replace(old,new)


def peak_512(v,short):
    # Four contiguous 128-column FP16 stripes. The final causal group
    # keeps the existing post-mask reduction to exclude unseen tokens.
    v=change(v,'void reduce_statistics(', 'void reduce_statistics(bool full, ')
    v=change(v,'reduce_statistics(weights,', 'reduce_statistics((band+1)*Keys<=absolute_start+first_row/2+1, weights,')
    start=v.index('    vcgadd(sum, weights')
    end=v.index('    auto *sum_even',start)
    v=v[:start]+'''    if (full) {
        auto *logits=scratch<__fp16>(Short);
        auto *tmp=scratch<__fp16>(Peak);
        auto *mx=tmp+Rows*128;
        set_vector_mask(Mask,Mask);
        vmax(tmp, logits, logits+128, Rows,1,1,1,8,32,32);
        vmax(tmp+Rows*128, logits+256, logits+384, Rows,1,1,1,8,32,32);
        pipe_barrier(PIPE_V);
        vmax(tmp,tmp,tmp+Rows*128,Rows,1,1,1,8,8,8);
        pipe_barrier(PIPE_V);
        vcmax(mx,tmp,Rows,1,1,8,Order_t::ONLY_VALUE);
        pipe_barrier(PIPE_V);
        set_vector_mask(0,0xffff);
        vconv_f162f32(peak_pair,mx,1,1,1,8,4);
        pipe_barrier(PIPE_V);
        vexp(peak_pair,peak_pair,1,1,1,8,8);
        set_vector_mask(0,Mask);
    } else {
        vcgmax(peak,weights,Elements/FloatLanes,1,1,8);
        pipe_barrier(PIPE_V);
        vcgmax(peak_next,peak,Elements/(8*FloatLanes),1,1,8);
        pipe_barrier(PIPE_V);
        vcgmax(peak_pair,peak_next,2,1,1,8);
    }
    vcgadd(sum, weights, Elements / FloatLanes, 1, 1, 8);
    pipe_barrier(PIPE_V);
    vcgadd(sum_next, sum, Elements / (8 * FloatLanes), 1, 1, 8);
    pipe_barrier(PIPE_V);
    vcgadd(sum_pair, sum_next, 2, 1, 1, 8);
    pipe_barrier(PIPE_V);
''' +v[end:]
    if short:
        a=v.index('    vcgadd(sum, weights')
        b=v.index('    auto *sum_even',a)
        v=v[:a]+'''    vcadd(sum,weights,Elements/FloatLanes,1,1,8,0);
    pipe_barrier(PIPE_V);
    vcgadd(sum_pair,sum,2,1,1,8);
    pipe_barrier(PIPE_V);
'''+v[b:]
    return v


def specialize(src,stage,opt,b):
    vector=src/'c8_paged_int8_pv_vector.cce'
    v=vector.read_text()
    if opt.opt in ('lean','exact'):
        assert opt.keys==512 and opt.rows==16 and opt.fast and opt.wide
        if opt.opt=='lean':
            v=change(v,'    vector_dup(constant, 127.f, 2, 1, 1, 8, 0);','')
            v=change(v,'    vdiv(inv, constant, peaks, 2, 1, 1, 1, 8, 8, 8);',
                     '    vrec(inv, peaks, 2, 1, 1, 8, 8);\n    pipe_barrier(PIPE_V);\n    vmuls(inv,inv,127.f,2,1,1,8,8);')
        a=v.index('    pipe_barrier(PIPE_V);',v.index('    vmul(weights+448'))
        z=v.index('    vconv_f322f16r(logits',a)
        v=v[:a]+'    pipe_barrier(PIPE_V);\n'+v[z:]
        if opt.renorm and opt.grouped:
            a=v.index('    set_vector_mask(0, Mask);',v.index('    // The emitted codes'))
            z=v.index('    vbrcb(',a)
            v=v[:a]+'''    auto *hs=scratch<__fp16>(Peak);
    vcgadd(hs,logits,64,1,1,8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0,Mask);
    vconv_f162f32(weights,hs,8,1,1,8,4);
    pipe_barrier(PIPE_V);
    vcgadd(buf,weights,8,1,1,8);
    pipe_barrier(PIPE_V);
    auto *mask0=scratch<uint32_t>(QScale);
    auto *even=expanded+256;
    auto *odd=even+64;
    // 32 remaining columns per row form four sums. Halve twice.
    for(int i=0;i<2;i++) {
        set_vector_mask(0,3);
        vector_dup(mask0,0x55555555u,1,1,1,8,0);
        vector_dup(mask0+8,0xaaaaaaaau,1,1,1,8,0);
        pipe_barrier(PIPE_V);
        set_vector_mask(0,0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(even),reinterpret_cast<__ubuf__ uint32_t *>(buf),mask0,1,1,0,8,0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(odd),reinterpret_cast<__ubuf__ uint32_t *>(buf),mask0+8,1,1,0,8,0);
        pipe_barrier(PIPE_V);
        set_vector_mask(0,Mask);
        vadd(buf,even,odd,1,1,1,1,8,8,8);
        pipe_barrier(PIPE_V);
    }
    red=buf;
''' +v[z:]
            if opt.row_sum:
                a=v.index('    vcgadd(buf,weights,8',v.index('    // The emitted codes'))
                z=v.index('    red=buf;',a)
                # Each row now has 32 FP32 partials. Four 32-byte blocks
                # separate rows. The low 32 lanes are the only valid inputs.
                v=v[:a]+'''    set_vector_mask(0,0xffffffffULL);
    vcadd(buf,weights,16,1,1,4,0);
    pipe_barrier(PIPE_V);
    set_vector_mask(0,Mask);
''' + v[z:]
        vector.write_text(v)
        return b
    if opt.opt == 'compact':
        assert opt.keys==512 and opt.rows==16 and opt.fast and opt.wide
        a=v.index('    vcgadd(sum, weights')
        end=v.index('    auto *sum_even',a)
        v=v[:a]+'''    vcmax(peak,weights,Elements/64,1,1,8,Order_t::ONLY_VALUE);
    vcadd(sum,weights,Elements/64,1,1,8,0);
    pipe_barrier(PIPE_V);
    vcgmax(peak_pair,peak,2,1,1,8);
    vcgadd(sum_pair,sum,2,1,1,8);
    pipe_barrier(PIPE_V);
'''+v[end:]
        v=change(v,'    vmins(weights, weights, 127.f, Elements / FloatLanes, 1, 1, 8, 8);','')
        vector.write_text(v)
        return b
    if opt.opt in ('peak','short'):
        assert opt.keys==512 and opt.rows==16 and opt.fast and opt.wide
        vector.write_text(peak_512(v,opt.opt=='short'))
        return b
    return adaptive(src,stage,opt,b)

# Select scales per row. Four 32-bit masks cover the 128-row Cube tile.
# A single set bit requires two partials. AIV and AIC read the same masks.
def adaptive(src, stage, opt, b):
    assert opt.opt=='adaptive' and opt.keys==256 and opt.rows==32 and opt.renorm and not opt.wide and opt.fast
    assert 1. <= opt.ratio <= 4096 and math.isfinite(opt.ratio)
    layout=src/'c8_paged_int8_pv_layout.h'
    layout.write_text(change(layout.read_text(),'2 * ScoreBytes + PvBytes;', '2 * ScoreBytes + 2 * PvBytes + 128;'))
    runtime=stage/'c8_paged_int8_pv_runtime.py'
    runtime.write_text(change(runtime.read_text(),'(2 * SCORE_BYTES + PARTIAL_BYTES)','(2 * SCORE_BYTES + 2*PARTIAL_BYTES + 128)'))
    cube=src/'c8_paged_int8_pv_cube.cce'
    c=cube.read_text()
    start=c.index('    const int pairs =')
    end=c.index('    pipe_barrier(PIPE_ALL);',start)
    c=c[:start]+'''    const int first = band*2;
    auto *status=reinterpret_cast<__gm__ int32_t *>(storage+2*ScoreBytes+2*PvBytes);
    auto *bits=reinterpret_cast<volatile __gm__ int32_t *>(status);
    dcci(status,cache_line_t::SINGLE_CACHE_LINE,dcci_dst_t::CACHELINE_OUT);
    dcci(status+16,cache_line_t::SINGLE_CACHE_LINE,dcci_dst_t::CACHELINE_OUT);
    const bool split=(bits[0]|bits[8]|bits[16]|bits[24])!=0;
    auto *result=reinterpret_cast<__gm__ __fp16 *>(storage+2*ScoreBytes);
    set_quant_pre(0x3b800000ULL);
    for(int step=0;step<2;++step) {
        int8_product<true,BandKeys>(probability+step*128,value,kvhead,first+step,step==0||split);
        if (step==1 || split) {
            copy_matrix_cc_to_gm(result+(split?step:0)*TileRows*Dim,reinterpret_cast<__cc__ int32_t *>(0),
                      0,Dim,TileRows,Dim,TileRows,0,QuantMode_t::DEQF16,0,false,true);
            pipe_barrier(PIPE_ALL);
        }
    }
''' +c[end:]
    cube.write_text(c)
    vector=src/'c8_paged_int8_pv_vector.cce'
    v=vector.read_text().replace('QMass = BandStep + 2 *','QMass = BandStep + 4 *')
    v=v.replace('(band % 2) * VectorRows * BlockFloats','(band % 2) * 2 * VectorRows * BlockFloats')
    a=v.index('void reduce_statistics(')
    z=v.index('void encode_rows(',a)
    v=v[:a]+'''void deinterleave(__ubuf__ float *x,__ubuf__ float *left,__ubuf__ float *right,int reps) {
    auto *m=scratch<uint32_t>(QScale);
    set_vector_mask(0,0);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(left),reinterpret_cast<__ubuf__ uint32_t *>(x),m,reps,1,0,8,0);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(right),reinterpret_cast<__ubuf__ uint32_t *>(x),m+8,reps,1,0,8,0);
    pipe_barrier(PIPE_V);
    set_vector_mask(0,Mask);
}

[aicore] __attribute__((always_inline))
void split_reduce(__ubuf__ float *x,__ubuf__ float *l,__ubuf__ float *r,bool peak) {
    // [32,256] -> [32,4] -> [32,2]. All scratch addresses are disjoint.
    auto *buf=scratch<float>(Reduce);
    auto *even=buf+128;
    auto *odd=even+64;
    set_vector_mask(0,Mask);
    if(peak) vcmax(buf,x,128,1,1,8,Order_t::ONLY_VALUE);
    else vcadd(buf,x,128,1,1,8,0);
    pipe_barrier(PIPE_V);
    deinterleave(buf,even,odd,2);
    if(peak) vmax(buf,even,odd,1,1,1,1,8,8,8);
    else vadd(buf,even,odd,1,1,1,1,8,8,8);
    pipe_barrier(PIPE_V);
    deinterleave(buf,l,r,1);
}

[aicore] __attribute__((always_inline))
void broadcast32(__ubuf__ float *out,__ubuf__ float *in) {
    vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(out),reinterpret_cast<__ubuf__ uint32_t *>(in),1,8,4);
}

[aicore] __attribute__((always_inline))
''' + v[z:]
    a=v.index('    reduce_statistics(weights')
    z=v.index('    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);',a)
    v=v[:a]+'''    auto *m=scratch<uint32_t>(QScale);
    set_vector_mask(0,3);
    vector_dup(m,0x55555555u,1,1,1,8,0);
    vector_dup(m+8,0xaaaaaaaau,1,1,1,8,0);
    pipe_barrier(PIPE_V);
    auto *l=scratch<float>(PvFloat);
    auto *r=l+64;
    auto *hi=r+64;
    auto *lo=hi+64;
    auto *flag=lo+64;
    auto *ls=flag+64;
    auto *rs=ls+256;
    auto *constant=rs+256;
    auto *inv0=constant+256;
    auto *inv1=inv0+256;
    auto *s0=steps+group*BlockFloats;
    auto *s1=s0+VectorRows*BlockFloats;
    split_reduce(weights,l,r,true);
    set_vector_mask(0,0xffffffffULL);
    vmax(hi,l,r,1,1,1,1,8,8,8);
    vmin(lo,l,r,1,1,1,1,8,8,8);
    pipe_barrier(PIPE_V);
    vmuls(lo,lo,RATIO_VALUE,1,1,1,8,8);
    pipe_barrier(PIPE_V);
    auto *choice=reinterpret_cast<__ubuf__ uint32_t *>(flag);
    auto *picked0=inv1+256;
    auto *picked1=inv1+320;
    vcmp_gt(hi,lo,1,1,1,1,8,8,8);
    pipe_barrier(PIPE_V);
    vsel(picked0,l,hi,1,1,1,1,8,8,8);
    vsel(picked1,r,hi,1,1,1,1,8,8,8);
    vsub(lo,hi,lo,1,1,1,1,8,8,8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0,Mask);
    vcmpvs_gt(reinterpret_cast<__ubuf__ uint8_t *>(flag),lo,0.f,1,1,1,1,8);
    broadcast32(ls,picked0);
    broadcast32(rs,picked1);
    vector_dup(constant,127.f,4,1,1,8,0);
    pipe_barrier(PIPE_V);
    vmaxs(ls,ls,1.e-20f,4,1,1,8,8,false,false);
    vmaxs(rs,rs,1.e-20f,4,1,1,8,8,false,false);
    pipe_barrier(PIPE_V);
    vmuls(s0,ls,256.f/127.f,4,1,1,8,8);
    vmuls(s1,rs,256.f/127.f,4,1,1,8,8);
    vdiv(inv0,constant,ls,4,1,1,1,8,8,8);
    vdiv(inv1,constant,rs,4,1,1,1,8,8,8);
    pipe_barrier(PIPE_V);
    split_reduce(weights,l,r,false);
    vadd(l,l,r,1,1,1,1,8,8,8);
    pipe_barrier(PIPE_V);
    broadcast32(ls,l);
    pipe_barrier(PIPE_V);
    vadd(mass+group*8,mass+group*8,ls,4,1,1,1,8,8,8);
    vmul(weights,weights,inv0,32,1,1,0,32,32,1);
    vmul(weights+64,weights+64,inv0,32,1,1,0,32,32,1);
    vmul(weights+128,weights+128,inv1,32,1,1,0,32,32,1);
    vmul(weights+192,weights+192,inv1,32,1,1,0,32,32,1);
    pipe_barrier(PIPE_V);
    vconv_f322f16r(logits,weights,128,1,1,4,8);
    pipe_barrier(PIPE_V);
    set_vector_mask(Mask,Mask);
    vconv_f162s8r(codes,logits,64,1,1,4,8);
''' +v[z:]
    v=v.replace('RATIO_VALUE',f'{opt.ratio:.8f}f')
    a=v.index('    // The emitted codes')
    z=v.index('#ifdef FLAGOS_PAGED_TIMING',a)
    v=v[:a]+'''    auto *status=reinterpret_cast<__gm__ uint32_t *>(destination+paged::ScoreBytes+2*paged::PvBytes);
    copy_ubuf_to_gm(status+(first_row/32)*8,choice,0,1,1,0,0);
    vconv_s82f16(logits,codes,64,1,1,8,4);
    pipe_barrier(PIPE_V);
    set_vector_mask(0,Mask);
    vconv_f162f32(weights,logits,128,1,1,8,4);
    pipe_barrier(PIPE_V);
    split_reduce(weights,l,r,false);
    broadcast32(ls,l);
    broadcast32(rs,r);
    pipe_barrier(PIPE_V);
    vmul(ls,ls,s0,4,1,1,1,8,8,8);
    vmul(rs,rs,s1,4,1,1,1,8,8,8);
    pipe_barrier(PIPE_V);
    vadd(ls,ls,rs,4,1,1,1,8,8,8);
    pipe_barrier(PIPE_V);
    auto *qm=scratch<float>(QMass)+group*8;
    vadd(qm,qm,ls,4,1,1,1,8,8,8);
    pipe_barrier(PIPE_V);
''' +v[z:]
    a=v.index('    copy_gm_to_ubuf(part16')
    z=v.index('\n}',a)
    merge=v[a:z].replace('partial + sub * Channels','partial + (sub+2*side) * Channels')
    v=v[:a]+'''    auto *status=reinterpret_cast<__gm__ int32_t *>(storage+2*paged::ScoreBytes+2*paged::PvBytes);
    auto *bits=reinterpret_cast<volatile __gm__ int32_t *>(status);
    dcci(status,cache_line_t::SINGLE_CACHE_LINE,dcci_dst_t::CACHELINE_OUT);
    dcci(status+16,cache_line_t::SINGLE_CACHE_LINE,dcci_dst_t::CACHELINE_OUT);
    const int count=1+((bits[0]|bits[8]|bits[16]|bits[24])!=0);
    for(int side=0;side<count;side++) {
''' +merge+'''
        steps+=VectorRows*BlockFloats;
    }''' +v[z:]
    if opt.grouped:
        v=change(v,'''    if(peak) vcmax(buf,x,128,1,1,8,Order_t::ONLY_VALUE);
    else vcadd(buf,x,128,1,1,8,0);''','''    auto *mid=buf+256;
    if(peak) vcgmax(mid,x,128,1,1,8);
    else vcgadd(mid,x,128,1,1,8);
    pipe_barrier(PIPE_V);
    if(peak) vcgmax(buf,mid,16,1,1,8);
    else vcgadd(buf,mid,16,1,1,8);''')
        a=v.index('    vconv_f162f32(weights,logits,128')
        z=v.index('    broadcast32(ls,l);',a)
        # FP16 exactly represents every integer up to 2048. Reduce 16 codes
        # before promotion, since each group sums to at most 16*127.
        v=v[:a]+'''    set_vector_mask(Mask,Mask);
    auto *qs=scratch<__fp16>(Peak);
    vcgadd(qs,logits,64,1,1,8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0,Mask);
    vconv_f162f32(weights,qs,8,1,1,8,4);
    pipe_barrier(PIPE_V);
    vcgadd(scratch<float>(Reduce),weights,8,1,1,8);
    pipe_barrier(PIPE_V);
    deinterleave(scratch<float>(Reduce),l,r,1);
''' +v[z:]
    vector.write_text(v)
    return reference(b,opt)

def reference(b,opt):
    func='''def paired(weights):
    ratio=RATIO_VALUE
    p=weights.reshape(128,2,128)
    peaks=p.amax(-1)
    hi=peaks.amax(-1,keepdim=True)
    lo=peaks.amin(-1,keepdim=True)
    choice=(hi>lo*ratio)
    local=choice.view(4,32).any(-1)
    used=torch.where(choice,peaks,hi).clamp_min(1e-20)
    code=(p*(127./used[:,:,None])).clamp_max(127).half().round().float()
    return code,used,local


def pair_dot(code,used,local,values):
    if local.any():
        products=torch.bmm(code.transpose(0,1),values.reshape(2,128,-1)).transpose(0,1)
        parts=(products/256).half().float()
        result=(parts*(used[:,:,None]*(256/127.))).sum(1)
    else:
        parts=((code.reshape(128,256)@values)/256).half().float()[:,None,:]
        result=parts[:,0]*(used[:,0:1]*(256/127.))
    return result,parts


'''.replace('RATIO_VALUE',str(opt.ratio))
    b=b.replace('def pytorch_int8_pv(',func+'def pytorch_int8_pv(')
    a=b.index('                peak = weights.amax')
    z=b.index('            valid =',a)
    b=b[:a]+'''                code,used,local=paired(weights)
                qmass += (code.sum(-1)*(used/127.)).sum(-1,keepdim=True)
                num += pair_dot(code,used,local,values)[0]
''' + b[z:]
    b=change(b,'product = state[2 * SCORE_BYTES:].view(torch.float16).view(2 * ROWS, DIM)',
             'product = state[2*SCORE_BYTES:-128].view(torch.float16).view(2,128,DIM).transpose(0,1)')
    a=b.index('    want_p = ')
    z=b.index('    want_mass =',a)
    b=b[:a]+'''    code,used,local=paired(torch.nn.functional.pad(weight,(0,BAND-live)))
    want_p=code.reshape(128,256)[:,:live]
    got=state[-128:].view(torch.int32)[::8].bool()
    _,want_product=pair_dot(prob.float().reshape(128,2,128),used,got,vc[key_start:key_start+BAND,kvhead].float())
    product=product[:,:want_product.shape[1]]
''' +b[z:]
    b=change(b,'        qk_mismatched=', '        split_groups=got.tolist(), expected_groups=local.tolist(),\n        qk_mismatched=')
    b=change(b,'    q, k, v, _ = reference_arguments', '''    print("PAIRED_CHECK", handoff,flush=True)
    assert handoff["split_groups"]==handoff["expected_groups"] and not any(handoff[key] for key in ("qk_mismatched","p_mismatched","pv_mismatched","masked_p_nonzero")), handoff
    q, k, v, _ = reference_arguments''')
    return b
