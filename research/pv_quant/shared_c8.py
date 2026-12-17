"""Build and test a private C8 cross-page INT8 PV variant with the original QK encoding."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

ap = argparse.ArgumentParser()
ap.add_argument('--board',type=int, required=True)
ap.add_argument('--keys',type=int,choices=[256,512,1024],required=True)
ap.add_argument('--rows',type=int,choices=[4,8,16,32])
ap.add_argument('--wide',action='store_true',help='use 256-column Cube PV tiles')
ap.add_argument('--fast',action='store_true',help='unroll repeated row operations')
ap.add_argument('--renorm',action='store_true',help='normalize with the decoded P mass while checking the original guard')
ap.add_argument('--opt',choices=['peak','short','lean','exact','compact','adaptive','static','carry'], help='specialized 910C PV experiment')
ap.add_argument('--grouped',action='store_true',help='reduce 16 P codes before FP32 conversion')
ap.add_argument('--ratio',type=float,default=64.)
ap.add_argument('--row-sum', action='store_true', help='use a masked final reduction for 32 grouped sums')
ap.add_argument('--stream', action='store_true', help='pipeline P transfer and accumulate denominator lanes')
ap.add_argument('--sat', action='store_true', help='use hardware saturation on P conversion')
ap.add_argument('--overlap', action='store_true', help='pipeline four QK pages and two PV products')
ap.add_argument('--chain', action='store_true', help='separate K and PV in L1 for cross-stage prefetch')
ap.add_argument('--half-page', action='store_true', help='ping-pong QK in the first 64 KiB of L0C')
ap.add_argument('--lookahead', action='store_true', help='start loading the next K before the second V finishes L1')
ap.add_argument('--deep', action='store_true', help='three slots, QK two bands ahead of PV')
ap.add_argument('--late-fix', action='store_true', help='wait for the last QK write only after independent PV MAD')
ap.add_argument('--double-ub',action='store_true',help='ping-pong the 32KiB INT8 stream buffers')
options = ap.parse_args()
if options.double_ub and not options.stream:
    ap.error('double-ub requires --stream')
if options.late_fix and (not options.lookahead or options.half_page or options.deep):
    ap.error('late-fix requires --lookahead with two slots and 128-column QK')
if options.deep and (not options.chain or options.half_page):
    ap.error('deep requires --chain and 128-column QK')
if options.lookahead and not options.chain:
    ap.error('lookahead requires --chain')
if options.half_page and not options.chain:
    ap.error('half-page requires --chain')
if options.chain and not options.overlap:
    ap.error('chain requires --overlap')
if options.overlap and options.opt!='carry':
    ap.error('overlap requires --opt carry')
if (options.stream or options.sat) and options.opt!='carry':
    ap.error('stream and sat require --opt carry')
if options.grouped and not (options.renorm and options.opt in ('exact','adaptive')):
    ap.error('--grouped requires --renorm and --opt exact or adaptive')
if options.row_sum and not (options.grouped and options.opt=='exact'):
    ap.error('--row-sum requires --grouped --opt exact')
board = options.board
assert 0<=board<=7
root = Path('/data/flagos-qwen3-int8-2507/reports')
frozen = root/'quant-attention-resume-Jt8gkS'
name = 'c8-paged-int8-pv-replay-v11'
work = Path(tempfile.mkdtemp(prefix='quant-attention-resume-pv-',dir=root))
print(work,flush=True)
for f in frozen.iterdir():
    if f.is_dir() and f.name not in (name,'c8-paged-int8-pv-build-v12'):
        (work/f.name).symlink_to(f, target_is_directory=True)
stage=work/name/'input'
shutil.copytree(frozen/name/'input',stage)
def replace(path, old, new):
    text=path.read_text()
    assert text.count(old)==1,old
    path.write_text(text.replace(old,new))
launcher=stage/'run-replay.sh'
replace(launcher,'$1==1 && $2==0 && $3==2',f'$1=={board} && $2==0 && $3=={2*board}')
replace(launcher,'proc-mem -i 1 ',f'proc-mem -i {board} ')
replace(launcher,'for device in 0 1; do','for device in 0; do')
replace(launcher,'ASCEND_VISIBLE_DEVICES=2 ',f'ASCEND_VISIBLE_DEVICES={2*board} ')
replace(stage/'bench_c8_paged_int8_pv.py','logical_die=2',f'logical_die={2*board}')
build = work/'c8-paged-int8-pv-build-v12'
src = build/'input'
shutil.copytree(frozen/build.name/'input',src)
k=options.keys
r=options.rows or 4096//k
assert r*k in (4096,8192)
n=r*k//4096
replace(src/'lower_c8_paged_int8_pv.py','band_keys=1024, band_round=1023',f'band_keys={k}, band_round={k-1}')
replace(src/'c8_paged_int8_pv_layout.h','BandKeys = 1024',f'BandKeys = {k}')
if not options.wide:
    replace(src/'c8_band_pv_cube.cce','kKeys = 256','kKeys = 128')
    replace(src/'c8_band_pv_cube.cce','pair / 2 * kHeads','pair / 4 * kHeads')
    replace(src/'c8_band_pv_cube.cce','pair % 2 * kKeys','pair % 4 * kKeys')
import struct
scale=struct.unpack('I',struct.pack('f',1/k))[0]
replace(src/'c8_paged_int8_pv_cube.cce','set_quant_pre(FixScale);',f'set_quant_pre({hex(scale)}ULL);')
pack=src/'c8_stream_pv_pack.cce'
replace(pack,'DynamicScale = Keys == 1024',f'DynamicScale = Keys == {k}')
replace(pack,'constexpr int Rows = 4;',f'constexpr int Rows = {r};')
# Reclaim unused phase buffer. Both reductions fit in (1/8 + 1/64 + 1/512).
replace(pack,'Reduce = Phase + Elements * sizeof(float)','Reduce = Phase')
p=pack.read_text().replace('Rows * (Keys / 2) * sizeof(float)','Rows * (Keys / 4) * sizeof(float)')
pack.write_text(p)
vector=src/'c8_paged_int8_pv_vector.cce'
v=vector.read_text().replace('FLAGOS_STREAM_BAND 1024',f'FLAGOS_STREAM_BAND {k}')
v=v.replace('Keys == 1024 && Rows == 4',f'Keys == {k} && Rows == {r}')
v=v.replace('band == 24 &&',f'band == {24576//k} &&')
lo=v.index('    for (int row',v.index('copy_gm_to_ubuf(codes'))
v=v[:lo]+v[v.index('    set_flag(PIPE_MTE2, PIPE_V',lo):]
v=v.replace('    vadd(weights, weights, phases, Elements / FloatLanes, 1, 1, 1, 8, 8, 8);','')
# Third reduction produces 1 (K512) or 2 (K1024) elements per row.
a=v.index('    vcgadd(sum_pair')
b=v.index('    vbrcb(',a)
reduce=''
if k>=512:
    reduce=f"""    vcgadd(sum_pair, sum_next, {n}, 1, 1, 8);
    vcgmax(peak_pair, peak_next, {n}, 1, 1, 8);
    pipe_barrier(PIPE_V);
"""
if k==512:
    reduce+='''    auto *sum_even = sum_pair;
    auto *peak_even = peak_pair;
'''
else:
    # K256 starts with four elements per row; first halve then repeat.
    reduce+='''    auto *sum_even = scratch<float>(PvFloat);
    auto *sum_odd = sum_even + 2*FloatLanes;
    auto *peak_even = sum_odd + 2*FloatLanes;
    auto *peak_odd = peak_even + 2*FloatLanes;
    auto *even = scratch<uint32_t>(QScale);
    auto *odd = even + BlockFloats;
'''
    for i,count in enumerate(([2*r,r] if k==256 else [r])):
        source='next' if k==256 else 'pair'
        if i:
            reduce+='''    auto *sum_second = sum_pair;
    auto *peak_second = peak_pair;
    set_vector_mask(0, Mask);
    vmuls(sum_second, sum_even, 1.f, 1, 1, 1, 8, 8);
    vmuls(peak_second, peak_even, 1.f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
'''
            source='second'
        mask=(1<<(2*min(32,count)))-1
        reduce+=f"""    set_vector_mask(0, 3);
    vector_dup(even, uint32_t{{{hex(mask & 0x55555555)}}}, 1, 1, 1, 8, 0);
    vector_dup(odd, uint32_t{{{hex(mask & 0xaaaaaaaa)}}}, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, 0);
"""
        for stat in ['sum','peak']:
            for lane in ['even','odd']:
                reduce+=f'    vreducev2(reinterpret_cast<__ubuf__ uint32_t *>({stat}_{lane}), reinterpret_cast<__ubuf__ uint32_t *>({stat}_{source}), {lane}, {(count+31)//32}, 1, 0, 8, 0);\n'
        reduce+=f"""    pipe_barrier(PIPE_V);
    set_vector_mask(0, {hex((1<<count)-1)}ULL);
    vadd(sum_even, sum_even, sum_odd, 1, 1, 1, 1, 8, 8, 8);
    vmax(peak_even, peak_even, peak_odd, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
"""
reduce+='''    auto *sums = scratch<float>(PvFloat) + 8*FloatLanes;
    auto *peaks = sums + 4*FloatLanes;
    auto *constant = peaks + 4*FloatLanes;
'''
v=v[:a]+reduce+v[b:]
reps=max(r//8,1)
for stat in ['sum','peak']:
    v=v.replace('*>('+stat+'_even), 1, 8, 1);',f'*>({stat}_even), 1, 8, {reps});')
a=v.index('    set_vector_mask(0, 0xffffffffULL);\n    vector_dup(constant')
b=v.index('    pipe_barrier(PIPE_V);\n    set_vector_mask(0, Mask);',a)
if r>=8:
    part=v[a:b].replace('0xffffffffULL','Mask').replace(', 1, 1, 1, 8, 0);',f', {reps}, 1, 1, 8, 0);').replace('sums, 1,',f'sums, {reps},').replace('1e-20f, 1,',f'1e-20f, {reps},').replace('127.f), 1,',f'127.f), {reps},').replace('constant, peaks, 1,',f'constant, peaks, {reps},')
    v=v[:a]+part+v[b:]
if options.fast:
    a=v.index('    for (int row',v.index('vconv_s82f16(logits'))
    b=v.index('    pipe_barrier(PIPE_V);',a)
    v=v[:a]+''.join(f'    vmul(logits+{i}, logits+{i}, coefficients + group * (BlockBytes / sizeof(__fp16)), Rows, 1, 1, 0, {k//16}, {k//16}, 1);\n' for i in range(0,k,128))+v[b:]
    a=v.index('    for (int row',v.index('vexp(weights'))
    v=v[:a]+'    if ((band + 1) * Keys > absolute_start + first_row / 2 + 1)\n'+v[a:]
    a=v.index('    for (int row',v.index('statistics = get_sys_cnt()'))
    b=v.index('    pipe_barrier(PIPE_V);',a)
    v=v[:a]+''.join(f'    vmul(weights+{i}, weights+{i}, scales, Rows, 1, 1, 0, {k//8}, {k//8}, 1);\n' for i in range(0,k,64))+v[b:]
if options.renorm:
    assert (k==512 and r in (8,16)) or (k==256 and r==32)
    v=v.replace('constexpr int Numerator = BandStep + 2 * VectorRows * BlockBytes;',
                'constexpr int QMass = BandStep + 2 * VectorRows * BlockBytes;\nconstexpr int Numerator = QMass + VectorRows * BlockBytes;')
    v=v.replace('    vector_dup(scratch<float>(Mass),','    vector_dup(scratch<float>(QMass), 0.f, VectorRows * BlockFloats / FloatLanes, 1, 1, 8, 0);\n    vector_dup(scratch<float>(Mass),')
    pos=v.index('\n',v.index('    copy_ubuf_to_gm(destination + first_row'))
    v=v[:pos]+'''
    // The emitted codes are also the source of the decoded normalization mass.
    auto *qm = scratch<float>(QMass) + group * BlockFloats;
    auto *buf = scratch<float>(Reduce);
    auto *tmp = buf + Elements/8;
    auto *red = tmp + Elements/64;
    auto *expanded = scratch<float>(PvFloat);
    vconv_s82f16(logits, codes, Elements / HalfLanes, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, Mask);
    vconv_f162f32(weights, logits, Elements / FloatLanes, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    vcgadd(buf, weights, Elements/64, 1, 1, 8);
    pipe_barrier(PIPE_V);
    vcgadd(tmp, buf, Elements/512, 1, 1, 8);
    pipe_barrier(PIPE_V);
    vcgadd(red, tmp, Elements/4096, 1, 1, 8);
    pipe_barrier(PIPE_V);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(expanded),
          reinterpret_cast<__ubuf__ uint32_t *>(red),1,8,Rows/8);
    pipe_barrier(PIPE_V);
    vmul(expanded,expanded,steps+group*BlockFloats,Rows/8,1,1,1,8,8,8);
    pipe_barrier(PIPE_V);
    vadd(qm,qm,expanded,Rows/8,1,1,1,8,8,8);
    pipe_barrier(PIPE_V);
''' +v[pos:]
    if k==256:
        # 32 x 4 sums. Combine adjacent pairs twice, like the K256 peak reduction.
        v=v.replace('    vcgadd(red, tmp, Elements/4096, 1, 1, 8);','''    auto *mask0 = scratch<uint32_t>(QScale);
    auto *mask1 = mask0 + BlockFloats;
    auto *even = expanded + 4 * FloatLanes;
    auto *odd = even + FloatLanes;
    for (int i = 2; i >= 1; --i) {
        set_vector_mask(0, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(even), reinterpret_cast<__ubuf__ uint32_t *>(tmp), mask0, i, 1, 0, 8, 0);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t *>(odd), reinterpret_cast<__ubuf__ uint32_t *>(tmp), mask1, i, 1, 0, 8, 0);
        pipe_barrier(PIPE_V);
        set_vector_mask(0, Mask);
        vadd(tmp, even, odd, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
    red = tmp;''')
    pos=v.index('    vdiv(acc, acc, mass')
    v=v[:pos]+'''    mass = scratch<float>(QMass);
    vmuls(mass,mass,1.f/Keys,VectorRows/8,1,1,8,8);
    pipe_barrier(PIPE_V);
    vmaxs(mass,mass,1e-30f,VectorRows/8,1,1,8,8,false,false);
    pipe_barrier(PIPE_V);
''' + v[pos:]
vector.write_text(v)
replace(stage/'c8_paged_int8_pv_runtime.py','BAND = 1024',f'BAND = {k}')
bench = stage/'bench_c8_paged_int8_pv.py'
b = bench.read_text().replace(' + phase).clamp_max',').clamp_max')
b = b.replace('kvhead].float().T / BAND','kvhead].float().T / 1024')
b = b.replace('same_contract=error(samples, expected),','same_contract=error(samples, expected), full_vs_c8=error(result, baseline),')
b=b.replace('                record["profiles"][name][metric] = row','''                record["profiles"][name][metric] = row
                if metric == "PipeUtilization":
                    def direct():
                        return shared.attend(cache, scales, CONTEXT, outputs[name][0], name)
                    extra, = profile_graph(direct, out.parent / "profiles" / name / "direct", metric)
                    extra["kernels"] = {k:v for k,v in extra["kernels"].items() if 'token_prefill_carried' in k}
                    record["profiles"][name]["direct"] = extra''')
if options.renorm:
    b=b.replace('            for band in range(band_count):','            qmass=torch.zeros_like(mass)\n            for band in range(band_count):')
    b=b.replace('                partial = (quantized','                qmass += quantized.sum(-1,keepdim=True)*(peak/127.)\n                partial = (quantized')
    assert 'value_scale[kvhead].float() / mass' in b
    b=b.replace('value_scale[kvhead].float() / mass','value_scale[kvhead].float() / qmass.clamp_min(1e-30)')
if options.opt:
    if options.opt in ('static','carry'):
        from throughput_c8 import specialize
    else:
        from adaptive_c8 import specialize
    b = specialize(src, stage, options, b)
bench.write_text(b)
subprocess.run(['bash',str(src/'run-c8-paged-int8-pv-build.sh'),str(work),str(build)],check=True)
(build/'driver.status').write_text('0\n')
subprocess.run(['bash',str(launcher),str(work)],check=True)
