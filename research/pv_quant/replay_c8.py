"""Build and test a private C8 K128 INT8 PV variant with the original QK encoding."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

ap = argparse.ArgumentParser()
ap.add_argument('--board',type=int, required=True)
ap.add_argument('--mode', choices=['rows4','rows32','vector'], default='vector')
options = ap.parse_args()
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
replace(src/'lower_c8_paged_int8_pv.py','band_keys=1024, band_round=1023','band_keys=128, band_round=127')
replace(src/'c8_paged_int8_pv_layout.h','BandKeys = 1024','BandKeys = 128')
replace(src/'c8_band_pv_cube.cce','kKeys = 256','kKeys = 128')
replace(src/'c8_band_pv_cube.cce','pair / 2 * kHeads','pair / 4 * kHeads')
replace(src/'c8_band_pv_cube.cce','pair % 2 * kKeys','pair % 4 * kKeys')
# Keep QK's signed 1/1024 Fixpipe. Only the PV output uses a 1/128 conversion.
replace(src/'c8_paged_int8_pv_cube.cce','set_quant_pre(FixScale);','set_quant_pre(0x3c000000ULL);')
replace(src/'c8_stream_pv_pack.cce','DynamicScale = Keys == 1024','DynamicScale = Keys == 128')
vector = src/'c8_paged_int8_pv_vector.cce'
replace(vector,'FLAGOS_STREAM_BAND 1024','FLAGOS_STREAM_BAND 128')
replace(vector,'Keys == 1024','Keys == 128')
replace(vector,'band == 24 &&','band == 193 &&')
v = vector.read_text()
# Two eight-way reductions give two values per row at K128.
v = v[:v.index('    vcgadd(sum_pair')] + v[v.index('    auto *even = scratch'):]
v = v.replace('sum_pair = sum_next + Elements / 64','sum_pair = sum_next')
v = v.replace('peak_pair = peak_next + Elements / 64','peak_pair = peak_next')
lo = v.index('    for (int row',v.index('copy_gm_to_ubuf(codes'))
v = v[:lo] + v[v.index('    set_flag(PIPE_MTE2, PIPE_V',lo):]
v = v.replace('    vadd(weights, weights, phases, Elements / FloatLanes, 1, 1, 1, 8, 8, 8);','')
if options.mode != 'rows4':
    replace(src/'c8_stream_pv_pack.cce','constexpr int Rows = 4;', 'constexpr int Rows = 32;')
    v = v.replace('Keys == 128 && Rows == 4','Keys == 128 && Rows == 32')
    v = v.replace('uint32_t{0x55}', 'uint32_t{0x55555555}')
    v = v.replace('uint32_t{0xaa}', 'uint32_t{0xaaaaaaaa}')
    v = v.replace('set_vector_mask(0, 15);','set_vector_mask(0, 0xffffffffULL);',1)
    for which in ('sum_even','peak_even'):
        v = v.replace('*>('+which+'), 1, 8, 1);','*>('+which+'), 1, 8, 4);')
    # PvFloat has 8192 floats. Avoid aliasing the broadcast buffers.
    v=v.replace('auto *peaks = sums + FloatLanes;', 'auto *peaks = sums + 4 * FloatLanes;')
    v=v.replace('auto *constant = peaks + FloatLanes;', 'auto *constant = peaks + 4 * FloatLanes;')
    begin=v.index('    set_vector_mask(0, 0xffffffffULL);\n    vector_dup(constant')
    end=v.index('    pipe_barrier(PIPE_V);\n    set_vector_mask(0, Mask);',begin)
    v=v[:begin]+v[begin:end].replace('0xffffffffULL','Mask').replace(', 1, 1, 1, 8, 0);',', 4, 1, 1, 8, 0);').replace('sums, 1,','sums, 4,').replace('1e-20f, 1,','1e-20f, 4,').replace('127.f), 1,','127.f), 4,').replace('constant, peaks, 1,','constant, peaks, 4,')+v[end:]
if options.mode == 'vector':
    # A row holds one vector of half scores and two vectors of float weights.
    a=v.index('    for (int row',v.index('vconv_s82f16(logits'))
    b=v.index('    pipe_barrier(PIPE_V);',a)
    v=v[:a]+'''    vmul(logits, logits, coefficients + group * (BlockBytes / sizeof(__fp16)),
         Rows, 1, 1, 0, 8, 8, 1);
''' +v[b:]
    a=v.index('    for (int row',v.index('vexp(weights'))
    v=v[:a]+'    if ((band + 1) * Keys > absolute_start + first_row / 2 + 1)\n'+v[a:]
    a=v.index('    for (int row',v.index('statistics = get_sys_cnt()'))
    b=v.index('    pipe_barrier(PIPE_V);',a)
    v=v[:a]+'''    vmul(weights, weights, scales, Rows, 1, 1, 0, 16, 16, 1);
    vmul(weights + FloatLanes, weights + FloatLanes, scales, Rows, 1, 1, 0, 16, 16, 1);
''' +v[b:]
vector.write_text(v)
replace(stage/'c8_paged_int8_pv_runtime.py','BAND = 1024','BAND = 128')
bench = stage/'bench_c8_paged_int8_pv.py'
b = bench.read_text().replace(' + phase).clamp_max',').clamp_max')
b = b.replace('kvhead].float().T / BAND','kvhead].float().T / 1024')
b = b.replace('same_contract=error(samples, expected),','same_contract=error(samples, expected), full_vs_c8=error(result, baseline),')
if options.mode == 'vector':
    b=b.replace('                record["profiles"][name][metric] = row','''                record["profiles"][name][metric] = row
                if metric == "PipeUtilization":
                    def direct():
                        return shared.attend(cache, scales, CONTEXT, outputs[name][0], name)
                    extra, = profile_graph(direct, out.parent / "profiles" / name / "direct", metric)
                    extra["kernels"] = {k:v for k,v in extra["kernels"].items() if 'token_prefill_carried' in k}
                    record["profiles"][name]["direct"] = extra''')
bench.write_text(b)
subprocess.run(['bash',str(src/'run-c8-paged-int8-pv-build.sh'),str(work),str(build)],check=True)
(build/'driver.status').write_text('0\n')
subprocess.run(['bash',str(launcher),str(work)],check=True)
