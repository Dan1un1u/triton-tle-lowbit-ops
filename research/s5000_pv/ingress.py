"""Rebuild the Attention QKV page writer from its immutable source pack.

QK norm, RoPE, paging and the physical token/head contract stay unchanged.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tarfile

SOURCE_HASH="37451b7badf73ff6269b8bda212bddd4b12c7eb2af995b8e2425cba1203247a9"
BUILD_HASH="d65f1d2781ac76626c168e5ea464784710f5f0cfbe606e96459399adcecdc4fd"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def alter(s,mode):
    parts=mode.split('-')
    assert len(parts)==len(set(parts)) and set(parts)<={'plain','lane','split4','split8','split16','split32',
                                                     'const','direct','default','bound','qkv','recip','fast32','noedge','zip','post','peak',
                                                     'sub4','sub8','sub16','sub32','long','maximum'}
    if 'lane' in parts or 'recip' in parts:
        lo=s.index('  const float local_inverse =')
        hi=s.index('  code[',lo)
        inv='__frcp_rn(scale)' if 'recip' in parts else '__fdividef(1.0f,scale)'
        s=s[:lo]+f'  const float inverse = {inv};\n'+s[hi:]
    if 'direct' in parts:
        lo=s.index('  if (!isfinite(inverse))')
        hi=s.index('\n}',lo)
        s=s[:lo]+'  return encode_fp32(__fdiv_rn(value,scale));'+s[hi:]
    if 'const' in parts:
        s=s.replace('  const bool tiled_v = batch >= 1024;', '''  batch=8192;
  input_stride=5120;
  const bool tiled_v = true;''')
    if 'fast32' in parts:
        # Bounded by 8192x5120 inputs and 515 pages in this specialization.
        s=s.replace('int64_t(token) * input_stride','int(token) * 5120')
        s=s.replace('int64_t(row) * input_stride','int(row) * 5120')
    splits=[p for p in parts if p.startswith('split')]
    if splits:
        n,=[int(p[5:]) for p in splits]
        assert n in (4,8,16,32)
        s=s.replace('__global__ void fused_writeback(','''template<int Kind>
__global__ void fused_writeback(''')
        s=s.replace('if (tiled_v && (int)blockIdx.x >= writeback_blocks) {','if constexpr (Kind == 2) {')
        s=s.replace('const int tile = (int)blockIdx.x - writeback_blocks;','const int tile = (int)blockIdx.x;')
        lo=s.index('  const int token =')
        hi=s.index('  const __mt_bfloat16 *__restrict__ data',lo)
        s=s[:lo]+f'''
  constexpr bool is_q=(Kind==0);
  const int token = is_q ? int(blockIdx.x)/{32//n} : int(blockIdx.x);
  const int head = is_q ? (int(blockIdx.x)%{32//n})*{n}+warp : warp;
'''+s[hi:]
        lo=s.index('  fused_writeback<<<')
        hi=s.index('  return static_cast<int>(musaPeekAtLastError()',lo)
        arg=s[s.index('>>>(',lo)+3:hi]
        launch=f"""  if(batch!=8192 || input_stride!=5120) return 1001;
  fused_writeback<0><<<batch*{32//n},{n*32},0,stream>>>"""+arg+"""
  fused_writeback<1><<<batch,128,0,stream>>>"""+arg+"""
  fused_writeback<2><<<v_blocks,256,0,stream>>>"""+arg
        s=s[:lo]+launch+s[hi:]
    if 'noedge' in parts:
        # The ordinary branch already divides by max(abs(x))/127. Finite
        # normal scales imply the result rounds into [-127,127]. The rare
        # nonfinite reciprocal still uses the original saturated quotient.
        s=s.replace("return encode_fp32(__fmaf_rn(residual,inverse,quotient));",
                    "return int8_t(__float_as_int(__fadd_rn(__fmaf_rn(residual,inverse,quotient),12582912.0f)));")
    if 'peak' in parts:
        lo=s.index('  for (int delta=16;')
        hi=s.index('  const float scale = max_value',lo)
        s=s[:lo]+'''  for (int delta=16; delta>0; delta>>=1)
    max_value=__uint_as_float(max(__float_as_uint(max_value),
                      __shfl_xor_sync(0xffffffffu,__float_as_uint(max_value),delta)));
'''+s[hi:]
    if 'zip' in parts or 'post' in parts:
        assert splits
        # Every pair (j,j+16) contains dimensions 2*j,2*j+1,2*j+32,
        # 2*j+33, and their +64 mates. Exchange the middle elements across
        # that pair so each lane sees its original tuple in a new lane.
        lo=s.index('  const float data_0 =')
        hi=s.index('  float sum =',lo)
        if 'zip' in parts:
            s=s[:lo]+'''  auto exchange = [&](int d) {
    return __shfl_xor_sync(0xffffffffu,d,16);
  };
  uint32_t px=reinterpret_cast<const uint32_t*>(data+base)[lane];
  uint32_t py=reinterpret_cast<const uint32_t*>(data+base+64)[lane];
  uint32_t rx=exchange(px), ry=exchange(py);
  uint32_t xa=lane<16?px:rx,xb=lane<16?rx:px;
  uint32_t ya=lane<16?py:ry,yb=lane<16?ry:py;
  auto elem=[&](unsigned a){return __uint_as_float(lane<16?a<<16:a&0xffff0000);};
  float data_0=elem(xa), data_1=elem(xb), data_2=elem(ya), data_3=elem(yb);
'''+s[hi:]
            s=s.replace('sum += __shfl_xor_sync(0xffffffff, sum, mask);',
                        'sum += __shfl_xor_sync(0xffffffff, sum, (mask==1?16:mask/2));')
            s=s.replace('  const int rot_offset0 = lane;', '''  const int new_lane = (lane&15)*2+(lane>>4);
  const int rot_offset0 = new_lane;''').replace('rot_offset1 = lane + 32;', 'rot_offset1 = new_lane + 32;')
            s=s.replace('code, scales, lane, 1);','code, scales, new_lane, 1);')
        else:
            # Once the norm sum is complete we can pair adjacent channels
            # instead, without modifying the original sum tree.
            s=s.replace('const float data_', 'float data_')
            s=s.replace('  const int rot_offset0 = lane;', '''  auto swap=[&](float& x,float& y){
    float t=__shfl_xor_sync(0xffffffff,lane<16?y:x,16);
    if(lane<16)y=t;else x=t;
  };
  swap(data_0,data_1); swap(data_2,data_3);
  const int rot_offset0 = lane<16?lane:lane+16;''')
            s=s.replace('const int rot_offset1 = lane + 32;', 'const int rot_offset1 = rot_offset0+16;')
            i=s.index('  code[(lane+0)*stride]')
            j=s.index('  if (lane==0)',i)
            s=s[:i]+'''  if(stride==1){
    code[lane<16?lane:lane+16]=quantized_code(x0,scale,inverse);
    code[lane<16?lane+16:lane+32]=quantized_code(x1,scale,inverse);
    code[lane<16?lane+64:lane+80]=quantized_code(y0,scale,inverse);
    code[lane<16?lane+80:lane+96]=quantized_code(y1,scale,inverse);
  }else{
'''+s[i:j]+'  }\n'+s[j:]
    if set(parts)&{'sub4','sub8','sub16','sub32','long','maximum'}:
        from write35 import apply
        s=apply(s,parts)
    if mode!='plain' and mode!='bound':
        kernels=['fused_writeback<0>','fused_writeback<1>','fused_writeback<2>'] if splits else ['fused_writeback']
        s+='\nextern "C" int resources(int* info){\n'
        for i,k in enumerate(kernels):
            s+='''
  {
    musaFuncAttributes a{};
    if(musaFuncGetAttributes(&a,reinterpret_cast<const void*>(%s)))return 1;
    info[%s]=a.numRegs;info[%s]=a.localSizeBytes;info[%s]=a.sharedSizeBytes;
  }
'''%(k,3*i,3*i+1,3*i+2)
        s+='  return 0;\n}\n'
    return s


def build(dst,mode):
    root=Path(os.environ.get("FLAGOS_S5000_ROOT","/data/flagos-qwen3-s5000"))
    assert re.fullmatch(r"[a-z0-9-]+",mode)
    out=(dst/mode).resolve()
    out.mkdir(parents=True)
    pkg=root/"baselines/qwen3-30b-s5000-20261206/native-packs/burst-score-and-key-layout-repro.tar.gz"
    with tarfile.open(pkg) as pack:
        code=pack.extractfile("key/producer/tiled/writeback.mu").read()
        script=pack.extractfile("key/producer/tiled/build.sh").read()
    assert digest(code)==SOURCE_HASH and digest(script)==BUILD_HASH
    source=alter(code.decode(),mode)
    (out/"writeback.mu").write_text(source)
    s=script.decode()
    args=s[s.index('--offload-arch='):s.index('-DFLAGOS_EXACT_BOUNDARY')].replace('\\\n',' ').split()
    if 'default' in mode.split('-'):
        args=args[:args.index('-mllvm')]+args[args.index('-I/vllm-workspace/vllm_musa/jit_kernel/csrc/norm'):]
    args+=['-DFLAGOS_EXACT_BOUNDARY='+str(int('bound' in mode.split('-'))),'writeback.mu','-o','writer.so','-lmusart']
    image=re.search('image=(sha256:[0-9a-f]{64})',s)[1]
    with (out/'build.log').open('x') as log:
        subprocess.run(['docker','run','--rm','--network','none','--pull=never','-v',f'{out}:/work',
                        '-w','/work','--entrypoint','mcc',image,*args],stdout=log,stderr=subprocess.STDOUT,check=True)
    meta=dict(mode=mode,source=digest(source.encode()),image=image,args=args,writer=digest((out/'writer.so').read_bytes()))
    (out/'build.json').write_text(json.dumps(meta,indent=2))
    print(mode,meta['writer'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dst',type=Path)
    p.add_argument('mode')
    a=p.parse_args()
    build(a.dst,a.mode)
