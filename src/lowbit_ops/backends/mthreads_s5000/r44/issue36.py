"""Alternate instruction issue orders in the MP31 FP8 history loop.

Raw INT8 dots, INT32 conversion, FP32 K scale, query scale, shifted exponent,
FP32 online accumulation and E4M3 encoding are always present. A different
lowering of fma or exp2 can change a few last bits. Screen separately.
"""
from generate import replace


def apply(s,sm,flag):
    forms={"alus":"scalar","alug":"group","alut":"tile","alue":"exp",
           "aluh":"half","alub":"back","aluo":"one","aluf":"full"}
    kind=forms[flag]
    a=sm.index("        float4 v4f32_src = make_float4(\n            fmaf(",sm.index("  step_uniform("))
    b=sm.index("        acc_qk_mn(i, j + 0) = v4f32_src.x;",a)
    old=sm[a:b]
    core="""
        using F4=float __attribute__((ext_vector_type(4)));
        F4 input={acc_qk_mn(i,j),acc_qk_mn(i,j+1),acc_qk_mn(i,j+2),acc_qk_mn(i,j+3)};
        F4 value;
        FMA
#endif
        EXP
        float4 v4f32_src=make_float4(value[0],value[1],value[2],value[3]);
"""
    scalar="""MUTE_UNROLL
          for(int z=0;z<4;++z)value[z]=fmaf(input[z],query_scale,-scale_max);"""
    grouped="value=__musa_fma_f_bst4_svs(query_scale,input,-scale_max);"
    if kind in ('one','half','back'):
        expr={'one':'i==0','half':'j==0','back':'j==4'}[kind]
        fma="if("+expr+"){"+grouped+"}else{\n          "+scalar+"\n        }"
    elif kind=='tile':
        fma="""F4 a4={query_scale,query_scale,query_scale,query_scale};
        F4 b4={-scale_max,-scale_max,-scale_max,-scale_max};
        value=__musa_fma_f_bst4_vvv(input,a4,b4);"""
    elif kind in ('scalar','exp'):
        fma=scalar
    else:
        fma=grouped
    exp="""value=__musa_exp2_f_bst4(value);"""
    if kind in ('full','scalar'):
        exp="""MUTE_UNROLL
        for(int z=0;z<4;++z) value[z]=__musa_exp2_f(value[z]);"""
    core=core.replace('FMA',fma).replace('EXP',exp)
    return s,sm[:a]+core+sm[b:]
