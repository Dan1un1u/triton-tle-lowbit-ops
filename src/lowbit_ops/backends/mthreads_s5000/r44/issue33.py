"""Independent issue probes under a fixed P packing and 2-CTA schedule."""
from generate import replace


def change(s,sm,flag):
    if flag in ("qi2f","qi2rz","qmag","qcast"):
        base="raw[n]=float(raw_mn(i,j+n));"
        if flag=="qcast":
            i=s.index("          F raw;")
            j=s.index("          F y =",i)
            s=s[:i]+"""          using I = int __attribute__((ext_vector_type(4)));
          I v;
          MUTE_UNROLL
          for(int z=0;z<4;++z)v[z]=raw_mn(i,j+z);
          F raw=__builtin_convertvector(v,F);
"""+s[j:]
        elif flag=="qmag":
            # The extreme dot product is 128*128*128 < 2**22.
            # Adding the signed value to the biased representation of
            # 3*2**22 stays in the consecutive-integer region of float32.
            s=replace(s,base,"raw[n]=__int_as_float(int(raw_mn(i,j+n))+0x4b400000)-12582912.f;")
        else:
            mode="rn" if flag=="qi2f" else "rz"
            s=replace(s,base,"raw[n]=__musa_i2f_"+mode+"(raw_mn(i,j+n));")
    elif flag in ("qscalar","qpair","qauto"):
        body={
          "qscalar":"F y;\n          MUTE_UNROLL\n          for(int z=0;z<4;++z)y[z]=__fmul_rn(raw[z],sc[z]);",
          "qauto":"F y=raw*sc;",
          "qpair":"""using Pair = float __attribute__((ext_vector_type(2)));
          Pair a=__musa_mul_f_bst2_vv(Pair{raw[0],raw[1]},Pair{sc[0],sc[1]});
          Pair b=__musa_mul_f_bst2_vv(Pair{raw[2],raw[3]},Pair{sc[2],sc[3]});
          F y={a[0],a[1],b[0],b[1]};""",
        }[flag]
        s=replace(s,"F y = __musa_mul_f_bst4_vv(raw,sc);",body)
    elif flag in ("qfma2","qfma4","qmad","qfma"):
        i=sm.index("        float4 v4f32_src = make_float4(\n            fmaf(",sm.index("  step_uniform("))
        j=sm.index("#endif",i)
        if flag=="qfma2":
            body="""
        using F2 = float __attribute__((ext_vector_type(2)));
        auto a = __musa_fma_f_bst2_svs(query_scale,F2{acc_qk_mn(i,j),acc_qk_mn(i,j+1)},-scale_max);
        auto b = __musa_fma_f_bst2_svs(query_scale,F2{acc_qk_mn(i,j+2),acc_qk_mn(i,j+3)},-scale_max);
        float4 v4f32_src=make_float4(a[0],a[1],b[0],b[1]);
"""
        elif flag=="qfma4":
            body="""
        using F4 = float __attribute__((ext_vector_type(4)));
        F4 v = {acc_qk_mn(i,j),acc_qk_mn(i,j+1),acc_qk_mn(i,j+2),acc_qk_mn(i,j+3)};
        auto a=__musa_fma_f_bst4_vss(v,query_scale,-scale_max);
        float4 v4f32_src=make_float4(a[0],a[1],a[2],a[3]);
"""
        elif flag=="qmad":
            body=sm[i:j]
            for x in range(4):
                body=replace(body,f"fmaf(acc_qk_mn(i, j + {x}), query_scale, -scale_max)",
                             f"acc_qk_mn(i, j + {x})*query_scale-scale_max")
        else:
            body=sm[i:j].replace("fmaf(","__fmaf_rn(")
        sm=sm[:i]+body+sm[j:]
    else:
        raise ValueError(flag)
    return s,sm
