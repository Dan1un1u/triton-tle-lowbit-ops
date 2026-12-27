"""Generate experimental *separate* bridge binaries from the selected native source."""
from pathlib import Path
from prefix_flow import once


def generate(original,mode):
    assert mode in ("sparse","first","mapped")
    code=original[:original.index('extern "C" __device__ void decode_pair_fp16_bridge_group8_page')]
    code+=original[original.index('extern "C" __device__ void decode_pair_fp16_bridge_group8_stats'):]
    code=once(code,"void decode_pair_fp16_bridge_group8_stats(","void bridge_live_"+mode+"(")
    if mode=="mapped":
        code=once(code,
            "for (int item = first + core_id(); item < end; item += core_num()) {",
            "for (int t = first + core_id(); t < end; t += core_num()) {\n"
            "        const int item=(t*183)%groups;")
    if mode in ("first","mapped"):
        a="        GM2LM_ASYNC(counts + page * width, visits, sizeof(visits));\n"
        code=once(code,a,"")
        b=code.index("        GM2LM_ASYNC(key_steps + loc, ks, sizeof(ks));")
        c=code.index("        // pair_rows finishes",b)
        code=(code[:b]+a+"        mfence_lm_gm();\n"
                      "        if (visits[0] > 0.f) {\n"+code[b:c]+"        }\n"+code[c:])
    return once(code,"        if (whole_page) {","""        // Every invalid token would have zero coefficient, peak=-65504
        // and zero denominator regardless of unobserved KV slots.
        if (visits[0] == 0.f) {
            static_assert(Heads==8 && PackedStats && PageMajor,"only for one page and eight Q heads");
            const auto z=vfloat2fp16_lh((float32x16_t)0.f,(float32x16_t)0.f);
            for (int j=0;j<Heads*width;j+=32) {
                vstore_lm_float16x32_mz(raw+j,z,-1);
            }
            for (int j=0;j<Heads;++j) {
                stats[2*j]=-65504.f;
                stats[2*j+1]=0.f;
            }
        } else if (whole_page) {""")


def extend(original):
    # Reuse the exact two screen bodies. The common pair_rows() logic, old
    # bridge entry points and physical output indexing must remain untouched.
    assert "void bridge_live_" not in original
    result=original
    for name in ("first","mapped"):
        standalone=generate(original,name)
        standalone=standalone[standalone.index("template <int Heads, bool PageMajor"):]
        assert standalone.count("grouped_bridge")==2
        result+="\n"+standalone.replace("grouped_bridge","counted_group_"+name)
    return result


if __name__=="__main__":
    import sys
    path=Path(sys.argv[1])
    orig=(path/"shared/backends/kunlun_p800/decode_pair_fp16_bridge_variants.xpu").read_text()
    for mode in ("first","sparse","mapped"):
        (path/f"bridge_live_{mode}.xpu").write_text(generate(orig,mode))
