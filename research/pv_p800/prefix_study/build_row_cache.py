"""Generate TLE raw variants inside the isolated lab directory.

Reuse the producer's exact BF16 packing, scale, FP32 reciprocal and RNE.
The GEMM consumer is unchanged. Do not merge this timing with Attention.
"""
from pathlib import Path
import sys
from prefix_flow import once

NAME="projection_quant_vector.xpu"


def reuse(code,alternate=False):
    code=once(code,"unsigned int words[2][panel / 2];","unsigned int words[width / 2];")
    code=once(code,"unsigned int packed[panel / 4];",
              "unsigned int packed[2][panel / 4];")
    code=once(code,"    for (int lane",'''    static_assert(width==4096 && width%panel==0 && panel%64==0,"vector row");
    static_assert(sizeof(words)+sizeof(packed)+64+4 <= 10240,"local row");
    for (int lane''')
    # Finish the preceding row's stores before changing the local scale.
    start=code.index("        GM2LM_ASYNC(input, words[0]")
    end=code.index("        const float peak",start)
    code=code[:start]+'''        GM2LM_ASYNC(input, words, width * 2);
        mfence_lm_gm();
        for (int j = 0; j < width / 2; j += 16) {
            const auto x = vload_lm_uint32x16_mz(words + j, -1);
            const auto a = __builtin_bit_cast(int32x16_t, x & 0x7fffu);
            const auto b = __builtin_bit_cast(int32x16_t, (x >> 16) & 0x7fffu);
            peak_by_lane = vvmax_int32x16(peak_by_lane, vvmax_int32x16(a, b));
        }
'''+code[end:]
    start=code.index("        GM2LM_ASYNC(input, words[0]")
    end=code.index("            for (int j = 0; j < panel / 2;",start)
    code=code[:start]+'''        for (int start = 0; start < width; start += panel) {
            const int bank = (start / panel) & 1;
            auto *buffer = words + start / 2;
'''+code[end:]
    code=once(code,"packed + j","packed[bank] + j")
    code=once(code,'''            mfence_lm();
            LM2GM_ASYNC(packed, output + start, panel);
            mfence_lm_gm();
        }''','''            mfence_lm_gm();
            LM2GM_ASYNC(packed[bank], output + start, panel);
        }
        mfence_lm_gm();''')
    if alternate:
        head=code.index("            for (int j = 0; j < panel / 2;")
        tail=code.index("            mfence_lm_gm();",head)
        code=code[:head]+'''            for (int j = 0; j < panel / 4; j += 16) {
                const auto e = vgather_lm_uint32x16_mz(buffer + 2*j, pair_offsets, -1);
                const auto o = vgather_lm_uint32x16_mz(buffer + 2*j + 1, pair_offsets, -1);
                const auto a = __builtin_bit_cast(float32x16_t, e << 16);
                const auto b = __builtin_bit_cast(float32x16_t, e & 0xffff0000u);
                const auto c = __builtin_bit_cast(float32x16_t, o << 16);
                const auto d = __builtin_bit_cast(float32x16_t, o & 0xffff0000u);
                const auto x = int8_code(a * inverse) | (int8_code(b * inverse) << 8);
                const auto y = int8_code(c * inverse) | (int8_code(d * inverse) << 8);
                vstore_lm_uint32x16_mz(packed[bank] + j, x | (y << 16), -1);
            }
'''+code[tail:]
    assert code.count("GM2LM_ASYNC(")==1
    assert code.count("LM2GM_ASYNC(")==2
    # Only replace the exact reciprocal entry. Keep the division entry intact.
    entry=code.index('extern "C" __device__ void encode_o_vector_div')
    out=code.index('extern "C" __device__ void encode_o_vector_inv')
    first=code[:entry].replace("encode_bf16(","encode_bf16_cached(")
    suffix=code[out:].replace("encode_bf16<false>","encode_bf16_cached<false>")
    return first+suffix


def generate(folder):
    source=(folder/"shared/backends/kunlun_p800"/NAME).read_text()
    for key in ("local","interleaved"):
        code=reuse(source,key=="interleaved")
        name="row_"+key
        (folder/(name+".xpu")).write_text(once(code,"encode_o_vector_inv(",name+"("))


if __name__=="__main__":
    generate(Path(sys.argv[1]))
