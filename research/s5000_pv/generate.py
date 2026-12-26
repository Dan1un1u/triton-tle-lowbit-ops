"""Generate experiments from an untouched S5000 cached-anchor source pack.

The user supplies the pack through the handoff prepare/build entrypoints.
The "probe" kernels intentionally do not implement a deployable V format.
"""
import argparse
import hashlib
import json
from pathlib import Path


def replace(s, old, new, count=1):
    if s.count(old) != count:
        raise ValueError(f"Unexpected cached-anchor source: {old!r} occurs {s.count(old)} times")
    return s.replace(old, new)


def substitute(s, start, stop, body):
    a = s.index(start)
    b = s.index(stop, a)
    return s[:a] + body + s[b:]


def int8(s, mu, mode):
    s = replace(s, "using Element = Element_;", "using Element = int8_t;")
    s = replace(s, "    ElementAccumulator,\n    TileShapePDV,", "    int32_t,\n    TileShapePDV,")
    s = replace(s, "FragmentSize = 128 /", "FragmentSize = 64 /")
    s = replace(s, "using FragmentType = mute::uint_bit_t<128>", "using FragmentType = mute::uint_bit_t<64>")
    mu = replace(mu, "const F16* v,", "const int8_t* v,")
    s = replace(s, "pv_rows(r,j) *= correction(r);",
                "pv_rows(r,j) = __float2int_rn(float(pv_rows(r,j)) * correction(r));")
    s = replace(s, "ptr[i * Lanes] = acc_pv(i);", "ptr[i * Lanes] = float(acc_pv(i)) * (1.f / 127.f);")
    if mode == "cast":
        s = replace(s, "      auto source = thr_copy_r2s.retile_S(accum_qk);", """
      MUTE_UNROLL
      for (int i = 0; i < size(accum_qk); i++) accum_qk(i) *= 127.f;
      auto source = thr_copy_r2s.retile_S(accum_qk);""")
    else:
        pack = {
            "u8": "int8_t(__musa_f2uc_rn_sat(src[j] * 127.f))",
            "magic": "uint8_t(__float_as_uint(fmaf(src[j],127.f,12582912.f)))",
            "rne": "int8_t(__float2int_rn(src[j] * 127.f))",
            "nopack": "uint8_t(__float_as_uint(src[j]))",
        }[mode]
        s = substitute(s, "      mutlass::NumericArrayConverter<", "      __syncwarp();", """
      MUTE_UNROLL
      for (int i = 0; i < size(source_fragments); ++i) {
        auto src = source_fragments(i);
        mutlass::Array<int8_t, FragmentSize> frag;
        MUTE_UNROLL
        for (int j = 0; j < FragmentSize; ++j) frag[j] = """ + pack + """;
        UniversalCopy<FragmentType>::copy(
            reinterpret_cast<FragmentType const&>(frag),
            reinterpret_cast<FragmentType&>(target_fragments(i)));
      }
""")
    return s, mu


def generate(work, name):
    H = work / "mixed_mainloop.hpp"
    U = work / "w8a8.mu"
    S = work / "fmha_collective_softmax.hpp"
    if hashlib.sha256(H.read_bytes()).hexdigest() != "2205ec98b2999acc8a1485bf35bffde3a836e87b526e3d647489a6b92bd2ee40":
        raise ValueError("Expected newly extracted header")
    s, mu, sm = (x.read_text() for x in (H, U, S))
    sm = replace(sm, '#include "fmha_common.hpp"', '#include "collective/fmha_common.hpp"')
    # Use an explicit copy of the header matching the frozen vendor manifest.
    s = replace(s, '#include "collective/fmha_collective_softmax.hpp"', '#include "fmha_collective_softmax.hpp"')
    kind, *flags = name.split("-")
    if kind in ("u8", "magic", "cast", "rne", "nopack"):
        s, mu = int8(s, mu, kind)
    elif kind in ("e4", "e5"):
        dtype = "mutlass::float_e4m3_t" if kind == "e4" else "mutlass::float_e5m2_t"
        s = '#include <mutlass/float8.h>\n' + s
        s = replace(s, "using Element = Element_;", f"using Element = {dtype};")
        mu = replace(mu, "const F16* v,", f"const {dtype}* v,")
        s = replace(s, "FragmentSize = 128 /", "FragmentSize = 64 /")
        s = replace(s, "using FragmentType = mute::uint_bit_t<128>", "using FragmentType = mute::uint_bit_t<64>")
        s = replace(s, "      auto source = thr_copy_r2s.retile_S(accum_qk);", """
      MUTE_UNROLL
      for (int i = 0; i < size(accum_qk); i++) accum_qk(i) *= 256.f;
      auto source = thr_copy_r2s.retile_S(accum_qk);""")
        s = replace(s, "ptr[i * Lanes] = acc_pv(i);", "ptr[i * Lanes] = acc_pv(i) * (1.f/256.f);")
    elif kind != "fp":
        raise ValueError(kind)
    for flag in flags:
        if flag == "vec":
            # mcc exposes a four-wide fused broadcast for (q_scale * score - max).
            a = sm.index("        float4 v4f32_src = make_float4(\n            fmaf(",
                         sm.index("  step_uniform("))
            b = sm.index("#endif", a)
            sm = sm[:a] + """
        using F4 = float __attribute__((ext_vector_type(4)));
        F4 x = {acc_qk_mn(i,j), acc_qk_mn(i,j+1), acc_qk_mn(i,j+2), acc_qk_mn(i,j+3)};
        auto a4 = __musa_fma_f_bst4_svs(query_scale, x, -scale_max);
        float4 v4f32_src = make_float4(a4[0], a4[1], a4[2], a4[3]);
""" + sm[b:]
        elif flag == "burst":
            assert kind in ("e4", "e5")
            s = substitute(s, "      mutlass::NumericArrayConverter<", "      __syncwarp();", """
      MUTE_UNROLL
      for (int i = 0; i < size(source_fragments); ++i) {
        using F4 = float __attribute__((ext_vector_type(4)));
        auto src = source_fragments(i);
        uint64_t frag;
        MUTE_UNROLL
        for (int j = 0; j < 2; ++j) {
          F4 x = {src[4*j], src[4*j+1], src[4*j+2], src[4*j+3]};
          auto bits = __musa_f2""" + ("e4m3" if kind == "e4" else "e5m2") + """_rn_bst4(x);
          reinterpret_cast<uint32_t*>(&frag)[j] = reinterpret_cast<uint32_t&>(bits);
        }
        UniversalCopy<FragmentType>::copy(frag,
            reinterpret_cast<FragmentType&>(target_fragments(i)));
      }
""")
        elif flag == "eanchor":
            assert kind in ("e4", "e5")
            s = replace(s, "accum_qk(i) *= 256.f;", "accum_qk(i) *= 1.f;")
            s = replace(s, " = sum(i);", " = sum(i) * (1.f / 256.f);")
            sm = replace(sm, "scaled_anchor(i) = local_max * query_scales(i);",
                         "scaled_anchor(i) = fmaf(local_max, query_scales(i), -8.f);")
        elif flag == "early":
            s = "#undef FLAGOS_KEEP_K_UNTIL_P_WRITTEN\n#define FLAGOS_KEEP_K_UNTIL_SCORES_READY 1\n" + s
        elif flag == "nosync":
            s = replace(s, "      __syncwarp();\n      if constexpr (PublishesProbability)", "      if constexpr (PublishesProbability)")
        elif flag == "longfirst":
            s = "#undef FLAGOS_TILE_ORDER\n#define FLAGOS_TILE_ORDER 3\n" + s
        elif flag == "two":
            s = "#define FLAGOS_ENFORCE_TWO_CTA 1\n" + s
        elif flag == "valid":
            s = "#define FLAGOS_SCALE_BROADCAST 1\n" + s
        elif flag == "k3":
            mu = "#undef FLAGOS_KEY_STAGES\n#define FLAGOS_KEY_STAGES 3\n" + mu
        elif flag in ("clock", "jointclock"):
            from instrument import inject
            s = inject(s, joint=flag == "jointclock")
        elif flag == "anchor":
            assert kind in ("u8", "cast", "rne", "magic")
            s = s.replace("src[j] * 127.f", "src[j]").replace("src[j],127.f,", "src[j],1.f,")
            s = s.replace("accum_qk(i) *= 127.f;", "accum_qk(i) *= 1.f;")
            s = replace(s, " = sum(i);", " = sum(i) * (1.f / 127.f);")
            sm = replace(sm, "scaled_anchor(i) = local_max * query_scales(i);",
                         "scaled_anchor(i) = fmaf(local_max, query_scales(i), -6.988684686772166f);")
        elif flag == "nocorr":
            s = replace(s, "      rebase_numerator(correction);\n      convert_and_sts(scores);", "      convert_and_sts(scores);")
        elif flag == "serial":
            s = "#define FLAGOS_DRAIN_QK_BEFORE_PV 1\n" + s
        elif flag == "dense":
            s = replace(s, "      if (page_valid) {", "      if (true) {")
        elif flag.startswith("s") and flag[1:].isdigit():
            squads = int(flag[1:])
            assert squads in (1, 2, 3, 5)
            mu = "#undef FLAGOS_SQUADS\n#define FLAGOS_SQUADS %s\n" % squads + mu
        elif flag.startswith("v") and flag[1:].isdigit():
            mu = "#undef FLAGOS_VALUE_STAGES\n#define FLAGOS_VALUE_STAGES %d\n" % int(flag[1:]) + mu
        else:
            raise ValueError(flag)
    for f, body in ((H, s), (U, mu), (S, sm)):
        f.write_text(body)
    (work / "recipe.json").write_text(json.dumps(dict(variant=name, diagnostic=True)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("variant")
    args = p.parse_args()
    generate(args.work, args.variant)
