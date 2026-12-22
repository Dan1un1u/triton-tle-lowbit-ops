"""Change only the narrow QK handoff. Linearize while converting S8 to FP16."""


def rewrite(x,c,mode):
    assert "#define PV8_WIDE_QK" not in c
    t = 128 if mode in ("qpack","qfour") else 256
    n = 512//t
    def offset(i):
        if t==128:
            return i+' * 16384'
        return f'(({i}/2)*32768+({i}%2)*128)'
    for a,b in [
        ("qk_page(score + page * PageKeys,",f"qk_page(score + {offset('page')},"),
        ("PageKeys, TileRows, BandKeys, TileRows,", f"PageKeys, TileRows, {t}, TileRows,"),
        ("score + i * 128, z, 0, 128, 128, LD, 128,", f"score + {offset('i')}, z, 0, 128, 128, {t}, 128,"),
    ]:
        assert c.count(a)==1
        c=c.replace(a,b)
    # Each AIV owns half of the 128 rows from every stripe.
    a = x.index("    copy_gm_to_ubuf(scratch<int8_t>(InputU8) + 0 * Elements")
    b = x.index("#endif",a)
    if mode=="qfour":
        load="""#pragma unroll
    for (int i=0;i<4;++i)
        copy_gm_to_ubuf(scratch<int8_t>(InputU8)+i*8192,storage+sub*8192+i*16384,0,1,256,0,0);
"""
    else:
        load=f"""    copy_gm_to_ubuf(scratch<int8_t>(InputU8),storage+sub*{64*t},0,{n},{2*t},{2*t},0);
"""
    x=x[:a]+load+x[b:]
    a=x.index("    vconv_s82f16(x, codes, 128,")
    b=x.index("    if ((band + 1)",a)
    assert x[a:b].count("vconv_s82f16")==2
    lines=[]
    for i in range(n):
        for j in range(t//128):
            lines.append(f"    vconv_s82f16(x + {i*t+j*128}, codes + {i*t*64+j*128}, 64, 1, 1, 32, {t//32});")
    return x[:a]+"\n".join(lines)+"\n"+x[b:],c
