"""Emit the integer P as width-128 stripes, leaving protected FP16 pages alone."""
from variants import change


def rewrite(source,x,c,key):
    # This experiment is for the long, row-major score epilogue only.
    assert "qfour" not in x
    d=source/"c8_band_pv_cube.cce"
    t=d.read_text()
    c=change(c,"int8_product<true, BandKeys>(probability + step * kKeys,",
               "int8_product<true, PageKeys>(probability + step * kKeys * TileRows,")
    main="copy_gm_to_cbuf_multi_nd2nz_b8(pt, p + i * 128, 0, 8, 16, 128, 16 * LD, LD, 16, 1, 2048);"
    drain="copy_gm_to_cbuf_multi_nd2nz_b8(pl1, prob, 0, 8, 16, 128, 16 * 512, 512, 16, 1, 2048);"
    conv="vconv_f162s8r" if "vconv_f162s8r(codes" in x else "vconv_f162s8f"
    if key=="pnz16":
        code=f"""#pragma unroll
        for(int i=0;i<4;++i){{
            #pragma unroll
            for(int j=0;j<4;++j)
                {conv}(codes+i*8192+j*2048,x+j*8192+i*128,16,16,1,1,32);
        }}"""
        inline="copy_gm_to_cbuf(pt,reinterpret_cast<__gm__ uint64_t *>(p + i * Stripe),0,1,512,0,0,(pad_t)0);"
        end="copy_gm_to_cbuf(pl1,reinterpret_cast<__gm__ uint64_t *>(prob),0,1,512,0,0,(pad_t)0);"
    else:
        code=f"""#pragma unroll
        for(int i=0;i<4;++i)
            {conv}(codes+i*8192,x+i*128,64,1,1,4,32);"""
        inline=main.replace("p + i * 128","p + i * Stripe").replace("LD","128")
        end=drain.replace("512","128")
    store="""copy_ubuf_to_gm(destination+first_row*128,codes,0,4,256,0,256);"""
    if key=="pblock":
        store="""#pragma unroll
        for(int i=0;i<4;++i)
            copy_ubuf_to_gm(destination+first_row*128+i*16384,codes+i*8192,0,1,256,0,0);"""
    x=change(x,f"{conv}(codes, x, 128, 1, 1, 4, 8);",code)
    x=change(x,f"{conv}(codes + 16384, x + 16384, 128, 1, 1, 4, 8);","")
    x=change(x,"copy_ubuf_to_gm(destination + first_row * Keys, codes, 0, 1, 1024, 0, 0);",store)
    c=change(c,main,inline)
    d.write_text(change(t,drain,end))
    return x,c
