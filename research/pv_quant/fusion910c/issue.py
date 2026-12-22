"""Target the AIV side after QK is no longer limited by strided Fixpipe stores."""
from variants import change


def apply(x,key):
    if key=="inverse":
        start=x.index("    vdiv(acc, acc, mass,")
        stop=x.index("    auto *bf16 =",start)
        return x[:start]+"""    vrec(mass,mass,8,1,1,8,8);
    pipe_barrier(PIPE_V);
"""+x[start:stop].replace("vdiv(","vmul(")+x[stop:]
    if key in ("merge64","merge32","merge8","flip","flip8","tight"):
        start=x.index("        vmla(acc, part32, pc,")
        stop=x.index("        pipe_barrier(PIPE_V);",start)
        portion=x[start:stop]
        assert portion.count("vmla(")==2
        lines=[]
        pair=key!="tight"
        stride=2 if pair else 1
        step={"flip":64,"flip8":8,"tight":64}.get(key)
        if step is None:
            step=int(key[5:])
        for r in range(0,64,step):
            for half in (0,8 if pair else 64):
                pos=r*128+half
                if key.startswith("flip"):
                    args=f"pc+{r*8}, part32+{pos}, {step}, {stride}, 0, {stride}, 16, 1, 16"
                else:
                    args=f"part32+{pos}, pc+{r*8}, {step}, {stride}, {stride}, 0, 16, 16, 1"
                lines.append(f"        vmla(acc+{pos}, {args});")
        return x[:start]+"\n".join(lines)+"\n"+x[stop:]
    if key=="cross":
        # A + C and B + D instead of A + B and C + D. Still sum in FP16.
        x=change(x,"vadd(a, x, x + 128, 64,","vadd(a, x, x + 256, 64,")
        return change(x,"vadd(b, x + 256, x + 384, 64,","vadd(b, x + 128, x + 384, 64,")
    if key=="fold":
        start=x.index("        vadd(a, x, x + 128, 64,")
        end=x.index("        tick(8);",start)
        # Translate the reduction axis only. Keep the exact sum order.
        return x[:start]+"""        vadd(a, x, x+128, 64, 1,1,1,8,32,32);
        vadd(b, x+256, x+384, 64, 1,1,1,8,32,32);
        pipe_barrier(PIPE_V);
        vadd(b, a, b, 64, 1,1,1,8,8,8);
"""+x[end:].replace("vcadd(rs, a, 64, 1, 1, 8, 0);","vcadd(rs, b, 64, 1, 1, 8, 0);",1)
    assert key in ("push","push2")
    # P is no longer used by the matrix reader once MTE3 has been scheduled.
    # Consume scores in place for the denominator, never modify a protected
    # page while its FP16 DMA is still reading it.
    start=x.index("    tick(7);")
    end=x.index("    tick(11);",start)
    assert x[start:end].count("vconv_f162s8r(")==2
    x=change(x,"    if (edge)\n        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);","")
    new="""    tick(7);
    if (!edge) {
        codes = scratch<int8_t>(PvHalf);
        vconv_f162s8r(codes, x, 128, 1, 1, 4, 8);
        vconv_f162s8r(codes + 16384, x + 16384, 128, 1, 1, 4, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(destination+first_row*Keys,codes,0,1,1024,0,0);
        pipe_barrier(PIPE_V);
    } else {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
    }
    vadd(x,x,x+128,64,1,1,1,32,32,32);
    vadd(x+256,x+256,x+384,64,1,1,1,32,32,32);
    pipe_barrier(PIPE_V);
    vadd(x,x,x+256,64,1,1,1,32,32,32);
    pipe_barrier(PIPE_V);
    vcadd(rs,x,64,1,1,32,0);
"""
    if key=="push2":
        # Splitting a single repeat carries the same arithmetic and layout.
        new=new.replace("vadd(x,x,x+256,64,1,1,1,32,32,32);",
                        """vadd(x,x,x+256,32,1,1,1,32,32,32);
    vadd(x+16384,x+16384,x+16640,32,1,1,1,32,32,32);""")
    return x[:start]+new+x[end:]
