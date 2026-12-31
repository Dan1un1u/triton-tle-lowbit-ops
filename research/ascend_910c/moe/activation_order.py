"""Untimed generator for exact 32-row activation scheduling probes."""
import json
from hashlib import sha256
from argparse import ArgumentParser
from pathlib import Path

from activation_window import BASE, source as make_windows

# Shared half slots keep the live set under 192 KiB. These experiments retain
# the division and both FP16 and signed INT8 rounding points.
OPTIONS = {
    "keepconst": (1, 0, 0, 0),
    "lookscale": (0, 1, 0, 0),
    "lateread": (0, 0, 1, 0),
    "window2": (1, 1, 0, 0),
    "window3": (1, 1, 1, 0),
    "cohort": (1, 1, 0, 1),
    "cohort3": (1, 1, 1, 1),
}


def source(text):
    generated = make_windows(text)
    start = generated.index("template<bool Dense,int Narrow,bool Upper,int Gap>")
    end = generated.index("\n};\n}",start)+3
    block = generated[start:end]

    def change(before,after):
        nonlocal block
        if block.count(before)!=1:
            raise ValueError(before)
        block=block.replace(before,after)

    change("template<bool Dense,int Narrow,bool Upper,int Gap>\nstruct Window {",
           """template<bool Constants,bool Scale,bool Delay,bool Contiguous>
struct Ordered {
    static constexpr bool Dense=false,Upper=false;
    static constexpr int Gap=256,Narrow=1;""")
    change("const int stop=last==128?", "int stop=last==128?")
    change("        if(row>=stop)return;\n        constexpr int Step=Aiv*R;",
           """        if constexpr(Contiguous){
            const int tiles=(stop-start)/R;
            const int core=get_block_idx();
            row=start+R*((tiles*core)/Aiv);
            stop=start+R*((tiles*(core+1))/Aiv);
        }
        if(row>=stop)return;
        constexpr int Step=Contiguous?R:Aiv*R;""")
    init="""            vector_dup(minimum,0x1p-24f,1,1,1,8,0);
            vector_dup(numerator,127.0f,1,1,1,8,0);"""
    change(init,"            if constexpr(!Constants){\n"+init+"\n            }")
    change("        bool written=false;", """        if constexpr(Constants){
            set_vector_mask(0,Live);
"""+init+"""
            pipe_barrier(PIPE_V);
        }
        bool written=false;""")
    change("            if(next) read(input+(row+Step)*2*W,1-index,true);",
           """            if(next){
                read(input+(row+Step)*2*W,1-index,true);
                if constexpr(Scale)
                    copy_gm_to_ubuf(xs_buf+(1-index)*R,xs+row+Step,0,1,R/8,0,0);
            }
            auto *live_xs=xs_buf+(Scale?index*R:0);""")
    change("vmuls(xs_buf,xs_buf,-gain", "vmuls(live_xs,live_xs,-gain")
    change("reinterpret_cast<__ubuf__ uint32_t *>(xs_buf),1,8,R/8);",
           "reinterpret_cast<__ubuf__ uint32_t *>(live_xs),1,8,R/8);")
    change("copy_gm_to_ubuf(xs_buf,xs+row+Step,0,1,R/8,0,0);",
           "if constexpr(!Scale) copy_gm_to_ubuf(xs_buf,xs+row+Step,0,1,R/8,0,0);")
    convert="vconv_f162f32(gate,half,V,1,1,8,4);"
    change(convert,"if constexpr(!Delay) "+convert)
    change("                vcgmax(red16,scratch,R,1,1,24);",
           """                vcgmax(red16,scratch,R,1,1,24);
                if constexpr(Delay) {
                    set_vector_mask(0,Full);
                    """+convert+"""
                }""")
    macro=generated[generated.index("#define WINDOW("):generated.index("WINDOW(moe_swiglu_gatewin")]
    macro=macro.replace("WINDOW(name,dense,narrow,upper,gap)","ORDER(name,keep,scale,delay,cohort)")
    macro=macro.replace("Window<dense,narrow,upper,gap>","Ordered<keep,scale,delay,cohort>")
    calls="\n".join("ORDER(moe_swiglu_"+k+","+",".join(map(str,v))+")" for k,v in OPTIONS.items())
    return generated+"\nnamespace {\n"+block+"\n}\n"+macro+calls+"\n"


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    text=BASE.read_text()
    result=source(text)
    args.out.mkdir()
    (args.out/BASE.name).write_bytes(result.encode())
    (args.out/"order.json").write_text(json.dumps(dict(
        source=sha256(text.encode()).hexdigest(),output=sha256(result.encode()).hexdigest(),
        options=OPTIONS),indent=2)+"\n")
    print(*OPTIONS)
