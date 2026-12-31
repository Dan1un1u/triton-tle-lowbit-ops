"""Read half of the following 32-row tile early, retaining 192 KiB UB bound."""
from pathlib import Path
from argparse import ArgumentParser
import json
from hashlib import sha256

BASE=Path(__file__).with_name("moe_activation.cce")
OPTIONS={ # contiguous half tile, signed conversion, alternate gate/up direction, slot gap
    "gatewin":(0,-1,0,0), "gategap":(0,-1,0,256), "gatepack":(0,1,0,256),
    "upwin":(0,-1,1,256), "uppack":(0,1,1,256),
    "rowwin":(1,-1,0,0), "rowgap":(1,-1,0,256), "rowpack":(1,1,0,256),
}


def source(text):
    block=text[text.index("template<int R,"):text.index("\n};\n}")+3]
    def edit(a,b):
        nonlocal block
        if block.count(a)!=1:
            raise ValueError(a)
        block=block.replace(a,b)
    edit("template<int R,bool Packed,bool Peak16,int Skew=0,int Narrow=-1>\nstruct Band {",
         """template<bool Dense,int Narrow,bool Upper,int Gap>
struct Window {
    static constexpr int R=32,Skew=256,Peak16=true;
    static constexpr bool Packed=Dense;""")
    edit("C=X+F+Skew","C=X+3*(H+Gap)+Skew")
    a=block.index("    [aicore]")
    b=block.index("    [aicore]",a+12)
    block=block[:a]+"""    [aicore] __attribute__((always_inline)) static inline void read(
        __gm__ __fp16* p,int slot,bool head) {
        auto* dst=reinterpret_cast<__ubuf__ __fp16*>(X+slot*(H+Gap));
        if constexpr(Dense) {
            copy_gm_to_ubuf(dst,p+(head?0:E),0,1,H/32,0,0);
        } else {
            int begin=(head==Upper)?W:0;
            copy_gm_to_ubuf(dst,p+begin,0,R,W/16,W/16,0);
        }
    }

"""+block[b:]
    edit("        auto *slot=reinterpret_cast<__ubuf__ __fp16 *>(X);",
         "        auto *shared=reinterpret_cast<__ubuf__ __fp16 *>(X+2*(H+Gap));")
    edit("        prefetch(input+row*(2*W),xs+row);","""        int index=0;
        read(input+row*2*W,0,true);
        read(input+row*2*W,2,false);
        copy_gm_to_ubuf(xs_buf,xs+row,0,1,R/8,0,0);
        set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);""")
    a=block.index("            if constexpr(Packed)")
    b=block.index("            set_vector_mask(0,Live);",a)
    block=block[:a]+"""            // The independent head slot was consumed in the previous
            // iteration before the shared half was overwritten.
            if(next) read(input+(row+Step)*2*W,1-index,true);
            auto* head=reinterpret_cast<__ubuf__ __fp16*>(X+index*(H+Gap));
            if constexpr(Packed) {
#pragma unroll
                for(int i=0;i<W;i+=Lanes){
                    vconv_f162f32(gate+i,head+i,R/2,1,1,Stride,Stride);
                    vconv_f162f32(up+i,head+W+i,R/2,1,1,Stride,Stride);
                    vconv_f162f32(gate+E/2+i,shared+i,R/2,1,1,Stride,Stride);
                    vconv_f162f32(up+E/2+i,shared+W+i,R/2,1,1,Stride,Stride);
                }
            } else {
                vconv_f162f32(gate,Upper?shared:head,V,1,1,8,4);
                vconv_f162f32(up,Upper?head:shared,V,1,1,8,4);
            }
"""+block[b:]
    edit("                prefetch(input+(row+Step)*2*W,xs+row+Step);","""                read(input+(row+Step)*2*W,2,false);
                copy_gm_to_ubuf(xs_buf,xs+row+Step,0,1,R/8,0,0);
                set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
                index=1-index;""")
    suffix=text[text.index("#define ACT("):text.index("ACT(moe_swiglu_dense32")]
    suffix=suffix.replace("#define ACT(name,rows,dense,peak,skew,narrow)","#define WINDOW(name,dense,narrow,upper,gap)")
    suffix=suffix.replace("Band<rows,dense,peak,skew,narrow>","Window<dense,narrow,upper,gap>")
    calls="\n".join("WINDOW(moe_swiglu_"+k+","+",".join(map(str,v))+")" for k,v in OPTIONS.items())
    return text+"\nnamespace {\n"+block+"\n}\n"+suffix+calls+"\n"


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    text=BASE.read_text()
    src=source(text)
    args.out.mkdir()
    (args.out/BASE.name).write_bytes(src.encode())
    (args.out/"windows.json").write_text(json.dumps(dict(
        source=sha256(text.encode()).hexdigest(),output=sha256(src.encode()).hexdigest(),
        options=OPTIONS),indent=2)+"\n")
    print(*OPTIONS)
