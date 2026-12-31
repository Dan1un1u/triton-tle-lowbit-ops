"""Emit isolated exact reorderings and a separately classified reciprocal probe."""
from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
import json

BASE=Path(__file__).with_name("moe_activation.cce")
CASES={"overlap":(1,256),"stagger":(2,256),"overlap128":(1,128),"stagger384":(2,384),
       "skew192":(0,192),"skew320":(0,320),"skew448":(0,448),"recprobe":(3,256)}


def source(text):
    block=text[text.index("template<int R,"):text.index("\n};\n}")+3]
    block=block.replace("template<int R,bool Packed,bool Peak16,int Skew=0,int Narrow=-1>\nstruct Band {",
                        """template<int Algorithm,int Skew>
struct HalfPipe {
    static constexpr int R=32,Narrow=-1;
    static constexpr bool Packed=true,Peak16=true;""")
    lo=block.index("            vmul(up,gate,up,V")
    hi=block.index("            vconv_f162f32(gate,half,V")
    scalar=block[lo:hi]
    assert scalar.count("vdiv(")==1
    replacement="""            if constexpr(Algorithm==1 || Algorithm==2){
                // Launch the first half of exp independently of the product.
                // The second half divides with different input/output ranges
                // from the concurrent first-half FP16 conversion.
                constexpr int B=E/2, K=V/2, Tail=169984;
                static_assert(Reduce16+R*16<=Tail && Tail+B*4<=192*1024);
                auto* den=reinterpret_cast<__ubuf__ float*>(Tail);
                vexp(den,gate,K,1,1,8,8);
                vmul(up,gate,up,V,1,1,1,8,8,8);
                pipe_barrier(PIPE_V);
                vexp(gate+B,gate+B,K,1,1,8,8);
                vadds(den,den,1.f,K,1,1,8,8);
                pipe_barrier(PIPE_V);
                vdiv(gate,up,den,K,1,1,1,8,8,8);
                vadds(gate+B,gate+B,1.f,K,1,1,8,8);
                pipe_barrier(PIPE_V);
                vdiv(gate+B,up+B,gate+B,K,1,1,1,8,8,8);
                if constexpr(Algorithm==2){
                    vconv_f322f16r(half,gate,K,1,1,4,8);
                    pipe_barrier(PIPE_V);
                    vconv_f322f16r(half+B,gate+B,K,1,1,4,8);
                }else{
                    pipe_barrier(PIPE_V);
                    vconv_f322f16r(half,gate,V,1,1,4,8);
                }
                pipe_barrier(PIPE_V);
            }else{
"""+scalar.replace("vdiv(gate,up,gate,V,1,1,1,8,8,8);","""if constexpr(Algorithm==3){
                vrec(gate,gate,V,1,1,8,8);
                pipe_barrier(PIPE_V);
                vmul(gate,up,gate,V,1,1,1,8,8,8);
            }else{
                vdiv(gate,up,gate,V,1,1,1,8,8,8);
            }""")+"""            }
"""
    block=block[:lo]+replacement+block[hi:]
    suffix=text[text.index("#define ACT("):text.index("ACT(moe_swiglu_dense32")]
    suffix=suffix.replace("#define ACT(name,rows,dense,peak,skew,narrow)","#define SCREEN(name,algo,offset)")
    suffix=suffix.replace("Band<rows,dense,peak,skew,narrow>","HalfPipe<algo,offset>")
    launches="\n".join(f"SCREEN(moe_swiglu_{key},{alg},{align})" for key,(alg,align) in CASES.items())
    return text+"\nnamespace {\n"+block+"\n}\n"+suffix+launches+"\n"


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    text=BASE.read_text()
    src=source(text)
    args.out.mkdir()
    (args.out/BASE.name).write_bytes(src.encode())
    (args.out/"math.json").write_text(json.dumps(dict(
        source=sha256(text.encode()).hexdigest(),generated=sha256(src.encode()).hexdigest(),
        options=CASES),indent=2)+"\n")
    print(*CASES)
