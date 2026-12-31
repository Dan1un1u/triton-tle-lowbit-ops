"""Generate the Vector side of the blocked INT8 intermediate from the same math."""
from pathlib import Path
import sys


HERE=Path(__file__).resolve().parent
GROUP=32768
KINDS=("step","shuffle","pairs")


def one(body,old,new):
    if body.count(old)!=1:
        raise ValueError("unexpected SwiGLU template: "+old[:56])
    return body.replace(old,new)


def source(body,group=GROUP):
    if not 128<=group<=32768 or group%128:
        raise ValueError("group size")
    begin=body.index("ACT(moe_swiglu_dense32,")
    body=body[:begin]
    body=one(body,"int Narrow=-1>","int Narrow=-1,int Out=0>")
    body=one(body,"#define ACT(name,rows,dense,peak,skew,narrow)",
             "#define ACT(name,rows,dense,peak,skew,narrow,output)")
    body=one(body,"Band<rows,dense,peak,skew,narrow>","Band<rows,dense,peak,skew,narrow,output>")
    body=one(body,"static constexpr int Stride=W/8;",f"static constexpr int Stride=W/8, Group={group};")
    block=body.index("            if constexpr(Narrow>=0){\n")
    end=body.index("            set_flag(PIPE_V,PIPE_MTE3,EVENT_ID0);",block)
    if "vconv_f162s8r(q,scratch,E/128,1,1,4,8);" not in body[block:end]:
        raise ValueError("conversion contract changed")
    body=body[:block]+"""            static_assert(R==32 && Packed && Peak16 && Skew==256);
            if constexpr(Out==3){
                static_assert(Narrow==1);
#pragma unroll
                for(int j=0;j<W;j+=256){
                    if(j)set_vector_mask(0,Full);
                    vconv_deqs162b8l(q+j*R,rounded+j,R,R,2,1,24);
                    pipe_barrier(PIPE_V);
                    vconv_deqs162b8h(q+j*R,rounded+j+16,R,R,2,1,24);
                }
            }else{
                vconv_s162f16(scratch,rounded,E/128,1,1,8,8);
                pipe_barrier(PIPE_V);
                if constexpr(Out==1){
#pragma unroll
                    for(int j=0;j<W;j+=128)
                        vconv_f162s8r(q+j*R,scratch+j,R,R,1,1,24);
                }else{
                    // U is no longer live. Only q and scale can be read by MTE3.
                    auto *src=reinterpret_cast<__ubuf__ int8_t *>(U);
                    auto *a=reinterpret_cast<__ubuf__ uint16_t *>(src);
                    auto *b=reinterpret_cast<__ubuf__ uint16_t *>(q);
                    vconv_f162s8r(src,scratch,E/128,1,1,4,8);
                    pipe_barrier(PIPE_V);
                    vor(b,a,a,R,R,1,1,1,12,12);
                    set_vector_mask(0,Full);
                    vor(b+128*R,a+128,a+128,R,R,1,1,1,12,12);
                }
            }
"""+body[end:]
    body=one(body,"copy_ubuf_to_gm(codes+row*W,q,0,1,E/32,0,0);",
             """auto *out=codes+(row/Group)*Group*W+(row%Group)*32;
            copy_ubuf_to_gm(out,q,0,W/32,R,0,Group-R);""")
    for i,kind in enumerate(KINDS,1):
        body+=f"ACT(moe_swiglu_{kind},32,true,true,256,{1 if i==3 else -1},{i})\n"
    return body


if __name__=="__main__":
    with Path(sys.argv[1]).open("x",encoding="utf8",newline="\n") as output:
        output.write(source((HERE/"moe_activation.cce").read_text()))
