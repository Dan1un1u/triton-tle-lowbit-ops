"""Generate opt-in SwiGLU tile experiments from the immutable arithmetic body."""
import argparse
from pathlib import Path
from hashlib import sha256
import json

BASE=Path(__file__).with_name("moe_activation.cce")
# tile size, two independent input buffers, reuse FP32 Gate as output codes,
# assign contiguous groups to a worker instead of striping, explicit UB offset.
CASES={
    "one24":(24,0,0,0,256),
    "two16":(16,1,0,0,256),
    "two24":(24,1,0,0,256),
    "tight24":(24,1,0,0,0),
    "one40":(40,0,1,0,256),
    "dense40x":(40,0,1,0,0),
    "range32":(32,0,0,1,256),
    "range24":(24,1,0,1,256),
    "plain32":(32,0,0,0,256),
}


def source(text):
    # Leave the original choices untouched in the same benchmark binary.
    block=text[text.index("template<int R,"):text.index("\n};\n}")+3]
    def edit(a,b):
        nonlocal block
        if block.count(a)!=1:
            raise ValueError(a)
        block=block.replace(a,b)
    block=block[block.index("struct Band"):]
    edit("struct Band {\n    static_assert(R==16 || R==32);","""template<int R,bool Two,bool Alias,bool Range,int Skew>
struct Tile {
    static_assert(R%8==0 && R<=40);
    static constexpr bool Packed=true, Peak16=true;
    static constexpr int Narrow=-1;""")
    edit("C=X+F+Skew, S=C+E+Skew;",
         "End=X+F*(Two?2:1)+Skew, C=Alias?0:End, S=End+(Alias?0:E)+Skew;")
    at=block.index("__gm__ __fp16 *data")
    stop=block.index("    [aicore]",at)
    block=block[:at]+"""__gm__ __fp16 *data,__gm__ float *act_scale,int rows,int which) {
        auto* slot=reinterpret_cast<__ubuf__ __fp16 *>(X)+which*2*E;
        auto* xs=reinterpret_cast<__ubuf__ float *>(T)+which*R;
        copy_gm_to_ubuf(xs,act_scale,0,1,rows/8,0,0);
        copy_gm_to_ubuf(slot,data,0,1,rows*W/8,0,0);
        set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
    }

"""+block[stop:]
    edit("""        const int stop=last==128?tokens:int(ends[last-1])/R*R;
        int row=start+get_block_idx()*R;
        if(row>=stop)return;
        constexpr int Step=Aiv*R;""","""        const int limit=last==128?tokens:int(ends[last-1])/R*R;
        int lane=get_block_idx();
        int num=(limit-start+R-1)/R;
        int before=lane*(num/Aiv)+(lane<num%Aiv?lane:num%Aiv);
        int count=num/Aiv+(lane<num%Aiv);
        int row=start+(Range?before:lane)*R;
        int end=row+count*R;
        int stop=Range && end<limit ? end:limit;
        if(row>=stop)return;
        constexpr int Step=(Range?1:Aiv)*R;""")
    edit("        auto *slot=reinterpret_cast<__ubuf__ __fp16 *>(X);","")
    edit("        auto *xs_buf=reinterpret_cast<__ubuf__ float *>(T);","")
    edit("        prefetch(input+row*(2*W),xs+row);","""        int which=0;
        int live=stop-row<R?stop-row:R;
        prefetch(input+row*(2*W),xs+row,live,0);
        set_vector_mask(0,Live);
        vector_dup(minimum,0x1p-24f,1,1,1,8,0);
        vector_dup(numerator,127.0f,1,1,1,8,0);""")
    edit("            const bool next=row+Step<stop;","""            const bool next=row+Step<stop;
            int take=stop-row-Step<R?stop-row-Step:R;
            auto *slot=reinterpret_cast<__ubuf__ __fp16 *>(X)+which*2*E;
            auto *xs_buf=reinterpret_cast<__ubuf__ float *>(T)+which*R;
            if constexpr(Alias) if(written)wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID1);""")
    edit("            wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);","""            wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
            if constexpr(Two) {
                if(next){
                    if(written) wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID2);
                    prefetch(input+(row+Step)*2*W,xs+row+Step,take,1-which);
                }
            }""")
    edit("""            if(next){
                set_flag(PIPE_V,PIPE_MTE2,EVENT_ID2);
                wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID2);
                prefetch(input+(row+Step)*2*W,xs+row+Step);
            }""","""            if constexpr(Two){
                if(row+2*Step<stop)set_flag(PIPE_V,PIPE_MTE2,EVENT_ID2);
            }else if(next){
                set_flag(PIPE_V,PIPE_MTE2,EVENT_ID2);
                wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID2);
                prefetch(input+(row+Step)*2*W,xs+row+Step,take,0);
            }""")
    edit("            if(written)wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID1);\n            vmuls",
         "            if constexpr(!Alias) if(written)wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID1);\n            vmuls")
    edit("""            vector_dup(minimum,0x1p-24f,1,1,1,8,0);
            vector_dup(numerator,127.0f,1,1,1,8,0);""","")
    edit("row*W,q,0,1,E/32,0,0","row*W,q,0,1,live*W/32,0,0")
    edit("row,scale,0,1,R/8,0,0","row,scale,0,1,live/8,0,0")
    edit("            written=true;","""            written=true;
            if constexpr(Two) which=1-which;
            live=take;""")
    prefix=text.index("#define ACT(")
    suffix=text[prefix:text.index("ACT(moe_swiglu_dense32")]
    suffix=suffix.replace("#define ACT(name,rows,dense,peak,skew,narrow)",
                          "#define TILE(name,rows,dense,peak,skew,narrow)")
    suffix=suffix.replace("Band<rows,dense,peak,skew,narrow>","Tile<rows,dense,peak,skew,narrow>")
    launches="\n".join("TILE(moe_swiglu_"+key+","+",".join(map(str,params))+")"
                         for key,params in CASES.items())
    return text+"\nnamespace {\n"+block+"\n}\n"+suffix+launches+"\n"


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    text=BASE.read_text(encoding="utf8")
    generated=source(text)
    args.out.mkdir()
    (args.out/BASE.name).write_bytes(generated.encode("utf8"))
    (args.out/"tiles.json").write_text(json.dumps(dict(
        parent=sha256(text.encode()).hexdigest(),output=sha256(generated.encode()).hexdigest(),
        cases=CASES),indent=2)+"\n")
    print(*CASES)
