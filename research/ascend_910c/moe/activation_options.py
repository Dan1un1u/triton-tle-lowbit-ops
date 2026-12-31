"""Emit explicit UB layout variants to a private directory for --activation tests.

The reproducible build does not import this generator. Memory aliases are
limited to half and scratch within U's lifetime. Names describe choices in
the table below, not an expectation of a bank mapping.
"""
from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
import json

BASE = Path(__file__).with_name("moe_activation.cce")
# Extra bytes before X, before the output codes, before FP16 scratch,
# optional delayed FP32 restore, signed int16 packing. Keep G/U gap at 256.
CANDIDATES = {
    "x0":       (  0, 256,   0, 0,-1),
    "x128":     (128, 256,   0, 0,-1),
    "c0":       (256,   0,   0, 0,-1),
    "c128":     (256, 128,   0, 0,-1),
    "tmp128":   (256, 256, 128, 0,-1),
    "tmp256":   (256, 256, 256, 0,-1),
    "later":    (256, 256,   0, 1,-1),
    "latertmp": (256,   0, 256, 1,-1),
    "signed":   (256, 256,   0, 0, 1),
    "signfifo": (256,   0, 256, 1, 1),
}


def emit(src, options):
    def change(before, after):
        nonlocal src
        if src.count(before)!=1:
            raise ValueError(before)
        src=src.replace(before,after)
    change("int Skew=0,int Narrow=-1>",
           "int Skew=0,int Narrow=-1,int Fill=Skew,int Code=Skew,int Temp=0,int Later=0>")
    change("    static_assert(R==16 || R==32);",
           """    static_assert(R==16 || R==32);
    static_assert(0<=Temp && Temp<=Fill && Code>=0 && (Later==0 || Peak16));""")
    change("X=U+F+Skew, C=X+F+Skew", "X=U+F+Fill, C=X+F+Code")
    change(" *>(U+H);"," *>(U+H+Temp);")
    restore="vconv_f162f32(gate,half,V,1,1,8,4);"
    change(restore,"if constexpr(!Later)"+restore)
    marker="vconv_f162f32(reduce,red16,R/8,1,1,8,4);"
    change(marker,marker+"\n                if constexpr(Later)"+restore)
    change("#define ACT(name,rows,dense,peak,skew,narrow)",
           "#define ACT(name,rows,dense,peak,skew,...)")
    change("Band<rows,dense,peak,skew,narrow>", "Band<rows,dense,peak,skew,__VA_ARGS__>")
    for name,(fill,code,tmp,later,narrow) in options.items():
        if not (name.isascii() and name.isalnum() and name[0].isalpha()):
            raise ValueError(name)
        if not (0<=tmp<=fill and code>=0 and all(x%32==0 for x in (fill,code,tmp))
                and narrow in (-1,1) and later in (0,1)):
            raise ValueError(name)
        src+=f"\nACT(moe_swiglu_{name},32,true,true,256,{narrow},{fill},{code},{tmp},{later})"
    return src+"\n"


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path,help="new directory for generated CCE")
    args=p.parse_args()
    src=BASE.read_text(encoding="utf8")
    code=emit(src,CANDIDATES)
    args.output.mkdir()
    dest=args.output/BASE.name
    dest.write_bytes(code.encode("utf8"))
    pins=dict(parent=sha256(src.encode()).hexdigest(),output=sha256(dest.read_bytes()).hexdigest(),
              options=CANDIDATES)
    (args.output/"choices.json").write_text(json.dumps(pins,indent=2)+"\n")
    print(*CANDIDATES)
