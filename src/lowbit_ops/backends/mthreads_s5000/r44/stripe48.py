"""Separate the two FP32 K-scale panels used on different sides of QK.

A group sees columns 8g..8g+7. Store 8 consecutive float4s from the
first four and 8 more from the second. K(i) and V(i-1) barriers, projection,
physical pages and row arithmetic remain identical. This can help or hurt
because producer stores change too. Variants must be measured.
"""
from generate import replace


def panels(s, mode):
    assert mode in ("split2","split4","split2flip","split4flip")
    width = int(mode[5])
    flip = mode.endswith("flip")
    producer = "(lane>>2)"
    read = "scales+32"
    if flip:
        producer = "((lane>>2)^((lane&2)?7:0))"
        read = "scales+32+28-8*(get<1>(coords_mn(0,0))>>3)"
    s = replace(s,
        "reinterpret_cast<float2*>(target)[(lane>>2)*5+(lane&3)] = scales;",
        f"reinterpret_cast<float2*>(target)[{producer}*2+(lane&1)+(lane&2)*8] = scales;",3)
    s = replace(s,"(get<1>(coords_mn(0,0))>>3)*10;", "(get<1>(coords_mn(0,0))>>3)*4;")
    s = replace(s,"Piece*>(scales+j+k)", f"Piece*>({read}+k)")
    if width == 4:
        for tag,num in (("Piece",1), ("KPiece",2)):
            s=replace(s, f"using {tag}=float __attribute__((ext_vector_type(2)));",
                      f"using {tag}=float __attribute__((ext_vector_type(4)));",num)
        s=replace(s,"int jj=0; jj<4; jj+=2","int jj=0; jj<4; jj+=4",2)
        s=replace(s,"int k=0;k<4;k+=2","int k=0;k<4;k+=4")
        s=replace(s,"int z=0;z<2;++z)pre","int z=0;z<4;++z)pre",2)
        s=replace(s,"int z=0;z<2;++z)sc","int z=0;z<4;++z)sc")
    return s
