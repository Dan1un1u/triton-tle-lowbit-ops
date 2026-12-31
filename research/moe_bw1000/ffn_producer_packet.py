"""M249. Each pair of x8 stores makes one 192-bit message.
Three bytes per two BF16 values. The original store predicate is encoded
in the sign bit of its virtual address. Keep it on each output plane.
"""
import re
from ffn_hcu_banks import allocate

BASE=65536*768
OUT=BASE*3//2
CHOICES=("raw","reserve","bytes","bound","packed")


def send(words):
    assert len(words)==16 and all(0<=w<65536 and (w&32767)<0x7f80 for w in words)
    peak=max(x&32767 for x in words)
    z=[min(peak-(x&32767),1023)|((x>>5)&1024) for x in words]
    result=[]
    for lane in range(2):
        a,b,c,d,e,f,g,h=z[lane*8:lane*8+8]
        hdr=peak>>(lane*8)&255
        result.append([a|(b<<11)|((e&1023)<<22),c|(d<<11)|((f&1023)<<22),
                       g|(h<<11)|((e>>10)<<22)|((f>>10)<<23)|(hdr<<24)])
    return result


def receive(pair):
    peak=(pair[0][2]>>24)|((pair[1][2]>>24)<<8)
    group=[]
    for a,b,c in pair:
        for q in (a,a>>11,b,b>>11,(a>>22)|((c>>12)&1024),
                  (b>>22)|((c>>13)&1024),c,c>>11):
            group.append((peak-(q&1023))|((q&1024)<<5))
    return group


def private_packet(src,addr,bank):
    """M256. Three words per lane, no DPP. See message_width.three_words.

    Packed signed keys j-8*d choose the last peak even after distance
    saturation. Their range is [-8184,7]. At the pivot r[j] gives d[7].
    """
    out=[f"v_ashrrev_i32_e32 v160, 1, {addr}",
         f"v_ashrrev_i32_e32 v161, 2, {addr}",
         f"v_add_u32_e32 v161, {BASE}, v161"]
    for j in range(4):
        out.append(f"v_and_b32_e32 v{162+j}, 0x7fff7fff, v{src+j}")
    out.extend((
        "v_pk_max_u16 v166, v162, v163",
        "v_pk_max_u16 v167, v164, v165",
        "v_pk_max_u16 v166, v166, v167",
        "v_pk_max_u16 v166, v166, v166 op_sel:[0,1] op_sel_hi:[1,0]",
        "v_mov_b32_e32 v175, 0x03ff03ff",
        "v_mov_b32_e32 v176, 0xfff8fff8"))
    for j in range(4):
        out.append(f"v_pk_sub_u16 v{162+j}, v166, v{162+j}")
    for j in range(4):
        out.append(f"v_pk_min_u16 v{162+j}, v{162+j}, v175")
    for j in range(4):
        out.append(f"v_mov_b32_e32 v175, 0x{(j*2+1)*65536+j*2:08x}")
        out.append(f"v_pk_mad_i16 v{167+j}, v{162+j}, v176, v175")
    out.extend((
        "v_pk_max_i16 v171, v167, v168",
        "v_pk_max_i16 v172, v169, v170",
        "v_pk_max_u16 v173, v165, v165 op_sel:[1,1] op_sel_hi:[1,1]",
        "v_pk_max_i16 v174, v171, v172",
        "v_mov_b32_e32 v176, 0x04000400",
        "v_pk_max_i16 v174, v174, v174 op_sel:[0,1] op_sel_hi:[1,0]"))
    for j in range(4):
        out.append(f"v_lshrrev_b32_e32 v{167+j}, 5, v{src+j}")
        out.append(f"v_xor_b32_e32 v{162+j}, v{162+j}, v173")
    for j in range(4):
        out.append(f"v_bfi_b32 v{162+j}, v176, v{167+j}, v{162+j}")
    for j in range(2):
        out.append(f"v_and_b32_e32 v{167+j}, 2047, v{162+j}")
        out.append(f"v_bfe_u32 v{170+j}, v{162+j}, 16, 11")
    out.extend((
        "v_and_b32_e32 v169, 2047, v165",
        "v_and_b32_e32 v174, 7, v174",
        "v_bfe_u32 v172, v164, 10, 1",
        "v_bfe_u32 v173, v164, 26, 1",
        "v_lshrrev_b32_e32 v175, 26, v165",
        "v_lshl_or_b32 v167, v170, 11, v167",
        "v_lshl_or_b32 v168, v171, 11, v168",
        "v_lshl_or_b32 v169, v172, 11, v169",
        "v_lshrrev_b32_e32 v171, 16, v164",
        "v_lshl_or_b32 v162, v164, 22, v167",
        "v_lshl_or_b32 v169, v173, 12, v169",
        "v_lshl_or_b32 v163, v171, 22, v168",
        "v_lshl_or_b32 v169, v175, 13, v169",
        "v_lshl_or_b32 v169, v174, 14, v169",
        "v_lshl_or_b32 v169, v166, 17, v169",
        f"buffer_store_dwordx2 v[162:163], v160, {bank}, 0 offen",
        f"buffer_store_dword v169, v161, {bank}, 0 offen"))
    return "".join("\t"+t+"\n" for t in out)


def emit(src,addr,bank,mode):
    if mode=="private":return private_packet(src,addr,bank)
    # No stale SCC or VCC consumer. Use only the temporary high register
    # range, leaving the original BF16 packet and descriptor untouched.
    assert mode in ("bytes","bound","packed")
    out=[
        f"v_ashrrev_i32_e32 v160, 1, {addr}",
        f"v_ashrrev_i32_e32 v161, 2, {addr}",
        f"v_add_u32_e32 v161, {BASE}, v161",
    ]
    if mode!="bytes":
        for j in range(4):
            out.append(f"v_and_b32_e32 v{162+j}, 0x7fff7fff, v{src+j}")
        out.extend((
            "v_pk_max_u16 v166, v162, v163",
            "v_pk_max_u16 v167, v164, v165",
            "v_pk_max_u16 v166, v166, v167",
            "v_pk_max_u16 v166, v166, v166 op_sel:[0,1] op_sel_hi:[1,0]",
            "v_mov_b32_e32 v175, 0x03ff03ff",
            "v_mov_b32_e32 v176, 0x04000400",
            "v_mov_b32_dpp v167, v166 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf",
            "v_max_u32_e32 v166, v166, v167"))
    if mode=="packed":
        for j in range(4):
            out.append(f"v_pk_sub_u16 v{162+j}, v166, v{162+j}")
        for j in range(4):
            out.append(f"v_lshrrev_b32_e32 v{167+j}, 5, v{src+j}")
        for j in range(4):
            out.append(f"v_pk_min_u16 v{162+j}, v{162+j}, v175")
        for j in range(4):
            out.append(f"v_bfi_b32 v{162+j}, v176, v{167+j}, v{162+j}")
        # First, second and fourth pairs fill the bottom 22 bits.
        for j,k in enumerate((162,163,165)):
            out.append(f"v_and_b32_e32 v{167+j}, 2047, v{k}")
            out.append(f"v_bfe_u32 v{170+j}, v{k}, 16, 11")
        for j in range(3):
            out.append(f"v_lshl_or_b32 v{167+j}, v{170+j}, 11, v{167+j}")
        # Even and odd lanes carry the low and high bytes of one peak.
        out.extend((
            "v_lshl_or_b32 v167, v164, 22, v167",
            "v_lshrrev_b32_e32 v171, 16, v164",
            "v_lshl_or_b32 v168, v171, 22, v168",
            "v_bfe_u32 v172, v164, 10, 1",
            "v_bfe_u32 v173, v164, 26, 1",
            "v_and_b32_e32 v174, 8, v160",
            "v_lshl_or_b32 v169, v172, 22, v169",
            "v_lshrrev_b32_e32 v174, v174, v166",
            "v_lshl_or_b32 v169, v173, 23, v169",
            "v_lshl_or_b32 v169, v174, 24, v169",
        ))
        first,last=167,169
    else:
        first,last=src,src+2 if mode=="bytes" else 166
    out.append(f"buffer_store_dwordx2 v[{first}:{first+1}], v160, {bank}, 0 offen")
    out.append(f"buffer_store_dword v{last}, v161, {bank}, 0 offen")
    return "".join("\t"+t+"\n" for t in out)


def edit(text,mode):
    assert mode in (*CHOICES,"private")
    pattern=r"^\s*buffer_store_dwordx4 v\[(\d+):(\d+)\], (v\d+), (s\[\d+:\d+\]), 0 offen$"
    lines=text.splitlines(keepends=True)
    sites=[]
    for j,line in enumerate(lines):
        h=re.fullmatch(pattern,line.rstrip())
        if not h:continue
        low,high,addr,desc=h.groups()
        assert int(high)==int(low)+3
        sites.append((int(low),addr,desc))
        if mode not in ("raw","reserve"):lines[j]=emit(int(low),addr,desc,mode)
    assert sites==[(9,"v13","s[20:23]"),(17,"v89","s[0:3]"),(21,"v108","s[0:3]"),
                   (9,"v0","s[0:3]"),(4,"v0","s[4:7]")]
    assert len(re.findall(r"(?m)^\s*buffer_store",text))==len(sites)
    count=int(re.search(r"amdhsa_next_free_vgpr\s+(\d+)",text)[1])
    assert count in (149,157)
    out=allocate("".join(lines),count,177) if mode!="raw" else text
    assert out.count("v_mmac_")==text.count("v_mmac_")
    return out
