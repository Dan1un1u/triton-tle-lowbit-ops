"""Generate double-buffered scratch for two existing P800 vector kernels.

Uses the very same per-row arithmetic and physical permutations as the
frozen kernels. At most one queued next read and one previous store panel.
Each core works on its own rows only; no event or inter-core dependency.
"""
from argparse import ArgumentParser
from pathlib import Path
from prefix_flow import once

Q="quantize_query_vector_raw"
O="compact_normalize_scatter"
FILE={"q":Q,"o":O}
ENTRY={"q":"quantize_query_vector_pack","o":O}


def pipe(code,kind,panel=8):
    assert kind in FILE and panel in (4,8)
    q=kind=="q"
    entry=ENTRY[kind]
    # Native names are renamed only for tests. Installed candidates leave
    # the existing entry and TLE argument list alone.
    assert code.count('void '+entry+'(')==1
    if q:
        code=once(code,"constexpr int panel = 8;",f"constexpr int panel = {panel};")
        loc=code.index("    for (int first = block")
        begin="block*tile"
        end="end"
        step="panel"
        inlines="GM2LM_ASYNC(source + (at)*width, input[(n)], sizeof(input[0]));"
        outlines="""LM2GM_ASYNC(encoded[(n)], codes+(at)*width, sizeof(encoded[0]));
            LM2GM_ASYNC(steps[(n)], scales+(at), sizeof(steps[0]));"""
        current=code[code.index("        for (int row",loc):code.index("        mfence_lm_gm();",loc)]
        current=once(current,"input + row","input[slot] + row")
        current=once(current,"steps[row]","steps[slot][row]")
        current=once(current,"encoded+row","encoded[slot]+row")
        buf=("input","encoded","steps")
        footprint="sizeof(input)+sizeof(encoded)+sizeof(steps)"
    else:
        code=once(code,"constexpr int panel_rows=8;",f"constexpr int panel_rows={panel};")
        loc=code.index("    for(int i=start")
        begin="start"
        end="end"
        step="panel_rows"
        inlines="""GM2LM_ASYNC(source+(at)*width,values[(n)],sizeof(values[0]));
            GM2LM_ASYNC(mass+(at),local_mass[(n)],sizeof(local_mass[0]));
            GM2LM_ASYNC(forward+(at),row_source[(n)],sizeof(row_source[0]));"""
        current=code[code.index("        for(int row",loc):code.index("        mfence_lm_gm();\n        for(int row",code.index("        for(int row",loc))]
        current=once(current,"local_mass[row]","local_mass[slot][row]")
        current=current.replace("values+offset","values[slot]+offset")
        current=once(current,"output+offset","output[slot]+offset")
        outlines=code[code.index("        for(int row",code.index("        for(int row",loc)+1):]
        outlines=outlines[:outlines.index("        mfence_lm_gm();")].strip()
        outlines=once(outlines,"row_source[row]","row_source[(n)][row]")
        outlines=once(outlines,"output+row","output[(n)]+row")
        buf=("values","local_mass","row_source","output")
        footprint="+".join(f"sizeof({b})" for b in buf)
    head=code[:loc]
    for b in buf:
        head=once(head,b+"[",b+"[2][")
    def emit(lines,at,n):
        return lines.replace("(at)","("+at+")").replace("[(n)]","["+n+"]")
    return head+f"""    static_assert(({footprint})<=12608,"scratch exceeds two panels");
    const int stride=core_num()*{step};
    const int initial={begin}+core_id()*{step};
    if (initial>={end}) return;
    {emit(inlines,"initial","0")}
    mfence_lm_gm();
    int slot=0;
    int cursor=initial;
    for(;cursor<{end};cursor+=stride) {{
        const int other=slot^1;
        // Consume the previous destination map before issuing another
        // load into the same row_source slot. Output bytes are disjoint.
        if (cursor!=initial) {{
            {emit(outlines,"cursor-stride","other")}
        }}
        if (cursor+stride<{end}) {{
            {emit(inlines,"cursor+stride","other")}
        }}
{current}        mfence_lm_gm();
        slot=other;
    }}
    {emit(outlines,"cursor-stride","slot^1")}
    mfence_lm_gm();
}}
"""


def probe(folder):
    for k,stem in FILE.items():
        code=(folder/(stem+".xpu")).read_text()
        for panel in (4,8):
            out=folder/f"stream_{k}{panel}.xpu"
            variant=pipe(code,k,panel)
            new=f"stream_{k}{panel}"
            out.write_text(once(variant,"void "+ENTRY[k]+"(","void "+new+"("))


if __name__=="__main__":
    a=ArgumentParser()
    a.add_argument("folder",type=Path)
    probe(a.parse_args().folder)
