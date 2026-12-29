"""M156. Hold one more K panel in VGPRs, not an additional LDS stage.

Range-restricted transform for the already generated HCU IR of M140.
Peel one last iteration for every comparison, including the control.
The normal final dot outside the original loop is left unmodified.
No masked or speculative reads, no compiler installation changes.
"""
import re

LEADS={"original":"", "peel":"", "x_lead":"X", "w_lead":"W", "both_lead":"XW"}
NAME=r"%[A-Za-z_0-9]+(?:#\d+)?"
ASSIGN=r"^\s*("+NAME+r") = "
TOKEN=re.compile(NAME)


def rename(s,table):
    return TOKEN.sub(lambda a:table.get(a[0],a[0]),s)


def panel_ids(steps,selected):
    """Independent scalar check of the rotation, including epilogue."""
    assert steps in (12,32)
    reads=[0]
    lds=[0]
    if selected: reads.append(1)
    for j in range(steps-2):
        reads.append(j+1+int(selected))
        lds.append(reads[-1-int(selected)])
    if not selected: reads.append(steps-1)
    lds.append(reads[-1])
    if reads!=lds or reads!=list(range(steps)):
        raise ValueError("bad K-panel lifetime")
    return lds


def edit(text,key):
    select=LEADS[key]
    if key=="original": return text
    assert "%m156_" not in text
    lines=text.splitlines()
    (start,)=[i for i,x in enumerate(lines) if "scf.for" in x and "128x256xi32" in x]
    end=next(i for i in range(start+1,len(lines)) if "scf.yield " in lines[i])
    assert lines[end+1].strip().startswith("}")
    header=lines[start]
    mat=re.fullmatch(r"(\s*)("+NAME+r"):4 = scf.for ("+NAME+
                     r") = %c0_i32 to %c(1984|704)_i32 step %c64_i32 iter_args\((.*?)\) -> \((.*)\)(\s*: i32 \{)",header)
    if not mat: raise ValueError("unknown HCU loop signature")
    indent,loop,iv,limit,args,types,suffix=mat.groups()
    final=int(limit)-64
    assert final in (1920,640)
    initial=[a.split(" = ") for a in args.split(", ")]
    assert len(initial)==4 and all(len(t)==2 for t in initial)
    body=lines[start+1:end]
    assert not any("scf." in x for x in body)
    y,desc=lines[end].strip().split(" : ",1)
    assert desc.split(" loc(")[0]==types
    results=y.removeprefix("scf.yield ").split(", ")
    assert len(results)==4 and results[0] in body[11]
    defs={m[1]:x for x in body if (m:=re.match(ASSIGN,x))}
    assert len(body)==19 and len(defs)==17 and sum("tt.dot " in x for x in body)==1
    ld={}
    for name,line in defs.items():
        m=re.search(r" = hcug.buffer_load %([XW])\[",line)
        if m:
            ld[m[1]]=name
            assert line.count("[")==1 and "mask" not in line
    assert sorted(ld)==["W","X"]
    for kind,n in ld.items():
        panel_ids(int(limit)//64+1,kind in select)
        uses=[x for x in body if n in TOKEN.findall(x) and x!=defs[n]]
        assert len(uses)==1 and "ttg.local_store" in uses[0]
    # Clone the address arithmetic needed by a selected future load.
    # Only pure integer ops and the original in-bounds buffer loads may move.
    def fetch(pfx,at):
        reached=set()
        def walk(n):
            if n in reached or n not in defs: return
            line=defs[n].strip()
            assert re.match(ASSIGN+r"(?:hcug.buffer_load|tt.splat|arith.addi|arith.muli) ",line)
            reached.add(n)
            for x in TOKEN.findall(line)[1:]: walk(x)
        for kind in select: walk(ld[kind])
        names={x:"%m156_"+pfx+x[1:] for x in reached}
        names[iv]=at
        ins=[rename(line,names) for n,line in defs.items() if n in reached]
        return ins,{k:names[ld[k]] for k in select}
    initial_reads,seed=fetch("init_","%c0_i32")
    future,release=fetch("future_","%m156_forward")
    carried={ld[k]:"%m156_"+k for k in select}
    pre=[indent+"%m156_last = arith.constant "+str(final)+" : i32"]+initial_reads
    extra="".join(", "+carried[ld[k]]+" = "+seed[k] for k in select)
    extra_types="".join(", "+defs[ld[k]].split(" : ")[1].split(" loc(")[0] for k in select)
    header=header.replace(":4 = scf.for",":"+str(4+len(select))+" = scf.for").replace(
        "to %c"+limit+"_i32","to %m156_last").replace(
        args+") -> ("+types+")",args+extra+") -> ("+types+extra_types+")")
    insert=[]
    if select:
        insert=[indent+"  %m156_forward = arith.addi "+iv+", %c64_i32 : i32"]+future
    main=[rename(x,carried) for x in body if not any(x==defs[k] for k in carried)]
    extra_yield="".join(", "+release[k] for k in select)
    term=lines[end].replace(y+" : "+types,y+extra_yield+" : "+types+extra_types)
    # Drain the carried registers without issuing an unused global read.
    tails={x:loop+"#"+str(i) for i,(x,_) in enumerate(initial)}
    tails[iv]="%m156_last"
    tails.update({ld[k]:loop+"#"+str(4+i) for i,k in enumerate(select)})
    tails.update({x:"%m156_out_"+x[1:] for x in defs if x not in carried})
    drain=[rename(x,tails)for x in body if not any(x==defs[k] for k in carried)]
    outs={loop+"#"+str(i):tails[n]for i,n in enumerate(results)}
    # Sibling scf.if arms can reuse the exact same local SSA names.
    use=lines[end+2:end+5]
    assert [x.strip().split(" = ")[1].split()[0] for x in use]==[
        "ttg.local_load","ttg.local_load","tt.dot"]
    assert all(loop+"#"+str(q) in TOKEN.findall(x) for x,q in zip(use,(2,3,0)))
    rest=[rename(x,outs) for x in use]+lines[end+5:]
    assert any(outs[loop+"#0"] in TOKEN.findall(x) for x in rest)
    product=lines[:start]+pre+[header]+insert+main+[term,lines[end+1]]+drain+rest
    return "\n".join(product)+"\n"
