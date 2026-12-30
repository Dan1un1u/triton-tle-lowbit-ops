"""M220. Hold data layout and issue order fixed, perturb only VGPR identifiers.

The class is a register-number residue. It is not a documented hardware
bank. A speed difference would not distinguish banks from operand reuse.
"""
import re
from collections import Counter
from ffn_hcu_banks import DEPTH,SIGNATURE,allocate,edit as schedule,match
from ffn_hcu_issue import registers,DOT

CASES={k:DEPTH[k] for k in ("original","publish8","delay4")}
CASES.update({"idle4":None,"slots4up":None,**{"phase"+str(i):i for i in range(4)}})
READ={"gate":(102,109,113,117,121,125,129,133),
      "down":(87,91,99,103,107,111,115,119)}
RANGE=re.compile(r"\bv\[(\d+):(\d+)\]|\bv(\d+)\b")


def static_mmac(name,key):
    assert name in READ and key in CASES
    if key=="original":return 112
    if key=="publish8":return 176
    if key=="delay4":return 304
    return 176 if name=="gate" else 304


def permutation(name,key):
    src=READ[name]
    old=SIGNATURE[name][2]
    count=12 if name=="gate" else 36
    assert src[-1]+4==old
    table={}
    if key!="idle4":
        for i in range(old,old+count):table[i]=i+4
    if key.startswith("phase"):
        step=CASES[key]
        x=src[:4]
        w=[old-16+step+4*i for i in range(4)]
        dest=[x[0],w[0],w[1],x[1],x[2],w[2],w[3],x[3]]
        for a,b in zip(src,dest,strict=True):
            for i in range(4):table[a+i]=b+i
    assert len(set(table.values()))==len(table)
    assert all(0<=v<old+count+4 for v in table.values())
    return table


def change(row,table):
    def repl(m):
        a,b,c=m.groups()
        if c:
            n=int(c)
            return "v"+str(table.get(n,n))
        xx=[table.get(i,i) for i in range(int(a),int(b)+1)]
        assert xx==list(range(xx[0],xx[-1]+1))
        return f"v[{xx[0]}:{xx[-1]}]"
    return RANGE.sub(repl,row)


def edit(text,name,key):
    assert key in CASES
    if key in DEPTH: return schedule(text,name,key)
    base="publish8" if name=="gate" else "delay4"
    ref,rec=schedule(text,name,base)
    lines,i,end,_,ops=match(text,name)
    assert all(op.startswith("ds_read2st64_b64") for op in ops[8:16])
    assert tuple(int(RANGE.search(op)[1]) for op in ops[8:16])==READ[name]
    free=SIGNATURE[name][2]
    cur=free+rec["extra_registers"]
    # Only the loop, its prefetch and drain can use the new names. The
    # compiler's emitted final LDS reads reset all eight destinations.
    before=allocate(text,free,cur).splitlines(keepends=True)
    assert len(lines)==len(before)
    prefix="".join(before[:i])
    suffix="".join(before[end+1:])
    assert ref.startswith(prefix) and ref.endswith(suffix) and suffix
    inside=ref[len(prefix):-len(suffix)]
    keys=permutation(name,key)
    undo={b:a for a,b in keys.items()}
    regs=registers(inside)
    assert set(keys)<=regs and not (set(undo)&(regs-set(keys)))
    core=change(inside,keys)
    assert change(core,undo)==inside
    assert registers(core)=={keys.get(r,r) for r in regs}
    assert len(inside.splitlines())==len(core.splitlines())
    # The 32 LDS read destinations never escape the loop and all users
    # are matrix instructions. No global address may change.
    tmp=set(v for first in READ[name] for v in range(first,first+4))
    residues=Counter()
    for old,new in zip(inside.splitlines(),core.splitlines(),strict=True):
        if registers(old)&tmp:assert old.strip().startswith(("ds_read",DOT))
        if old.strip().startswith("ds_read"):
            assert old.split(",",1)[1]==new.split(",",1)[1]
        elif old.strip().startswith(DOT):
            a,x,w,d=[int(t[0]) for t in RANGE.findall(new)]
            assert a==d and a==int(RANGE.search(old)[1])
            residues[(w-x)%4]+=1
        elif old.strip().startswith("buffer_load"):
            if old.split(",",1)[1]!=new.split(",",1)[1]:
                # Down reuses the X address as the first data register.
                assert name=="down"
                for line in (old,new):
                    head=int(RANGE.search(line)[1])
                    assert line.split(",",1)[1].strip().startswith(f"v{head}, s[4:7],")
        elif old.strip().startswith("v_add_u32") and old!=new:
            assert name=="down" and old.split(",",1)[1]==new.split(",",1)[1]==" s21, v68"
        elif old.strip().startswith("ds_write"):
            assert old.split(",",1)[0]==new.split(",",1)[0]
        else:
            assert old==new
    assert sum(residues.values())==static_mmac(name,key)-80
    result=allocate(prefix+core+suffix,cur,cur+4)
    rec["extra_registers"]+=4
    rec.update(control=base,assignment=key,residue=[residues[v] for v in range(4)])
    assert result.count(DOT)==ref.count(DOT)==static_mmac(name,key)
    return result,rec
