"""Logical L1 transactions for one 512-column slice using actual expert counts.

This is a schedule simulator. Counts are neither PMU events nor measured HBM bytes.
"""


def traffic(expert_sizes,bundle,paired,cores=24,*,panels=2):
    if panels!=2 and (panels!=4 or paired!="reuse"):
        raise ValueError("four panels require reuse")
    if paired not in ("off","rotate","reuse","spans","pairs") or bundle<=0 or cores<=0:
        raise ValueError((bundle,paired,cores))
    sizes=[int(v) for v in expert_sizes]
    if any(v<0 for v in sizes) or sum(sizes)<=0:
        raise ValueError("invalid route counts")
    rows=[(ix,min(n-j,128)) for ix,n in enumerate(sizes) for j in range(0,n,128)]
    n=len(rows)
    count=panels*n
    total=bundle*cores
    seen=set()
    xbytes=wbytes=reloads=reuses=0
    for lane in range(cores):
        prev=-1
        holders=[None]*panels
        blocked=paired in ("spans","pairs")
        unit=2 if paired=="pairs" else 1
        quotient,remainder0=divmod(count//unit,cores)
        begin=(quotient*lane+min(lane,remainder0))*unit
        limit=(quotient+(lane<remainder0))*unit*cores if blocked else count
        for task in range(lane,limit,cores):
            start,remainder=divmod(task,total)
            if blocked:
                seq=begin+task//cores
            elif start*total+total<=count:
                seq=start*total+(remainder%cores)*bundle+remainder//cores
            else:
                seq=task
            row,panel=(seq%n,seq//n) if paired=="off" else divmod(seq,panels)
            assert (row,panel) not in seen
            seen.add((row,panel))
            expert,valid=rows[row]
            if paired in ("reuse","spans","pairs") and row==prev:
                reuses+=1
            else:
                xbytes+=valid*384
            prev=row
            slot=panel if paired!="off" else 0
            if holders[slot]!=(expert,panel):
                wbytes+=256*384
                reloads+=1
            holders[slot]=(expert,panel)
    assert seen=={(r,p) for p in range(panels) for r in range(n)}
    assert xbytes<=sum(sizes)*384*panels
    if paired in ("off","rotate"):
        assert xbytes==sum(sizes)*384*2 and reuses==0
    if paired=="pairs":
        assert reuses==n and xbytes==sum(sizes)*384
    return dict(row_tiles=n,tasks=count,activation_reuse=reuses,
                weight_tile_loads=reloads,gm_to_l1_activation=xbytes,
                gm_to_l1_weights=wbytes,logical_bytes=xbytes+wbytes,
                scratch_bytes=(48+96*panels)*1024 if paired!="off" else 112*1024)
