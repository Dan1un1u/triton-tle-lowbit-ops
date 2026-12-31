"""M247. Device-wide wave brackets added only to diagnostic gfx936 ELFs.

The guarded tensor lives in an unused pointer argument of the experimental
clone. No executable in the speed comparison dispatches the observer.
"""
from hashlib import sha256
import re


def digest(s):
    return sha256(s.encode()).hexdigest()


def tag(text,arguments,waves):
    def field(name):
        hits=re.findall(r"(?m)^\s*\."+name+r":?\s+(\d+)\s*$",text)
        assert len(hits)==1,(name,hits)
        return int(hits[0])
    assert field("amdhsa_user_sgpr_count")==6 and field("amdhsa_user_sgpr_kernarg_segment_ptr")==1
    assert field("amdhsa_system_sgpr_workgroup_id_x")==1
    assert field("amdhsa_private_segment_fixed_size")==field("amdhsa_group_segment_fixed_size")==0
    assert waves in (4,8)
    assert field("amdhsa_kernarg_size")==field("kernarg_segment_size")==8*(arguments+2)
    slots=re.findall(r"(?m)^\s*\.offset:\s+(\d+)\s*$",text)
    assert list(map(int,slots))==list(range(0,(arguments+2)*8,8))*2
    assert re.findall(r"(?m)^\s*\.value_kind:\s+(\S+)\s*$",text)==["global_buffer"]*((arguments+2)*2)
    assert not re.search(r"s_memrealtime|s_setpc|s_swappc|s_trap",text)
    count=field("amdhsa_next_free_sgpr")
    assert field("sgpr_count")==count+2
    start=(count+1)&~1
    a,b,c,d,e,f=range(start,start+6)
    assert f<96 and field("amdhsa_next_free_vgpr")>=5
    lines=text.splitlines(keepends=True)
    begin=next(j for j,t in enumerate(lines) if re.match(r"^\s*(s_|v_|buffer_|global_|ds_)",t))
    ends=[j for j,t in enumerate(lines) if t.strip()=="s_endpgm"]
    assert begin<min(ends) and len(ends)<=4
    # s4:5 holds the argument base, s6 the X group id. v0 is the
    # workitem id. At the entry full wave masks are guaranteed here.
    # Reserve two scalar pairs and a scalar byte offset across the body.
    prefix=f"""	s_memrealtime s[{a}:{b}]
	s_mov_b64 s[{c}:{d}], s[4:5]
	v_readfirstlane_b32 s{f}, v0
	s_lshl_b32 s{e}, s6, {8 if waves==8 else 7}
	s_and_b32 s{f}, s{f}, {(waves-1)*64}
	s_lshr_b32 s{f}, s{f}, 1
	s_add_u32 s{e}, s{e}, s{f}
	s_waitcnt lgkmcnt(0)
"""
    # Retire previous LDS and scalar loads before reusing s0:4.
    suffix=f"""	s_waitcnt lgkmcnt(0)
	s_memrealtime s[2:3]
	s_getreg_b32 s4, hwreg(HW_REG_HW_ID)
	s_load_dwordx2 s[0:1], s[{c}:{d}], {arguments*8}
	s_mov_b64 exec, 1
	v_mov_b32_e32 v0, s{e}
	v_mov_b32_e32 v1, s{a}
	v_mov_b32_e32 v2, s{b}
	s_waitcnt lgkmcnt(0)
	v_mov_b32_e32 v3, s2
	v_mov_b32_e32 v4, s3
	global_store_dwordx4 v0, v[1:4], s[0:1]
	v_mov_b32_e32 v1, s4
	global_store_dword v0, v1, s[0:1] offset:16
"""
    for j in ends:lines[j]=suffix+lines[j]
    lines[begin]=prefix+lines[begin]
    patched="".join(lines)
    assert patched.replace(prefix,"").replace(suffix,"")==text
    for fieldname,k in (("amdhsa_next_free_sgpr",f+1),("sgpr_count",f+3)):
        patched,n=re.subn(r"(?m)^([ \t]*\."+fieldname+r":?[ \t]+)\d+[ \t]*$",
                          lambda x:x[1]+str(k),patched)
        assert n==1
    return patched,dict(added_sgprs=f+1-count,body=digest(text),entry=digest(prefix),
                        exit=digest(suffix),exits=len(ends),slot=arguments,waves=waves,
                        instrumented=digest(patched))


def area(pairs,cu,bound,waves):
    assert len(pairs)%waves==0 and cu>0 and bound>0
    assert all(b>a>0 for a,b in pairs)
    left=min(a for a,b in pairs)
    right=max(b for a,b in pairs)
    span=right-left
    area=sum(b-a for a,b in pairs)
    edges=sorted((t,sign) for a,b in pairs for t,sign in ((a,1),(b,-1)))
    integral=jobs=peak=0
    prev=left
    for t,d in edges:
        integral+=(t-prev)*jobs
        jobs+=d
        peak=max(peak,jobs)
        prev=t
    assert integral==area and jobs==0
    assert peak<=cu*bound
    return dict(span_ticks=span,integral_wave_ticks=area,
                waves=len(pairs),mean=area/(cu*span),max_global=peak,
                share_of_bound=area/(cu*span*bound))

def placement(rows,cu,waves,driver,maximum,shared,total_lds):
    """Bracket only. Keep the tested driver prediction separate from hard limits.

    The gfx9 HW_ID interpretation is a hypothesis. Retain it only when every
    block agrees on a location, all CUs are present, no two intervals on the
    same hardware slot overlap and the independent LDS ceiling holds.
    """
    assert len(rows)%waves==0 and rows and shared>0
    assert all(z==-1 and hw>>32==-1 for _,_,hw,z in rows)
    raw=[hw&0xffffffff for _,_,hw,_ in rows]
    assert 0xffffffff not in raw
    cap=min(maximum,(total_lds//shared)*waves)
    bracket=area([(a,b) for a,b,_,_ in rows],cu,maximum,waves)
    bracket.pop("share_of_bound")
    result=dict(**bracket,driver_prediction=driver,hard_cap=cap,above_prediction=bracket["max_global"]>cu*driver,
                placement_checked=False)
    # Never join intervals from separate CUs to infer a local maximum.
    # Accept only a partition validated independently through identities.
    mask_counts={}
    for bits in (7,8,9,10,12,16,22):
        mask=(1<<bits)-1
        units=[(x>>10)&mask for x in raw]
        ids=set(units)
        mask_counts[bits]=len(ids)
        if len(ids)!=cu: continue
        if any(len(set(units[k:k+waves]))!=1 for k in range(0,len(rows),waves)): continue
        placements={k:[] for k in ids}
        slots=set()
        for i,(a,b,_,_) in enumerate(rows):
            slot=((raw[i]>>8)&3)*16+(raw[i]&15)
            placements[units[i]].append((a,b,slot))
            slots.add(slot)
        conflicts=0
        maximum_seen=0
        distinct=0
        times=[]
        for loc,hist in placements.items():
            ends={}
            events=[]
            for a,b,key in sorted(hist):
                if ends.get(key,0)>a: conflicts+=1
                ends[key]=b
                events.append((a,1))
                events.append((b,-1))
            count=0
            for _,delta in sorted(events):
                count+=delta
                maximum_seen=max(maximum_seen,count)
            distinct=max(distinct,len(ends))
            times.append(max(b for a,b,_ in hist)-min(a for a,b,_ in hist))
        result.update(mask_bits=bits,slot_conflicts=conflicts,slot_count=distinct,
                      peak_per_location=maximum_seen,unique_slots=len(slots),
                      local_weighted=bracket["integral_wave_ticks"]/sum(times))
        if conflicts==0 and maximum_seen<=cap and distinct<=maximum:
            result.update(placement_checked=True)
            break
    result["mask_counts"]=mask_counts
    return result
