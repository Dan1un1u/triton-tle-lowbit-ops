"""Rank pure scheduling permutations, without changing physical reduction order.

This is a sensitivity model, NOT a measured allocation of hardware. On balanced
contiguous ranges, the slowest range matters more than total loop iterations.
The bridge additionally steps through its tile in increments of core count.
"""
import math


def pids(step, group):
    n=4*math.ceil(260/group)
    if step<=0 or math.gcd(n,step)!=1:
        raise ValueError("step must permute all head/group assignments")
    for i in range(n):
        u=(step*i)%n
        yield (u//4,u%4)


def pack_visits(visits):
    """Offline oracle for the fixed 260-page layout. Count each page once.

    Repeated tokens are already handled by the per-token visit count in P.
    Only physical indices are encoded here. The arithmetic never consumes
    an unchecked page ID from the allocator.
    """
    assert len(visits)==260
    def codes(g):
        for p in range(0,260,g):
            active=[i for i,v in enumerate(visits[p:p+g]) if v>0]
            yield len(active)+sum(x<<(4+3*i) for i,x in enumerate(active))
    return [*codes(4),0,*codes(8)]


def spread(step,group):
    tasks=list(pids(step,group))
    partitions=[]
    for blocks in (4,8,12,16,24,32,48,64,96,128,192):
        chunk=math.ceil(len(tasks)/blocks)
        partitions.append([tasks[i:i+chunk] for i in range(0,len(tasks),chunk)])
    return estimate(partitions,group)


def bridge(step):
    if step<=0 or math.gcd(1040,step)!=1:
        raise ValueError("invalid bridge mapping")
    tasks=[(i*step%260,(i*step%1040)//260) for i in range(1040)]
    partitions=[]
    for tile in (16,32,64,88):
        blocks=[tasks[i:i+tile] for i in range(0,len(tasks),tile)]
        partitions.append([t[j::8] for t in blocks for j in range(8)])
        partitions.append(blocks)
    return estimate(partitions,1)


def estimate(partitions,group):
    score=[]
    for count in (65,129,193):
        for offset in (1,127,194):
            active={((offset+i)%260)//group for i in range(count)}
            for chunks in partitions:
                heavy=max(sum(1 for part,_ in seg if part in active) for seg in chunks)
                score.append(heavy/max(map(len,chunks)))
    return round(sum(score)/len(score),5)


if __name__=="__main__":
    for g in (4,8,1):
        n=4*math.ceil(260/g)
        fun=bridge if g==1 else lambda k:spread(k,g)
        best=sorted((fun(k),k) for k in range(1,n//2,2) if math.gcd(n,k)==1)
        print(g,"unpermuted",fun(1),"candidates",best[:6])
