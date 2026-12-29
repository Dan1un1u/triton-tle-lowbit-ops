"""M152. Schedule rectangular CTA windows without changing expert rows."""
TILES=639
WIDTHS=(1,4,32,TILES)


def order(cols,span,tiles=TILES):
    """A list of (packet, output tile) pairs packed in int32, no dummy CTAs."""
    if not (0<cols<=8 and 0<span<=tiles<1<<16):
        raise ValueError("invalid extent")
    return [(p<<3)+c for b in range(0,tiles,span) for c in range(cols)
            for p in range(b,min(tiles,b+span))]


def window_stats(packet,ids,window=160):
    """Estimated distinct input tiles in groups of 160 consecutive launches.

    A window holds up to 80 CUs times 2 resident blocks in the main case.
    This describes the stream of requests, not actual hardware concurrency.
    Weight keys are expert,column. Activation keys are packet index. Exclude
    empty slots but do not reorder around them.
    """
    assert window>0
    keys=rows=live=count=0
    for i in range(0,len(ids),window):
        unique_w,unique_x=set(),set()
        for key in ids[i:i+window]:
            pos,j=divmod(key,8)
            word=packet[pos]
            if (word>>23)<=0:
                continue
            unique_w.add(((word>>16)&127,j))
            unique_x.add(pos)
            live+=1
        if unique_x:
            keys+=len(unique_w)
            rows+=len(unique_x)
            count+=1
    return dict(window=window,nonempty=count,live=live,weight_keys=keys,row_keys=rows)
