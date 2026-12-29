"""An exact word-count bound when even the local peak must be communicated.

Use only complete, finite BF16 powers and mantissas. Let a future producer
fill the last block with a chosen (positive) maximum and zeros. The decoder
always gets the global maximum free. It never gets the local maximum free.
"""
from pathlib import Path
from collections import Counter
import json

ONE=0x3f80
LOW=ONE-32*128
COUNT=64*128
SPAN=1024


def pack128(words):
    """Constructive upper bound. Input words use raw, unsigned BF16 bits."""
    assert len(words)==128 and all(0<=w<65536 for w in words)
    l=max(w&32767 for w in words)
    assert LOW<=l<LOW+COUNT
    i=next(j for j,w in enumerate(words) if (w&32767)==l)
    msg=((l-LOW)<<8)|(i<<1)|(words[i]>>15)
    for j,w in enumerate(words):
        if j!=i:
            d=l-(w&32767)
            assert d<=SPAN or (w&32767)==0
            msg=(msg<<11)|((w>>15)<<10)|min(d,1023)
    assert msg.bit_length()<=1418
    return msg


def unpack128(msg):
    """Return quantizer-equivalent operands, not the original BF16 words."""
    assert 0<=msg<1<<1418
    head=msg>>(11*127)
    peak=LOW+(head>>8)
    i=(head>>1)&127
    words=[0]*128
    words[i]=peak|((head&1)<<15)
    for j in reversed(range(128)):
        if j!=i:
            delta=msg&1023
            if delta!=1023:
                words[j]=(peak-delta)|(((msg>>10)&1)<<15)
            msg>>=11
    assert msg==head
    return words


def counts(codes,n,depth):
    """codes[g,d] describes the positive BF16 word (LOW+g-d) for peak LOW+g.

    At candidate local peak l, allowed completions cover l .. l+depth.
    For each adjacent pair y,y-1 at or below l, find the *last* peak g
    where they differ. It is a witness for l if g>=l, since d=g-y<depth.
    Monotonicity and the trailing zeros then give the exact class count.
    """
    import numpy as np
    assert codes.shape==(n+depth,2*depth+1)
    assert (codes[:,0]==127).all() and (codes[:,depth:]==0).all()
    assert (codes[:,1:]<=codes[:,:-1]).all()
    assert (codes[:,2]<127).all()
    last=np.full(n+depth,-1,dtype=np.int32)
    g=np.arange(n+depth,dtype=np.int32)
    for d in range(depth):
        s=slice(depth-d,depth-d+n+d)
        y=slice(0,n+d)
        seen=np.where(codes[y,d]!=codes[y,d+1],g[y],-1)
        np.maximum(last[s],seen,out=last[s])
    l=np.arange(n)
    num=np.zeros(n,dtype=np.int32)
    for delta in range(1,depth+1):
        num+=last[delta:delta+n]>=l
    # Zero has one signature. Every nonzero signature has a distinct sign.
    out=(1+2*num).tolist()
    # Across local peaks, supply the larger one as the future maximum.
    # An entry of that exact magnitude encodes to 127, and any possible
    # entry from the earlier block encodes to at most 126 in magnitude.
    chosen=[0]
    for j in range(1,n):
        if codes[j,min(j-chosen[-1],2*depth)]<127:
            chosen.append(j)
    return out,chosen


def aggregate(codes,n=COUNT,depth=SPAN):
    hist,chosen=counts(codes,n,depth)
    # Pick exactly one representative per class, retaining +l and -l.
    # Force at least one occurrence of a signed local peak.
    totals={k:k**128-(k-2)**128 for k in set(hist)}
    pairs=sum(totals[hist[i]] for i in chosen)
    width=(pairs-1).bit_length()
    return dict(fragment=128,peak_options=n,distinguished_peaks=len(chosen),
                class_histogram=dict(sorted(Counter(hist).items())),
                selected_histogram=dict(sorted(Counter(hist[j] for j in chosen).items())),
                distinguishable_fragments=str(pairs),bits=width,bytes=(width+7)//8,
                beyond_11_bits=width-128*11,bits_per_coordinate=width/128,
                minimum_16B_sectors=(width+127)//128,
                single_peak=hist[n//2])


def measure(verified):
    import numpy as np
    import torch
    import ffn_ops as ops
    from moe_next import binary_id
    peaks=np.arange(LOW,LOW+COUNT+SPAN,dtype=np.int32)
    columns=2*SPAN+1
    # All the magnitudes, both signs, are normal and finite. No NaNs,
    # subnormals, or assumptions on how FTZ behaves enter this proof.
    words=peaks[:,None]-np.arange(columns,dtype=np.int32)
    assert words.min()>128 and words.max()<0x7f80
    rows=len(peaks)*6
    mat=np.zeros((len(peaks),6,768),dtype=np.int16)
    # Avoid overwriting any test element; each row must see its own peak.
    combined=np.concatenate([words,words-32768],axis=1).astype(np.int16)
    for r in range(6):
        tile=combined[:,r*767:(r+1)*767]
        mat[:,r,:tile.shape[1]]=tile
        mat[:,r,-1]=peaks
    assert rows<=65536
    y=torch.zeros((65536,768),dtype=torch.bfloat16,device="cuda")
    y[:rows].view(torch.int16).copy_(torch.from_numpy(mat.reshape(rows,768)))
    stamp={}
    q,s=ops.encode(y,stamp)
    assert binary_id(stamp["encode"])==verified
    sq=s[:rows].view(len(peaks),6)
    assert bool((sq>0).all()) and bool((sq==sq[:,:1]).all())
    q=q[:rows].cpu().numpy().reshape(len(peaks),6,768)
    assert (q[:,:,-1]==127).all()
    data=q[:,:,:-1].reshape(len(peaks),6*767)
    codes=data[:,:columns]
    assert np.array_equal(codes,-data[:,columns:2*columns]) and not data[:,2*columns:].any()
    assert not codes[:,1023:].any()
    stats=aggregate(codes)
    assert stats["single_peak"]==2045 and stats["bits"]==1418
    assert COUNT==2**13 and 13+8+127*11==stats["bits"]
    stats.update(peak_bits=13,position_and_sign=8,remaining_delta_bits=127*11,
                 constructive_bits=1418,zero_from_delta=1023)
    stats.update(encoding=verified,source="S296 encode_product",global_peaks=len(peaks),
                 used_rows=rows,observations=columns*len(peaks)*2,peak_bounds_log2=[-32,32],
                 guaranteed_zero_from=SPAN,measured_offset=2*SPAN,
                 rule="one fixed message with no local peak side data, global peak free")
    print("M148",stats["bits"],stats["class_histogram"],flush=True)
    Path("ffn-peak-message.json").write_text(json.dumps(stats,allow_nan=False)+"\n")
    return stats
