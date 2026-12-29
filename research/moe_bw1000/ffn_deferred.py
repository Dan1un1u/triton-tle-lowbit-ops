"""M132. One-way information cost of a deferred whole-row INT8 scale.

Consider six producers of 128 BF16 entries each. Producer one knows that
its local maximum is 1 and may send one fixed-size message. It cannot see
the other five blocks, re-read the projection or later send corrections.
What is needed for a decoder to output all 128 exact S296 codes, even
if the final peak is made available free? Only use normal, finite values.
"""
import json
from pathlib import Path

from ffn_delta_bound import units

ONE=0x3f80
# A short grid complements the full grid to show how important it is to
# know the remaining range before considering a communication bound.
PREFIXES=(1,2,8,32,128,257,1025)


def round_even(y,m):
    q,r=divmod(127*y,m)
    return q+int(2*r>m or (2*r==m and q&1))


def grid():
    a=[w for w in range(ONE-1024,ONE+1)]
    # Negative BF16 words represented as signed int16 for PyTorch.
    return [w-32768 for w in reversed(a)]+[0]+a,list(range(ONE,ONE+1025))


def tradeoff(classes,rows=128):
    """Sharper messages for a public peak and a peak bounded above.

    Conditional on a peak equal to one, either sign of one must occur
    somewhere in the block. Keep one representative per equivalence
    class, choosing -1 and 1 for the two classes that contain them.
    Otherwise let a later fragment supply a peak >= 1. Then all positions
    can vary independently. This second model charges any side metadata.
    """
    assert classes>=3 and classes%2 and rows>0
    full=classes**rows
    public=full-(classes-2)**rows
    return dict(peak_one_bits=(public-1).bit_length(),
                peak_at_most_one_bits=(full-1).bit_length())


def bounds(classes):
    assert type(classes) is int and 1<classes<=2051
    # One coordinate is fixed at +1. Each of the other 127 independently
    # chooses a representative. For ANY two different 127-tuples at least
    # one coordinate has a separating completion. Different pairs can have
    # different completions.
    bits=(pow(classes,127)-1).bit_length()
    return dict(states=classes,symbol_bits=(classes-1).bit_length(),
                block_bits=bits,block_bytes=(bits+7)//8,
                min_block_bits_per_entry=bits/128,
                extra_over_128_int8_bits=bits-1024,
                saving_ceiling_vs_bf16=1.-bits/2048.,**tradeoff(classes))


def ideal():
    # smallest exponent has shift 118, so retain it exactly
    # by calculating relative to the first positive test word
    lo=(ONE-1024)//128-1
    mags=[units(i)>>lo for i in range(ONE-1024,ONE+1)]
    peaks=[units(i)>>lo for i in range(ONE,ONE+1025)]
    columns=[bytearray() for _ in mags]
    stats={}
    for count,p in enumerate(peaks,1):
        for x,c in zip(mags,columns):
            c.append(round_even(x,p))
        if count in PREFIXES:
            states={bytes(buf) for buf in columns}|{bytes(count)}
            stats[str(count)]=bounds(2*len(states)-1)
    return stats


def measure(verified):
    import torch
    import ffn_ops as ops
    from moe_next import binary_id
    words,peaks=grid()
    n=len(words)
    # Fill five independent local blocks, each with a +1 sentinel. Columns
    # do not interact except for the maximum. The sixth block fixes that max.
    groups=(n+634)//635
    rows=groups*len(peaks)
    tile=torch.zeros((groups,635),dtype=torch.int16)
    tile.flatten()[:n]=torch.tensor(words,dtype=torch.int16)
    y=torch.zeros((65536,768),dtype=torch.bfloat16,device="cuda")
    active=y[:rows].view(torch.int16).view(len(peaks),groups,6,128)
    active[:,:,:5,0]=ONE
    active[:,:,:5,1:]=tile.view(1,groups,5,127).to(y.device)
    active[:,:,5,0]=torch.tensor(peaks,dtype=torch.int16,device=y.device)[:,None]
    stamp={}
    q,s=ops.encode(y,stamp)
    assert binary_id(stamp["encode"])==verified
    scores=q[:rows].reshape(len(peaks),groups,6,128)
    assert bool((scores[:,:,5,0]==127).all())
    # Verify the redundant local sentinels and row scales across all tiles.
    assert bool((scores[:,:,:5,0]==scores[:,:1,:1,0]).all())
    sf=s[:rows].view(len(peaks),groups)
    assert bool((sf==sf[:,:1]).all()) and bool((sf>0.).all())
    mat=scores[:,:,:5,1:].reshape(len(peaks),groups*635)[:,:n].T.contiguous()
    assert bool((mat[1:].int()>=mat[:-1].int()).all())
    assert bool((mat[:,1:].abs()<=mat[:,:-1].abs()).all())
    assert torch.equal(mat,-mat.flip(0))
    # Monotonicity makes the count of differing neighbours exact.
    stats={str(k):bounds(1+int((mat[1:,:k]!=mat[:-1,:k]).any(dim=1).sum()))
           for k in PREFIXES}
    # M135. Remove the local sentinels and let all 128 inputs vary.
    # A future block supplies an absolute peak >= 1. This also checks
    # that the live kernel has no position-dependent coding behavior.
    loose=torch.zeros_like(y)
    live=loose[:rows].view(torch.int16).view(len(peaks),groups,6,128)
    stream=torch.zeros((groups,640),dtype=torch.int16)
    stream.flatten()[:n]=torch.tensor(words,dtype=torch.int16)
    live[:,:,:5,:]=stream.view(1,groups,5,128).to(y.device)
    live[:,:,5,0]=active[:,:,5,0]
    stamp={}
    qb,sb=ops.encode(loose,stamp)
    assert binary_id(stamp["encode"])==verified
    absent=qb[:rows].reshape(len(peaks),groups,6,128)[:,:,:5,:]
    absent=absent.reshape(len(peaks),groups*640)[:,:n].T.contiguous()
    assert torch.equal(absent,mat) and torch.equal(sb[:rows],s[:rows])
    # Removing the sentinel changes the local peak. Requiring a nonzero
    # difference guards against inadvertently feeding the old rows.
    changed=int((loose[:rows].view(rows,6,128)[:,:5].abs().amax(dim=2)<1).sum())
    assert changed>0
    result=dict(encoding=verified,positive_and_negative_inputs=n,peaks=len(peaks),
                changed_fragment_maxima=changed,without_fixed_position=True,
                local_max=1,range_abs=[2.**-8,1.],peak_range=[1.,256.],
                used_rows=rows,ideal_rne=ideal(),s296=stats,
                scope="Worst-case single-message exact encoding of a 128-value BF16 fragment. No side channel, later correction or recomputation.")
    print("M132",stats["1025"],flush=True)
    Path("ffn-deferred.json").write_text(json.dumps(result,allow_nan=False)+"\n")
    return result


if __name__=="__main__":
    for n,v in ideal().items(): print(n,v["states"],v["symbol_bits"],v["block_bits"])
