"""Turn unpermuted (window, KV head, stripe, head, token) bits into token-major row addresses."""
import numpy as np


def make_plan(words,plan):
    if words.dtype!=np.int32 or words.shape!=(512,16):
        raise ValueError("expected 512 ordered tasks, 512 protection bits per task")
    flat=words.view(np.uint8).reshape(-1)
    active=np.flatnonzero(np.unpackbits(flat,bitorder="little")).astype(np.int32)
    task=active>>9
    head=(task//8%4)*8+(active%512)//64
    token=task//32*512+task%8*64+active%64
    actual=set(np.unique(head*64+token//128).tolist())
    expected={h*64+w//128+t for w,tiles in plan for h,t in tiles}
    if not expected or expected!=actual:
        raise ValueError("row bitset and the original 128-row protection flags do not agree")
    loc=token*32+head
    assert loc.min()>=0 and loc.max()<8192*32
    groups=head//8
    # Preserve stable token order within each shared K/V head. Padded rows
    # always read a valid operand and are never scattered.
    addresses=[]
    heads=[]
    valid=[]
    for h in range(4):
        sub=loc[groups==h]
        if not len(sub):
            continue
        lanes=(len(sub)+127)//128
        chunks=np.empty(lanes*128,dtype=np.int32)
        chunks[:len(sub)]=sub
        chunks[len(sub):]=sub[-1]
        addresses.append(chunks.reshape(lanes,128))
        heads.extend([h]*lanes)
        valid.extend([128]*(lanes-1)+[len(sub)-128*(lanes-1)])
    return (np.asarray(heads,dtype=np.int32),np.concatenate(addresses),np.asarray(valid,dtype=np.int32)),loc
