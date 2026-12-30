"""M194. Aggregate a zero-block screen after the value observer has stopped.

No data-dependent behavior is introduced into either model or graph. The
Down codes here are an offline prediction from the observed BF16 product.
Only aggregate counts are returned, never prompts, IDs, ordering or values.
"""
import numpy as np

WIDTHS=(1,4,8,16,32,64)


def totals(z):
    """Number of zero values covered by full groups per layer."""
    a=z.reshape(len(z),-1,z.shape[-1])
    out=[]
    for g in WIDTHS:
        if g==1: q=a.sum((1,2),dtype=np.int64)
        else: q=a.reshape(*a.shape[:2],-1,g).all(3).sum((1,2),dtype=np.int64)*g
        out.append(q)
    return np.stack(out,axis=-1).tolist()


def upper(freq):
    """Any fixed channel permutation. Sorting maximizes sum of group minima."""
    freq=np.sort(freq,axis=-1)[...,::-1]
    return [int(freq[...,g-1::g].sum(dtype=np.int64))*g for g in WIDTHS]


class Census:
    def __init__(self,common=False):
        self.n=0
        self.sample=None
        if common:
            from ffn_common_zeros import Sample
            self.sample=Sample()
        self.g=np.zeros((48,2048),dtype=np.int32)
        self.d=np.zeros((48,128,768),dtype=np.int32)

    def observe(self,a):
        assert a.shape[:2]==(127,48) and a.shape[-1]>=6737 and a.dtype==np.int32
        assert self.n<16 and np.little_endian
        if self.n==8:
            self.gsort=np.argsort(-self.g,axis=-1,kind="stable").astype(np.int32)
            self.dsort=np.argsort(-self.d,axis=-1,kind="stable").astype(np.int32)
            self.g.fill(0)
            self.d.fill(0)
        result=dict(fit=self.n<8,widths=list(WIDTHS),peak_zero=0,near_boundary=0,down=[],down_sorted=[])
        gate=a[:,:,3072:3584].copy().view(np.int8).transpose(1,0,2)==0
        if self.sample is not None:
            down=np.empty((48,127,8,768),dtype=np.bool_)
        self.g+=gate.sum(1,dtype=np.int32)
        result["gate"]=totals(gate)
        if self.n>=8:
            result["gate_sorted"]=totals(np.take_along_axis(gate,self.gsort[:,None,:],axis=-1))
        for first in range(0,48,4):
            h=slice(first,first+4)
            block=a[:,h,:].transpose(1,0,2)
            ids=block[:,:,3649:3657]
            assert 0<=ids.min() and ids.max()<128
            word=block[:,:,3665:6737].copy().view(np.uint16)
            v=(word.astype(np.uint32)<<16).view(np.float32).reshape(4,127,8,768)
            v=np.abs(v)
            peak=v.max(-1,keepdims=True)
            assert np.isfinite(peak).all()
            # Zero is the even endpoint. Flag cases within 2^-16 of
            # the threshold relative to the row scale separately.
            div=peak*np.float32(1./127.)
            assert ((div>=2.**-119)|(peak==0)).all()
            result["peak_zero"]+=int((peak==0).sum())
            half=div*np.float32(.5)
            result["near_boundary"]+=int((np.abs(v-half)<=div*np.float32(2.**-16)).sum())
            zero=v<=half
            if self.sample is not None:
                down[h]=zero
            result["down"].extend(totals(zero))
            for j in range(4):
                np.add.at(self.d[first+j],ids[j].reshape(-1),zero[j].reshape(-1,768))
            if self.n>=8:
                order=self.dsort[h][np.arange(4)[:,None,None],ids]
                result["down_sorted"].extend(totals(np.take_along_axis(zero,order,axis=-1)))
        if self.sample is not None:
            self.sample.put(gate,a[:,:,3649:3657].transpose(1,0,2),down)
        self.n+=1
        if self.n==16:
            result["fixed_upper"]={"gate":upper(self.g),"down":upper(self.d)}
            if self.sample is not None:
                result["overlap"]=self.sample.finish()
                self.sample=None
        return result
