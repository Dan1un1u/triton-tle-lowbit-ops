"""Non-kernel PyTorch interpretation for the offset and denominator experiments."""

import torch


def reference(recipe, x, v, sv, positions, logits):
    modes = set(recipe.split("+"))
    unknown = modes - {"r7","shrink","den","two","scalar","center","stagger",
                       "four","cp","lanes","pool","group","slow","dual","orbit"}
    unknown -= {"gain2","gain2q","fastsum","threadsum"}
    unknown -= {"vpack","vfast"}
    unknown -= {"qpack","qfour","qpair","early","gate"}
    unknown -= {"tile8","split","splitp"}
    unknown -= {"fast16","fast32","fast64","fast128","native","prefix"}
    unknown -= {"pnz16","pstripe","pblock"}
    unknown -= {"merge64","merge32","merge8","flip","flip8","tight","inverse","fold","cross","push","push2"}
    if unknown:
        raise ValueError(unknown)
    h = len(x)
    b = x.shape[1] // 512
    assert v.shape == (b*512,128)
    page = torch.arange(b)[None,:]
    last = (b*512 - 8192 + positions)//512
    edge = ((page==0)|(page>=last[:,None])).unsqueeze(-1)
    # q_scale includes the per-channel K scale. qk is already dequantized
    # with the proper 16K / long Fixpipe roundtrip in contract.py.
    z = x.half().view(h,b,512)
    mx = z.amax(2,True).clamp_min(-80)
    gain = (4.78125 if "shrink" in modes else 4.84375) if "r7" in modes else 5.53125
    if modes.intersection({"gain2","gain2q"}):
        gain = torch.where(edge, 5.53125, 4.83984375 if "gain2" in modes else 4.8359375).half()
    shift = (mx - gain).float()
    phi = torch.where(edge, z.float(), logits.reshape_as(z))
    exp = (phi-shift).half().float().exp().half()
    scale = mx.float().exp()
    if "r7" in modes:
        code = exp.float().round().clamp(0,127)
    else:
        if "two" in modes:
            bias = ((page%2)*0.0625-127.5).half().unsqueeze(-1)
        elif "scalar" in modes:
            bias = torch.tensor(-127.5,dtype=torch.float16)
        elif "stagger" in modes:
            bias = ((page*5)%16/16-128).half().unsqueeze(-1)
        else:
            j = torch.arange(512)
            phase = (j%128)//16 + 5*page.T
            bias = ((j*5 + 2*(phase%8) + (phase//8)%2)%16/16 - 128).half()
        if modes.intersection({"gain2","gain2q"}):
            exp = torch.where(edge,exp,exp*2)
        code = (exp+bias).floor().clamp(-128,127).float()+128

    q = exp.view(h,b,4,128)
    if modes.intersection({"four","cp"}):
        partial = q.float().sum(3).half()
        if "four" in modes:
            total = (partial[:,:,0]+partial[:,:,2])+(partial[:,:,1]+partial[:,:,3])
        else:
            total = (partial[:,:,0]+partial[:,:,1])+(partial[:,:,2]+partial[:,:,3])
    elif "pool" in modes or "slow" in modes:
        total = exp.view(h,b,32,16).float().sum(3).half().float().sum(2)
    elif "cross" in modes:
        y=(q[:,:,0]+q[:,:,2])+(q[:,:,1]+q[:,:,3])
        total=y.float().sum(2)
    elif "dual" in modes:
        total = sum((q[:,:,i]+q[:,:,i+1]).float().sum(2).half().float() for i in (0,2))
    else:
        y = (q[:,:,0]+q[:,:,1])+(q[:,:,2]+q[:,:,3])
        total = y.float().sum(2)
    if modes.intersection({"den","pool","cp","four","fastsum"}):
        total = total.half().float()
    elif "dual" not in modes:
        total = (total.float()*.5).half().float()*2
    mass = (total*scale.squeeze(-1)).sum(1,True)
    c = (v[:8192].float().mean(0)*(15/16)).round() if "center" in modes else 0
    diff = v.reshape(b,512,128)-c
    p = torch.where(edge,exp.float(),code)
    partial = torch.bmm(p.transpose(0,1).contiguous(),diff.clamp(-128,127)).transpose(0,1)
    if "center" in modes:
        # The two protected pages use an exact signed FP16 residual.
        row = torch.arange(h)
        for idx in (torch.zeros_like(last), last):
            partial[row,idx] = torch.bmm(
                p[row,idx,None,:], diff.index_select(0,idx)
            ).squeeze(1)
    acc = ((partial/512).half().float()*scale).sum(1)
    scaled=acc*(sv*(512/127))
    product=scaled*(mass/127).reciprocal() if "inverse" in modes else scaled/(mass/127)
    return (product+c*sv).bfloat16().float()
