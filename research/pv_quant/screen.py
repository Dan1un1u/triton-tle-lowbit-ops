"""PV-only numerical screening on pinned Qwen tail captures. CPU, no dispatch changes."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

PINS = [
    "3a5b851a19be067af571a50c0fc7eae3ba33cb54590a033bbc64c0c37e9f1cee",
    "c8176ace23abed1a751e6c26f647652a5430ad3e7a2fa9e4c8603613c6840ae4",
]
D, N, M = 128, 32768, 8192
F8 = {"e4": torch.float8_e4m3fn, "e5": torch.float8_e5m2}


def symmetric(x, axis, cap=127, bf_scale=False):
    s = x.abs().amax(axis, keepdim=True) / cap
    if bf_scale:
        s = s.bfloat16().float()
    s = torch.where(s > 0, s, 1.0)
    return (x / s).round().clamp(-cap, cap), s


def fp8(x, axis, fmt):
    bound = torch.finfo(fmt).max
    peak = x.abs().amax(axis, keepdim=True)
    scale = torch.where(peak > 0, peak / bound, 1.0)
    return (x / scale).clamp(-bound, bound).to(fmt).float() * scale


def round_p(p, tile, encoding):
    # p is already normalized. Its per-row tile maximum is proportional
    # to exp(local_max - global_max); scaling cancels the common divisor.
    x = p.reshape(len(p), -1, tile)
    if encoding in F8:
        y = fp8(x, -1, F8[encoding])
    else:
        peak = x.amax(-1, keepdim=True)
        cap = 7 if encoding == 'i4' else 127
        if encoding == 'top1':
            top = x.topk(2, dim=-1)
            peak = top.values[..., 1:]
        if encoding == 'clip':
            peak = peak * 0.75
        step = torch.where(peak > 0, peak / cap, 1.0)
        y = (x / step).round().clamp(0, cap) * step
        if encoding == 'top1':
            y.scatter_(-1, top.indices[..., :1], top.values[..., :1])
    y = y.reshape_as(p)
    return y


def metrics(out, ref):
    diff = torch.linalg.vector_norm(out - ref, dim=-1)
    norm = torch.linalg.vector_norm(ref, dim=-1)
    assert torch.isfinite(diff).all() and (norm > 0).all()
    return diff.square().tolist(), norm.square().tolist()


def emit(name, **kw):
    print(json.dumps(dict(kind=name, **kw), allow_nan=False, separators=(',', ':')), flush=True)


def preserve_mass(q, p, size):
    # One output multiplier per nonempty tile, leave masked tiles zero.
    q = q.view(len(q), -1, size)
    mass = p.view_as(q).sum(-1, keepdim=True)
    total = q.sum(-1, keepdim=True)
    return (q * (mass / torch.where(total > 0, total, 1.0))).reshape_as(p)


def study(p, v, raw, tile, chip, meta, cache):
    # All candidates share fixed logits, causal mask and V input.
    y = p @ v
    out = {}
    def add(key, z, q=None):
        err, norm = metrics(z, y)
        rec = dict(err2=err)
        if q is not None:
            rec.update(p_err2=(q-p).square().sum(1).tolist(),
                       lost=(p*(q == 0)).sum(1).tolist())
        out[key] = rec
    if raw is not None:
        a, b = metrics(y, p @ raw)
        emit('cache', **meta, err2=a, norm2=b)
    add('p16', p.to(torch.bfloat16 if chip == '910c' else torch.float16).float() @ v)
    vs = {}
    for cap, key in [(127, 'i8'), (7, 'i4')]:
        codes, scale = symmetric(v, 0, cap)
        vs[key] = codes * scale
    if chip == '910c':
        vs['i8'] = v  # dequantized C8 codes with original channel scales
    else:
        for key in F8:
            vs[key] = fp8(v, 0, F8[key])
    for key, val in vs.items():
        add('v_' + key, p @ val)
    variants = [('row', N, 'i8'), ('local', tile, 'i8'),
                ('fine', tile//2, 'i8'), ('clip', tile, 'clip'),
                ('top1', tile, 'top1'), ('i4', tile, 'i4')]
    if chip == 's5000':
        variants += [('e4', tile, 'e4'), ('e5', tile, 'e5')]
    for name, size, enc in variants:
        q = round_p(p, size, enc)
        target = vs.get(enc, vs['i8'])
        add(name, q @ v, q)
        add(name + '_both', q @ target)
        if name == 'local':
            add('renorm_both', (q @ target) / q.sum(1, keepdim=True))
        if name == 'e5':
            add('e5_e4', q @ vs['e4'])
    # Preserve the cache contract. With token-scaled V the scale goes
    # INSIDE the reduction, hence quantize P*sV and multiply by raw codes.
    vc, sv = cache
    for size in (tile, tile // 2):
        for fmt in ('i8', 'top1'):
            if fmt == 'top1' and size != tile:
                continue
            label = f'cache_{size}_{fmt}'
            if chip == 's5000':
                w = round_p(p * sv.T, size, fmt)
                recovered = w / sv.T
                z = w @ vc
                def apply(x):
                    return (x * sv.T) @ vc
            else:
                recovered = round_p(p, size, fmt)
                def apply(x):
                    return (x @ vc) * sv
                z = apply(recovered)
            add(label, z, recovered)
            add(label + '_mass', apply(preserve_mass(recovered, p, size)))
            add(label + '_norm', z / recovered.sum(1, keepdim=True))
    if chip == 's5000':
        # Avoid a per-channel re-quantization of cache values into INT8.
        # Test page-local FP8 channel scales separately from whole-context ones.
        for fmt in ('e4', 'e5'):
            block_v = fp8(v.reshape(-1,tile,D), 1, F8[fmt]).reshape_as(v)
            add(fmt + '_block_v', p @ block_v)
            add(fmt + '_block_both', round_p(p, tile, fmt) @ block_v)
    emit('group', **meta, norm2=y.square().sum(1).tolist(),
         pnorm2=p.square().sum(1).tolist(), results=out)


def run(path, chip, rows, evaluate=study):
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    d = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
    assert d['context'] == N and d['table'].numel() >= N//(128 if chip == '910c' else 64)
    c8 = chip == '910c'
    if c8:
        assert sha == PINS[d['rank']]
        assert d['table'].unique().numel() == 256
        heads, tile, layer = 16, 128, 2
    else:
        assert torch.equal(d['page_ids'], d['table'][0, :512].long())
        assert d['page_ids'].unique().numel() == 512 and d['page_tokens'] == 64
        assert d['query_count'] == M and d['offsets'].tolist() == [0, M]
        heads, tile, layer = 32, 64, d['layer_index']
    emit('input', file=path.name, sha=sha, chip=chip, rows=rows.tolist(), tile=tile)
    for h in range(heads//8):
        sl = slice(8*h, 8*h+8)
        if c8:
            k, sk = symmetric(d['key'][:, h].float(), 0, bf_scale=True)
            raw = d['value'][:, h].float()
            vc, sv = symmetric(raw, 0, bf_scale=True)
            v = (vc * sv).bfloat16().float()
            q, sq = symmetric(d['query'][rows, sl].float() * sk, -1)
            # C8 S8 fast-path score rounding. Check fallback separately.
            dot = q.reshape(-1,D) @ k.T
            a = (dot/1024).round().clamp(-128,127).half()
            logits = (a * (sq.reshape(-1,1) * (D**-0.5) * 1024).half()).float()
        else:
            raw = None
            k = d['k'][:,:,h].reshape(N,D).float()
            vc = d['v'][:,:,h].reshape(N,D).float()
            sv = d['v_scale'][:,:,h].reshape(N,1)
            assert (sv > 0).all()
            v = (vc * sv).half().float()
            q = d['q'][rows, sl].reshape(-1,D).float()
            logits = (q @ k.T) * (d['q_scale'][rows,sl].reshape(-1,1) *
                     d['k_scale'][:,:,h].reshape(1,N) * d['softmax_scale'])
        mask = torch.arange(N)[None,:] > (N-M+rows.repeat_interleave(8))[:,None]
        logits.masked_fill_(mask, -torch.inf)
        p = logits.softmax(-1)
        meta = dict(file=path.name, layer=layer, head0=8*h, rank=d.get('rank',0))
        if c8:
            lm = logits.logsumexp(-1)
            emit('guard', **meta, unsafe=int(((lm < -40)|(lm > 52)).sum()))
        else:
            idx = torch.searchsorted(rows, d['output_rows'])
            assert torch.equal(rows[idx], d['output_rows'])
            z = (p.view(-1,8,N)[idx].reshape(-1,N) @ v).view(-1,8,D)
            ref = d['output_sample'][:,sl].float()
            emit('anchor', **meta, l2=float((z-ref).norm()/ref.norm()))
        evaluate(p, v, raw, tile, chip, meta, (vc, sv))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('chip', choices=['910c','s5000'])
    ap.add_argument('--path', type=Path, default=Path('/fixtures'))
    ap.add_argument('--samples', type=int, default=32)
    args = ap.parse_args()
    assert 2 <= args.samples <= M
    rows = torch.cat([torch.arange(args.samples)*M//args.samples,
                      torch.tensor([0,M//2,M-1])]).unique(sorted=True)
    files = (['rank0-layer2.pt','rank1-layer2.pt'] if args.chip == '910c' else
             [f'prefill-kv32768-layer{i}.pt' for i in (0,23,47)])
    with torch.inference_mode():
        for f in files:
            run(args.path/f, args.chip, rows)
    emit('done', files=len(files))
