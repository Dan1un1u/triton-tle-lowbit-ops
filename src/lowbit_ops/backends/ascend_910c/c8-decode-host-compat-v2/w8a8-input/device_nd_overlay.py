"""Graph-resident INT8 KV and a shared device mask for the fixed 32K decode."""

import torch
import torch_npu
import triton
import triton.language as tl

from c8_graph_kv import quantize
from device_nd_writer_candidate import write_dense_nd_head_rows
from e2e_bench_common import INPUT_TOKENS, OUTPUT_TOKENS

PAGE = 128
HEADS = 2
DIM = 128
Q_HEADS = 16
CAP = INPUT_TOKENS + OUTPUT_TOKENS
VERIFY_LAYERS = (0, 2, 47)


@triton.jit
def pack_dense_nd(key, value, key_scale, value_scale, dest_k, dest_v, table,
                  PAGE: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
                  CAP: tl.constexpr, ROWS: tl.constexpr):
    pid = tl.program_id(0)
    groups: tl.constexpr = H * (D // 32)
    chunk = pid % groups
    head = chunk // (D // 32)
    logical = pid // groups * ROWS
    physical = tl.load(table + logical // PAGE).to(tl.int32)
    row = tl.arange(0, ROWS)
    col = chunk % (D // 32) * 32 + tl.arange(0, 32)
    source = ((physical * PAGE + logical % PAGE + row[:, None]) * H + head) * D + col[None, :]
    target = (head * CAP + logical + row[:, None]) * D + col[None, :]
    sk = tl.load(key_scale + head * D + col)
    sv = tl.load(value_scale + head * D + col)
    tl.store(dest_k + target, quantize(tl.load(key + source), sk[None, :]))
    tl.store(dest_v + target, quantize(tl.load(value + source), sv[None, :]))


@triton.jit
def write_dense_nd(key, value, key_scale, value_scale, dest_k, dest_v, slot, mask,
                   PAGE: tl.constexpr, H: tl.constexpr, D: tl.constexpr, PREFIX: tl.constexpr,
                   CAP: tl.constexpr, MAKE_MASK: tl.constexpr):
    mapped = tl.load(slot).to(tl.int32)
    tail = mapped % PAGE
    col = tl.arange(0, H * D)
    address = (col // D * CAP + PREFIX + tail) * D + col % D
    live = mapped >= 0
    tl.store(dest_k + address, quantize(tl.load(key + col), tl.load(key_scale + col)), live)
    tl.store(dest_v + address, quantize(tl.load(value + col), tl.load(value_scale + col)), live)
    if MAKE_MASK:
        future = tl.arange(0, PAGE)
        tl.store(mask + PREFIX + future, (future > tail) | ~live)


class DenseC8:
    def __init__(self, overlay):
        assert INPUT_TOKENS == 32768 and OUTPUT_TOKENS == PAGE
        first = overlay.states[0]
        device = first.packed[0].device
        self.mask = torch.zeros((1, 1, 1, CAP), dtype=torch.bool, device=device)
        self.mask[..., INPUT_TOKENS:] = True
        self.layers = {i: DenseLayer(i, state, self) for i, state in overlay.states.items()}
        self.scratch = torch.empty(1, dtype=torch.bfloat16, device=device)
        self.workspace = None
        self.select(overlay, False)

    def select(self, overlay, enabled, verify=False):
        assert not verify or enabled
        for i, state in overlay.states.items():
            layer = self.layers[i]
            state.dense_nd = layer if enabled else None
            if verify and i in VERIFY_LAYERS and layer.snapshot_buffers is None:
                layer.snapshot_buffers = layer.snapshots()
            layer.probe = layer.snapshot_buffers if verify and i in VERIFY_LAYERS else None

    def verify(self, rank):
        torch.npu.synchronize()
        return {"rank": rank, "layers": [self.layers[i].verify() for i in VERIFY_LAYERS]}


class DenseLayer:
    def __init__(self, index, cache, layout):
        self.index = index
        self.scales = cache.scales
        self.layout = layout
        self.packed = tuple(torch.zeros((1, HEADS, CAP, DIM),dtype=torch.int8,device=scale.device)
                            for scale in self.scales)
        self.writers = 0
        self.reads = 0
        self.probe = self.snapshot_buffers = None

    def snapshots(self):
        device = self.packed[0].device
        return dict(q=torch.empty((1, Q_HEADS, DIM), dtype=torch.bfloat16, device=device),
                    out=torch.empty((1, Q_HEADS, DIM), dtype=torch.bfloat16, device=device),
                    k=torch.empty((1, HEADS, DIM), dtype=torch.bfloat16, device=device),
                    v=torch.empty((1, HEADS, DIM), dtype=torch.bfloat16, device=device),
                    slot=torch.empty(1, dtype=torch.int64, device=device))

    def pack(self, pair, table, rows):
        assert rows == 64 and INPUT_TOKENS % PAGE == 0
        pack_dense_nd[(INPUT_TOKENS // rows * HEADS * (DIM // 32),)](
            *pair,*self.scales,*self.packed,table,PAGE,HEADS,DIM,CAP,rows,
            num_warps=4,multibuffer=False)

    def write(self, kv, slot):
        write_dense_nd_head_rows[(1,)](*kv,*self.scales,*self.packed,slot,self.layout.mask,
                             PAGE,HEADS,DIM,INPUT_TOKENS,CAP,self.index == 0,False,
                             num_warps=4,multibuffer=False)
        if self.probe is not None:
            self.probe["k"].copy_(kv[0])
            self.probe["v"].copy_(kv[1])
            self.probe["slot"].copy_(slot)
        self.writers += 1

    def attend(self, query, output, scale):
        view = output.view(-1, Q_HEADS, DIM)[:1]
        args = dict(query=query.unsqueeze(2),key=self.packed[0],value=self.packed[1],
                    actual_seq_lengths=[1],actual_seq_lengths_kv=[CAP],input_layout="BNSD",
                    num_heads=Q_HEADS,num_key_value_heads=HEADS,scale=scale,inner_precise=1,sparse_mode=0,
                    atten_mask=self.layout.mask,key_antiquant_mode=0,value_antiquant_mode=0,
                    key_antiquant_scale=self.scales[0].view(1,HEADS,1,DIM),
                    value_antiquant_scale=self.scales[1].view(1,HEADS,1,DIM))
        if self.layout.workspace is None:
            self.layout.workspace = torch_npu._npu_fused_infer_attention_score_get_max_workspace(**args)
        torch_npu.npu_fused_infer_attention_score.out(
            **args,workspace=self.layout.workspace,out=[view.unsqueeze(2),self.layout.scratch])
        if self.probe is not None:
            self.probe["q"].copy_(query)
            self.probe["out"].copy_(view)
        self.reads += 1
        return view, query.shape[0]

    def verify(self):
        from c8_vllm_overlay import reference_attention, reference_codes

        sample = {k:v.cpu() for k,v in self.probe.items()}
        slot = sample["slot"].item()
        assert slot >= 0 and slot % PAGE == PAGE - 2, slot
        length = INPUT_TOKENS + slot % PAGE + 1
        scales = [s.cpu() for s in self.scales]
        coded = [x[0,:,:length].cpu().transpose(0,1).contiguous() for x in self.packed]
        for raw, source, scale in zip(coded, (sample["k"],sample["v"]), scales):
            assert torch.equal(raw[-1],reference_codes(source[0],scale))
        keys, values = [(x.float() * s.float()).bfloat16() for x,s in zip(coded,scales)]
        expected = reference_attention(sample["q"], keys, values, DIM ** -0.5).float()
        obs = sample["out"].float()
        relative_l2 = float((obs - expected).norm() / expected.norm().clamp_min(1e-12))
        assert 0 <= relative_l2 < .01, (self.index, relative_l2)
        assert self.layout.mask[0,0,0,:length].count_nonzero().item() == 0
        assert self.layout.mask[0,0,0,length:].all().item()
        return dict(layer=self.index,length=length,relative_l2=relative_l2,slot=slot)
