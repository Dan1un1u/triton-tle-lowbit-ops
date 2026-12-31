"""Column-wise Down. Reuse the original packed weights via storage offsets."""
from __future__ import annotations

import ctypes
from hashlib import sha256
import json
from pathlib import Path

import torch
import torch.distributed as dist

from c8_fixpipe_runtime import NativeKernel
import dma_runtime
import ordered_down

N = 32768
D = 2048
CACHE = {}
REUSE = ('fill','front8','front16','back8','back16')


class Args(ctypes.Structure):
    _fields_ = [(k, ctypes.c_void_p) for k in ("src", "inv", "dst")]


def split(widths):
    if sum(widths) != D or any(w % 256 or w <= 0 for w in widths):
        raise ValueError(f"invalid 256-column partition {widths}")
    start = 0
    for w in widths:
        yield start, w
        start += w


def checked(path, pins):
    digest = sha256(path.read_bytes()).hexdigest()
    if pins["files"][path.parent.name + "/" + path.name] != digest:
        raise ValueError(f"unverified binary {path}")
    return digest


def load(root, w, bootstrap, *, blocked=False):
    from triton.compiler import CompiledKernel
    key = (str(root), w, blocked)
    if key not in CACHE:
        x, packed, rows, ws, plan, ids, out = bootstrap
        folder = root / f"w{w}"
        pins = json.loads((root / "index.json").read_bytes())
        if pins["settings"].get("load_mode","").startswith("tiles")!=blocked:
            raise ValueError("SwiGLU byte layout and Down load must change together")
        down = checked(folder / "scaled.o", pins)
        tail = checked(folder / "restore.o", pins)
        dm = dma_runtime
        params = (x, packed, rows, ws, *plan, ids, out, 384, 2048,
                  *dm.LAYOUTS["half"], dm.BK, False)
        src = dm.grouped_live.warmup(*params, grid=dm.GRID, **dm.CONFIG)
        assert sha256(src.asm["npubin"]).hexdigest() == dm.FACTORY["half"]
        meta = {name: file for name, file in src.metadata_group.items() if name.endswith(".json")}
        assert len(meta) == 1
        binary = Path("/result") / f"rank{torch.npu.current_device()}-{down}.npubin"
        binary.write_bytes((folder / "scaled.o").read_bytes())
        inst = CompiledKernel(src.src, {**meta, binary.name: str(binary)}, down)
        assert sha256(inst.asm["npubin"]).hexdigest() == down
        plane=pins["settings"].get("output_planes",w)
        wide=plane!=w
        if wide and not (w==1024 and plane==512 and pins["settings"].get("weight_layout")=="nz-bulk"
                         and tail==pins["files"]["w512/restore.o"]):
            raise ValueError("invalid packed planes")
        vector = NativeKernel(f"moe_decode_rows_{plane}", folder / "restore.o", "aiv", 48)
        proof=dict(width=w, down=down, restore=tail)
        layout=pins["settings"].get("weight_layout","packed")
        if layout!="packed":
            from moe_nz import LAYOUTS
            if wide:
                proof["output_planes"]=plane
            narrow=(plane==256 and layout=="nz-bulk" and
                    pins["settings"].get("widths")==[256,512] and not wide)
            if layout not in LAYOUTS or not (plane==512 or narrow):
                raise ValueError("unknown NZ consumer")
            proof["weight_layout"]=layout
        CACHE[key] = inst, vector, proof
    return CACHE[key]


def prepare(xs):
    x, packed, scales, ws, counts, prob, order, bm, clear = xs
    if packed.ndim==3:
        from moe_nz import assert_nz
        assert_nz(packed)
    else:
        assert tuple(packed.shape)==(128,8,3,256,128) and packed.is_contiguous()
    assert ws.is_contiguous() and tuple(ws.shape)==(128,D)
    acc = torch.empty((N, D), device=x.device, dtype=torch.float32)
    folded, ids, plan = ordered_down.initialize(counts, prob, order, scales, bm, acc, clear,
                                                scale_rebase=128.0)
    rows, inv = ordered_down.adjust_inputs(folded, order, ids, ws)
    return (x, packed, rows, ws, plan, ids, acc), inv


def writeback(acc, inv, partial, restore, tail=None):
    assert acc.is_contiguous() and acc.shape==partial.shape and acc.dtype in (torch.int32,torch.float32)
    assert inv.shape==(N,) and inv.is_contiguous() and inv.dtype==torch.float32
    assert partial.dtype==torch.bfloat16 and acc.device==inv.device==partial.device
    if not tail:
        assert partial.is_contiguous()
        restore(Args(acc.data_ptr(), inv.data_ptr(), partial.data_ptr()))
    else:
        from moe_bins import invoke
        assert tail in ("row8","row16","tile8","tile16","plain16") and acc.shape==(N,512)
        assert partial.stride()==(D if tail.startswith("row") else 512,1)
        invoke("moe_restore","moe_restore_"+tail,48,acc,inv,partial)
    return partial


def column(inputs, inv, begin, width, obj, partial=None, *, tail=None, reuse=None, audit=None):
    x, packed, rows, ws, plan, ids, full = inputs
    inst, restore, _ = obj
    # The mix kernel takes raw pointers. Original expert strides stay fixed.
    # These are zero-copy storage-offset views, not dense repacks.
    if "weight_layout" in obj[2]:
        from moe_nz import Panel,assert_nz
        assert_nz(packed)
        weights=Panel(packed,begin,width)
    else:
        if tuple(packed.shape)!=(128,8,3,256,128):
            raise ValueError("packed Down cannot consume an NZ object")
        weights = packed[:, begin // 256:(begin + width) // 256]
        assert weights.stride(0)==2048*384
    scale = ws[:, begin:begin + width]
    assert scale.stride(0) == 2048
    assert weights.data_ptr() == packed.data_ptr() + begin * 384
    assert scale.data_ptr() == ws.data_ptr() + begin * ws.element_size()
    if reuse is not None:
        if (reuse not in REUSE or full.shape!=(N,512) or width!=512 or begin not in range(0,D,512)
                or not full.is_contiguous() or full.dtype!=torch.float32 or tail
                or "output_planes" in obj[2] or obj[2].get("weight_layout")!="nz-bulk"):
            raise ValueError("one-plane reuse requires a contiguous W512 NZ destination")
        acc=full
        if begin and reuse=="fill":
            acc.zero_()
    else:
        acc = full.view(-1).narrow(0, begin * N, width * N).view(N, width)
    dma_runtime.launch({"half": inst}, "half", x, weights, rows, scale, plan, ids, acc)
    if audit is not None:
        audit(acc.view(torch.int32))
    if partial is None:
        partial = torch.empty((N, width), device=x.device, dtype=torch.bfloat16)
    if reuse not in (None,"fill") and begin+width<D:
        from moe_bins import invoke
        if (inv.dtype!=torch.float32 or inv.shape!=(N,) or partial.shape!=acc.shape or
                partial.dtype!=torch.bfloat16 or not inv.is_contiguous() or not partial.is_contiguous()
                or partial.device!=acc.device or inv.device!=acc.device):
            raise ValueError("recycle layout")
        invoke("moe_reclaim","moe_reclaim_"+reuse,48,acc,inv,partial)
        return partial
    if "output_planes" in obj[2]:
        # The alternate kernel has one pair of 512-column planes. Reuse the
        # exact 512 restoration twice, including its original row grouping.
        if width!=1024 or tail or partial.shape!=(2,N,512) or not partial.is_contiguous():
            raise ValueError("need a contiguous pair of 512-column planes")
        for src,dst in zip(acc.view(2,N,512).unbind(),partial.unbind()):
            writeback(src,inv,dst,restore)
        return partial
    if tail in ("lead8","lead16"):
        if width!=512 or begin not in range(0,D,512):
            raise ValueError("need four 512-column planes")
        tail="tile"+tail[4:] if begin+width<D else None
    return writeback(acc,inv,partial,restore,tail)


class Stripe:
    def __init__(self, root, widths, group=None, mode="local", packed=False, *, tail=None, groups=None, policy=None,blocked=False, reuse=None):
        # An operator-only dense result must also pay for the four-to-one join.
        dense_replay=not packed and policy is None and mode in ("local","overlap")
        if reuse is not None and (reuse not in REUSE or (not dense_replay and (not packed or mode!="overlap")) or tail or
                                  (policy is not None and policy!=dict(ahead=False,planes=[1]*4)) or
                                  groups is not None or widths!=[512]*4):
            raise ValueError("reuse requires four unmodified NZ planes")
        self.reuse=reuse
        self.policy=policy
        self.arenas=self.slots=self.zeroes=0
        self.blocked=blocked
        self.issue_counts={}
        self.early_layers=0
        self.groups=None
        if groups is not None:
            if not packed or mode!="overlap" or not groups or sum(groups)!=len(widths) or any(
                    type(v) is not int or v<=0 for v in groups):
                raise ValueError("collective groups must cover consecutive packed stripes")
            self.groups=tuple(groups)
            self.sent_groups=[0]*len(self.groups)
            self.sent_elements=0
            self.group_plan={}
            first=0
            for index,size in enumerate(self.groups):
                self.group_plan[first+size-1]=(first,index)
                first+=size
        self.packed=packed
        self.tail=tail
        self.row_major=bool(tail and tail.startswith("row"))
        if tail:
            assert widths==[512]*4
            if self.row_major:
                assert mode=="local" and not packed
        if packed:
            assert widths==[D//4]*4 and mode=="overlap"
        self.root = Path(root)
        if policy is not None:
            if groups is not None or tail or not packed:
                raise ValueError("policy requires a contiguous four-plane buffer")
            widths=[512*g for g in policy["planes"]]
        self.parts = list(split(widths))
        if mode not in ("local", "serial", "overlap", "late"):
            raise ValueError(mode)
        self.mode = mode
        self.group = group
        if mode != "local":
            assert group is not None and dist.get_world_size(group=group) == 2
        self.proofs = {}
        self.objects = {}
        self.calls = 0
        self.folds=self.checked_folds=0
        self.launched = self.waited = 0

    def run(self, xs, marker=None, keep=False, *, hist=None, ticket=None):
        if self.policy is not None:
            if hist is None or self.policy["ahead"]!=(ticket is not None):
                raise ValueError("unexpected clear schedule")
            self.early_layers+=int(ticket is not None)
        if hist is None:
            if self.reuse is not None:
                raise ValueError("reuse needs token-based metadata")
            assert ticket is None
            data, inv = prepare(xs)
        else:
            import moe_fold
            data,inv=moe_fold.prepare(xs,hist,ticket,width=512 if self.reuse else D)
            if self.reuse is not None and keep and self.policy is not None:
                acc=data[-1]
                if (acc.shape!=(N,512) or acc.untyped_storage().nbytes()!=N*512*4
                        or acc.storage_offset()!=0 or not acc.is_contiguous()):
                    raise RuntimeError("unexpected accumulator view")
                self.arenas+=1
            self.folds+=1
            if keep:
                moe_fold.verify_reference(xs,data,inv)
                self.checked_folds+=1
        if marker:
            marker("metadata")
        tickets, columns, originals = [], [], []
        dense=None
        if self.packed:
            dense=torch.empty((4,N,D//4),device=xs[0].device,dtype=torch.bfloat16)
        elif self.row_major:
            dense=torch.empty((N,D),device=xs[0].device,dtype=torch.bfloat16)
        for i, (start, width) in enumerate(self.parts):
            if width not in self.objects:
                obj = self.objects[width] = load(self.root, width, data,blocked=self.blocked)
                self.proofs[width] = obj[2]
            if self.policy is not None:
                first=start//512
                target=dense[first] if width==512 else dense[first:first+width//512]
            else:
                target=dense[:,start:start+width] if self.row_major else (None if dense is None else dense[i])
            out = column(data, inv, start, width, self.objects[width], target, tail=self.tail, reuse=self.reuse)
            if self.reuse is not None and keep and self.policy is not None:
                if (data[-1].data_ptr()!=acc.data_ptr() or out.data_ptr()!=dense[i].data_ptr()
                        or out.storage_offset()!=N*start or out.data_ptr()==acc.data_ptr()):
                    raise RuntimeError("in-place INT32 plane or disjoint BF16 destination changed")
                self.slots+=1
                if i+1<len(self.parts) and self.reuse!="fill":
                    words=acc.view(torch.int32)
                    if not torch.equal(words,torch.zeros_like(words)):
                        raise RuntimeError("integer plane contains uncleared values")
                    self.zeroes+=1
            if self.policy is not None:
                self.issue_counts[str(width)]=self.issue_counts.get(str(width),0)+1
            if keep:
                if out.ndim==3:
                    originals.extend(out.clone().unbind())
                else:
                    originals.append(out.clone())
            if out.ndim==3:
                out=out.view(-1)
            if marker:
                marker(f"slice{i}")
            columns.append(out)
            if self.mode in ("serial", "overlap"):
                if self.groups is not None:
                    # Each stripe occupies one contiguous 2D slice. Views alias
                    # exactly the newly ready prefix. No temporary concatenation.
                    batch=self.group_plan.get(i)
                    if batch is None:
                        continue
                    first,index=batch
                    out=dense[first:i+1].view(-1) if first!=i else out
                    self.sent_groups[index]+=1
                    self.sent_elements+=out.numel()
                t = dist.all_reduce(out, group=self.group, async_op=True)
                self.launched += 1
                if self.mode == "serial":
                    t.wait()
                    self.waited += 1
                else:
                    tickets.append(t)
        for t in tickets:
            t.wait()
            self.waited += 1
        if marker:
            marker("wait")
        if dense is not None:
            # The private consumer uses physical [4,M,512] before its RMSNorm.
            merged = dense.view(N,D)
        else:
            merged = torch.cat(columns, 1) if len(columns) > 1 else columns[0]
        if self.mode == "late":
            dist.all_reduce(merged, group=self.group)
            self.launched += 1
            self.waited += 1
        if marker:
            marker("join")
        self.calls += 1
        if keep:
            return torch.cat(originals, 1), merged
        return merged

    def summary(self):
        assert self.launched == self.waited
        objects=list(self.proofs.values())
        leading=self.tail in ("lead8","lead16")
        if self.tail and not leading:
            from moe_bins import CACHE
            symbol="moe_restore_"+self.tail
            objects=[dict(item,restore=CACHE[("moe_restore",symbol,48)][1],symbol=symbol) for item in objects]
        info={"mode": self.mode, "parts": self.parts, "layers": self.calls, "packed": self.packed,
              "objects": objects, "collectives": self.launched,
              "complete": self.waited, "additional_weights": 0}
        if leading:
            from moe_bins import CACHE
            symbol="moe_restore_tile"+self.tail[4:]
            info["leading"]=dict(symbol=symbol,binary=CACHE[("moe_restore",symbol,48)][1],planes=3)
        if self.reuse is not None:
            info["scratch"]={"mode":self.reuse,"bytes":N*512*4,"reuse_after":3}
            if self.policy is not None:
                info["scratch"].update(allocations_checked=self.arenas,views_checked=self.slots,
                                       zero_checks=self.zeroes)
            if self.reuse!="fill":
                from moe_bins import CACHE
                symbol="moe_reclaim_"+self.reuse
                info["scratch"].update(symbol=symbol,binary=CACHE[("moe_reclaim",symbol,48)][1])
        if self.policy is not None:
            info.update(early_layers=self.early_layers,per_width=self.issue_counts.copy())
        if self.groups is not None:
            assert all(v==self.calls for v in self.sent_groups)
            assert self.waited==sum(self.sent_groups)
            info["transport"]={"groups":list(self.groups),"sent":self.sent_groups.copy(),
                               "elements":self.sent_elements}
        return info

class Sender(Stripe):
    """Stream a finished BF16 rectangle per slice, with one fence for the full panel.

    One peer slot = one layout, [pieces,32768,width]. The peer owns the
    second slot as well. The next request cannot make two steps of progress
    before this consumer has supplied its own completion in stream order.
    """
    def __init__(self, root, widths, peer):
        super().__init__(root, widths)
        assert len(widths) in (2,4,8) and len(set(widths))==1
        assert peer.nbytes==N*D*2
        self.mode="send"
        self.peer=peer
        self.io=torch.npu.Stream()
        self.ready=[torch.npu.Event() for _ in widths]
        self.done=torch.npu.Event()

    def run(self,xs,marker=None,keep=False):
        from moe_peer import copy,Address,P
        from moe_bins import invoke
        data,inv=prepare(xs)
        if marker:
            marker("metadata")
        width=self.parts[0][1]
        if width not in self.objects:
            obj = self.objects[width] = load(self.root,width,data)
            self.proofs[width] = obj[2]
        p=self.peer
        buf=torch.empty((len(self.parts),N,width),dtype=torch.bfloat16,device=xs[0].device)
        stream=P(self.io.npu_stream)
        for i,(first,w) in enumerate(self.parts):
            out=column(data,inv,first,w,self.objects[w],buf[i])
            self.ready[i].record()
            self.ready[i].wait(self.io)
            remote=Address(p.remote_slots[p.step].value+first*N*2)
            copy(remote,out,w*N*2,stream)
            self.launched+=1
            if marker:
                marker(f"slice{i}")
        inbox=p.publish(stream)
        self.done.record(self.io)
        self.done.wait()
        self.waited+=len(self.parts)
        if marker:
            marker("wait")
        result=torch.empty((N,D),device=buf.device,dtype=buf.dtype)
        invoke("moe_exchange",f"moe_join_{len(self.parts)}",48,buf,inbox,result)
        if marker:
            marker("join")
        self.calls+=1
        if keep:
            return torch.cat(list(buf.unbind(0)),dim=1),result
        return result
