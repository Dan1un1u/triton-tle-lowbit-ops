"""Untimed teacher-forced worker probes. Everything in trace-private stays server-local."""
from collections import Counter
import hashlib
import faulthandler
import json
from pathlib import Path
from functools import wraps
import torch

ROOT = Path("/probe/trace-private")
SAMPLE = [0, 1, 127, 128, 511, 512, 2047, 4095, 6143, 8183, 8187, 8188, 8189, 8190, 8191]


def span(x):
    # Move exactly one flat span across the bus. Some XPU releases
    # lower a strided device copy to many tiny transfers or stalls.
    assert all(s>=0 for s in x.stride()) and x.numel()
    n=1+sum((dim-1)*s for dim,s in zip(x.shape,x.stride()))
    assert x.storage_offset()+n<=x.untyped_storage().nbytes()//x.element_size()
    return x.detach().as_strided((n,),(1,))


def cpu(x):
    if x.is_contiguous():
        return x.detach().cpu().contiguous().clone()
    flat=span(x).cpu()
    return flat.as_strided(x.size(),x.stride()).contiguous().clone()


def restore(t,ref):
    assert t.dtype==ref.dtype and t.size()==ref.size()
    if t.is_contiguous():
        t.copy_(ref.contiguous())
    else:
        # Preserve the live projection stride and the values in neighbouring
        # lanes. Only the original selected slice is changed.
        buf=span(t)
        host=buf.cpu()
        host.as_strided(t.size(),t.stride()).copy_(ref)
        buf.copy_(host)


def pick(values):
    if isinstance(values, torch.Tensor):
        return values
    if isinstance(values, (list, tuple)):
        return next(v for v in values if isinstance(v, torch.Tensor))
    raise TypeError(type(values))


def filename(root, layer, chunk):
    return root / f"layer{layer:02d}-block{chunk}.pt"


class Trace:
    def __init__(self, worker, spec):
        self.worker = worker
        self.runner = worker.model_runner
        self.spec = spec
        self.norm_observe = json.loads(Path("/probe/study.json").read_bytes())["arms"] == "U"
        self.folder = ROOT / str(spec["id"])
        self.folder.mkdir(parents=True)
        self.anchor = Path("/probe/teacher-inputs") / str(spec["id"])
        self.full = set(spec["full"])
        self.portable = spec["portable"]
        self.handles, self.replacements = [], []
        self.chunks = Counter()
        self.logits, self.routes, self.fed, self.predicted = [], [], [], []
        self.buf, self.snapshot = {}, {}
        self.current = None
        self.device = self.runner.device
        self.select = torch.tensor(SAMPLE, device=self.device, dtype=torch.long)
        self.choices = {}
        self.teacher = {d: torch.tensor(spec["teacher"], dtype=d, device=self.device)
                        for d in (torch.int64, torch.int32)}

    def swap(self, obj, key, func):
        self.replacements.append((obj, key, getattr(obj, key)))
        setattr(obj, key, func)

    def keep(self, key, x, ids=None):
        if x is None:
            return
        x = pick(x)
        if ids is None:
            assert x.shape[0] == 8192, (key, x.shape)
            ids = self.select
        assert key not in self.buf[self.current], (self.current, key)
        self.buf[self.current][key] = x.detach().index_select(0, ids)

    def inject(self, key, t):
        if self.spec["matched"]:
            ref = self.anchor_data[key]
            self.progress("inject_"+key)
            restore(t,ref)
        elif self.spec["save_full"]:
            self.snapshot[key] = cpu(t)

    def progress(self,label):
        if self.current in ((0,1),(0,4)) and self.full:
            print("ANCHOR",self.spec["id"],self.current,label,flush=True)

    def start(self):
        if self.full:
            faulthandler.dump_traceback_later(75,repeat=True)
        runner = self.runner
        worker = self.worker
        orig_sample = runner._sample

        @wraps(orig_sample)
        def sample(logits, *args, **kwargs):
            i = worker._p800_index
            snapshot = logits.detach().clone() if logits is not None else None
            result = orig_sample(logits, *args, **kwargs)
            if worker._p800_index == i + 1:
                assert i == len(self.logits) and snapshot.numel() == 151936
                self.logits.append(snapshot.reshape(-1))
                if self.spec.get("head_replay") and self.new_hidden is not None:
                    self.head_inputs.append(self.new_hidden)
                    self.new_hidden=None
                if hasattr(worker,"remember_query"):
                    worker.remember_query(i)
                token = result.sampled_token_ids
                self.predicted.append(token.detach().clone().reshape(1))
                result.sampled_token_ids = self.teacher[token.dtype][i:i+1].view_as(token)
            return result

        self.swap(runner, "_sample", sample)
        wrapper = runner.model
        if self.spec.get("head_replay"):
            self.new_hidden=None
            self.head_inputs=[]
            compute=wrapper.compute_logits

            @wraps(compute)
            def observe_head(hidden_states,*args,**kwargs):
                if hidden_states is not None and hidden_states.numel():
                    self.new_hidden=hidden_states.detach().reshape(-1,2048)[-1].clone()
                return compute(hidden_states,*args,**kwargs)

            self.swap(wrapper,"compute_logits",observe_head)
        layers = getattr(wrapper, "runnable", wrapper).model.layers
        assert len(layers) == 48
        visited = set()
        for i, layer in enumerate(layers):
            self.watch_layer(i, layer)
            if self.spec.get("modules", True):
                method = layer.mlp.experts.quant_method
                if id(method) not in visited:
                    visited.add(id(method))
                    self.watch_routes(method)
        if self.portable and not self.spec.get("members"):
            self.watch_cache()
            self.watch_packed()

    def watch_routes(self, method):
        forward = method.apply

        @wraps(forward)
        def observe(*args, **kw):
            if self.current is not None:
                w = kw.get("topk_weights", args[2] if len(args)>2 else None)
                ids = kw.get("topk_ids", args[3] if len(args)>3 else None)
                if ids is not None and ids.shape == (8192, 8):
                    self.keep("ids", ids)
                    self.keep("route_w", w)
                    layer,chunk = self.current
                    if self.spec.get("members") and layer in self.full and chunk>=3:
                        name = f"ids-{layer:02d}-{chunk}.pt"
                        live = cpu(ids)
                        torch.save(live, self.folder/name)
                        self.witness["top_weights"] = cpu(w)
                        if self.spec["members"]=="restore":
                            from membership import transplant
                            ref = torch.load(self.anchor/name, weights_only=True, map_location="cpu")
                            fixed = transplant(live,ref)
                            self.witness["restored"] = fixed
                            device_ids = fixed.to(device=ids.device)
                            assert torch.equal(cpu(device_ids),fixed)
                            if "topk_ids" in kw:
                                kw["topk_ids"] = device_ids
                            else:
                                args = (*args[:3],device_ids,*args[4:])
            return forward(*args, **kw)

        self.swap(method, "apply", observe)

    def watch_layer(self, i, layer):
        def begin(_, args, kw):
            hidden = kw["hidden_states"] if "hidden_states" in kw else args[1]
            if hidden.shape[0] != 8192:
                return
            assert self.current is None
            self.chunks[i] += 1
            c = self.chunks[i]
            self.current = (i,c)
            self.buf[self.current] = {}
            residual = kw.get("residual", args[2] if len(args)>2 else None)
            if i in self.full:
                self.snapshot = {}
                self.witness = {}
                if self.spec["matched"]:
                    self.progress("read")
                    self.anchor_data = torch.load(filename(self.anchor, i, c), weights_only=True, map_location="cpu")
                self.inject("hidden", hidden)
                if residual is not None:
                    self.inject("residual", residual)
            self.keep("hidden", hidden)
            self.keep("residual", residual)

        def attention(_, args, kw):
            if self.current is None:
                return
            for j, name in enumerate(("query", "key", "value")):
                x = kw[name] if name in kw else args[j]
                if i in self.full:
                    self.inject(name, x)
                self.keep(name, x)

        def post_norm(_, args, kw):
            if self.current is None:
                return
            h = args[0] if args else kw["hidden_states"]
            r = args[1] if len(args)>1 else kw["residual"]
            if i in self.full and not self.spec["cascade"]:
                # These operands are reset only after the O projection has been sampled.
                self.inject("mlp_value", h)
                self.inject("mlp_residual", r)
            self.keep("mlp_value", h)
            self.keep("mlp_residual", r)

        def end(_, args, outputs):
            if self.current is None:
                return
            self.keep("mlp_out", outputs[0])
            self.keep("post_residual", outputs[1])
            if i in self.full:
                # Local branch outputs are saved before the next intervention.
                self.witness["mlp_out"] = cpu(outputs[0])
                self.witness["residual"] = cpu(outputs[1])
                torch.save(self.witness, self.folder/f"out-{i:02d}-{self.current[1]}.pt")
                self.witness = {}
            if i in self.full and self.spec["save_full"]:
                torch.save(self.snapshot, filename(self.folder, *self.current))
            self.snapshot = {}
            self.anchor_data = None
            self.current = None

        def record(key):
            def observe(_, args, out):
                if self.current is not None:
                    self.keep(key, out)
                    if (self.norm_observe and i in self.full and self.current[1] == 4
                            and key == "input_norm" and i > 0):
                        self.witness["in_residual"] = cpu(out[1])
                    if i in self.full and key in ("context","output_proj"):
                        self.witness[key] = cpu(pick(out))
            return observe

        self.handles += [layer.register_forward_pre_hook(begin, with_kwargs=True),
                         layer.self_attn.attn.register_forward_pre_hook(attention, with_kwargs=True),
                         layer.post_attention_layernorm.register_forward_pre_hook(post_norm, with_kwargs=True),
                         layer.register_forward_hook(end)]
        for mod, key in ((layer.input_layernorm,"input_norm"), (layer.self_attn.qkv_proj,"qkv"),
                         (layer.self_attn.q_norm,"q_norm"), (layer.self_attn.k_norm,"k_norm"),
                         (layer.self_attn.attn,"context"), (layer.self_attn.o_proj,"output_proj"),
                         (layer.post_attention_layernorm,"post_norm"), (layer.mlp.gate,"router")):
            self.handles.append(mod.register_forward_hook(record(key)))

    def finish(self):
        if self.full:
            faulthandler.cancel_dump_traceback_later()
        for hook in self.handles:
            hook.remove()
        for obj, name, method in reversed(self.replacements):
            setattr(obj, name, method)
        assert len(self.chunks)==48 and set(self.chunks.values())=={4},self.chunks
        assert len(self.logits)==128 and len(self.buf)==192
        logits = torch.stack([cpu(x) for x in self.logits])
        picked = torch.cat([cpu(x) for x in self.predicted]).long()
        assert logits.shape == (128,151936) and torch.isfinite(logits).all()
        record = {key: {k:cpu(x) for k,x in v.items()} for key,v in self.buf.items()}
        seen = Counter(k for row in record.values() for k in row)
        assert all(seen[k]==192 for k in ("qkv","query","key","value","context","router","mlp_out")),seen
        print("TRACE_FIELDS", self.spec["id"], dict(seen), flush=True)
        torch.save(dict(positions=SAMPLE, rows=record, logits=logits, picked=picked,
                        teacher=self.spec["teacher"]), self.folder/"observations.pt")
        if self.spec.get("head_replay"):
            print("HEAD_STATES",self.spec["id"],len(self.head_inputs),flush=True)
            if len(self.head_inputs)==128:
                torch.save(torch.stack([cpu(x) for x in self.head_inputs]),self.folder/"head.pt")
        if hasattr(self.worker,"replay_placements"):
            data,cache = self.worker.replay_placements()
            torch.save(cache,self.folder/"decode.pt")
            assert len(data)==(48*2+5*3)*3
            (self.folder/"page-effects.json").write_text(json.dumps(data,allow_nan=False)+"\n")
        return dict(rows=len(record), logits=len(logits), observed=dict(seen),
                    teacher_digest=hashlib.sha256(json.dumps(self.spec["teacher"]).encode()).hexdigest())

    def watch_cache(self):
        from backends.kunlun_p800 import portable_runtime as runtime
        import compact_live
        write = runtime.quantize_qkv_to_paged
        run = compact_live.run_tail

        @wraps(write)
        def inspect(q, k, v, slots, kp, vp, *args, **kw):
            encoded = write(q, k, v, slots, kp, vp, *args, **kw)
            if self.current is not None:
                self.keep("q_code", encoded.codes)
                self.keep("q_step", encoded.scales)
                block = self.chunks[self.current[0]]
                ref = cpu(slots.index_select(0, self.select)).long()
                assert torch.equal(ref%128, torch.tensor(SAMPLE)%128)
                self.buf[self.current]["slots"] = ref
                if self.current[0] in self.full:
                    self.progress("cache")
                    allslots = cpu(slots).long()
                    assert allslots.unique().numel() == 8192
                    data = dict(slots=allslots, q_code=cpu(encoded.codes), q_step=cpu(encoded.scales))
                    for name, cache in (("k",kp), ("v",vp)):
                        assert cache.page_scale_head_major
                        for suffix, tensor in (("code",cache.codes), ("step",cache.scales)):
                            self.progress(name+"_"+suffix)
                            value = cpu(tensor)[allslots//128, allslots%128].contiguous()
                            data[name+"_"+suffix] = value
                            self.buf[self.current][name+"_"+suffix] = value[SAMPLE]
                    torch.save(data, self.folder/f"cache-{self.current[0]}-{block}.pt")
                    self.progress("cache_complete")
            return encoded

        def save(call, q, k, v, qs, ks, out, job, plan):
            import pv_features
            from compact_full import key_tile

            center, inverse = job.shift_reference
            if job.history_symbol == "p800_compact_writeback_bank_anchor":
                center = center[:,None].expand(-1,64).contiguous()
            extra = {k:(cpu(x) if isinstance(x,torch.Tensor) else x)
                     for k,x in pv_features.target_audit(job).items()}
            torch.save(dict(q=cpu(q), k=cpu(k), v=cpu(v), qs=cpu(qs), ks=cpu(ks),
                            center=cpu(center), inverse=cpu(inverse), output=cpu(out),
                            factors=cpu(job.compact_factor), layer=call%48, key_tile=key_tile(k.size(1)),
                            repair_plan=plan, **extra), self.folder/f"compact-{call}.pt")

        @wraps(run)
        def history(*args, **kw):
            if self.current is not None and self.current[0] in self.full and self.current[1] == 4:
                assert kw.get("capture_index") is None
                kw["capture_index"] = 144 + self.current[0]
            flags, plan = run(*args, **kw)
            if self.current is not None:
                self.buf[self.current]["flags"] = cpu(flags)
            return flags, plan

        self.swap(runtime, "quantize_qkv_to_paged", inspect)
        self.swap(compact_live, "_capture", save)
        self.swap(compact_live, "run_tail", history)

    def watch_packed(self):
        from backends.kunlun_p800 import packed_moe, down_sram_runtime, portable_runtime
        run, down, take = packed_moe._run_padded_experts, down_sram_runtime.try_down, portable_runtime._take_codes

        mm=portable_runtime.scaled_int8_gemm

        @wraps(mm)
        def projected(codes,weight,scales,*args,**kw):
            if self.current is not None and tuple(codes.shape)==(8192,4096):
                self.keep("o_code",codes)
                self.keep("o_step",scales)
            return mm(codes,weight,scales,*args,**kw)

        def read_codes(x):
            ret = take(x)
            if self.current is not None:
                key = "post" if "query" in self.buf[self.current] else "in"
                self.keep(key+"_code", ret[0])
                self.keep(key+"_step", ret[1])
                i,chunk = self.current
                if self.norm_observe and i in self.full and chunk==4 and (i>0 or key=="post"):
                    self.witness[key+"_live"] = cpu(x)
                    self.witness[key+"_code"] = cpu(ret[0])
                    self.witness[key+"_scale"] = cpu(ret[1])
            return ret

        @wraps(run)
        def witness(*args, **kw):
            if self.current is not None and self.current[1] == 4:
                restore, order = args[7:9]
                physical = torch.empty_like(restore).scatter_(0, order, restore).view(8192, 8)
                self.routes = physical.index_select(0, self.select).reshape(-1).long()
                self.keep("gate_codes", args[0], self.routes)
                self.keep("gate_steps", args[1], self.routes)
            return run(*args, **kw)

        @wraps(down)
        def observe(codes, factors, *args, **kw):
            y = down(codes, factors, *args, **kw)
            if self.current is not None and self.current[1] == 4:
                assert y is not None
                self.keep("swiglu_codes", codes, self.routes)
                self.keep("swiglu_steps", factors, self.routes)
                self.keep("down", y, self.routes)
            return y

        self.swap(portable_runtime, "scaled_int8_gemm", projected)
        self.swap(portable_runtime, "_take_codes", read_codes)
        self.swap(packed_moe, "_run_padded_experts", witness)
        self.swap(down_sram_runtime, "try_down", observe)
