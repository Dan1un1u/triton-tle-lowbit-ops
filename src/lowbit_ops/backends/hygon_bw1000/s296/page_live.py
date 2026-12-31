"""Attach only to the two-page, packed K + packed V production Decode graph.

A trace graph runs both the frozen and new implementation against every live
query, but returns the baseline output. A timing graph runs only the candidate.
"""
import json
import hashlib
import os
from pathlib import Path
import torch
import bw1000_matrix_value_worker as matrix
from backends.hygon_bw1000.prefill_qkv import MatrixKeyPages, MatrixValuePages
from moe_next import binary_id
from page_device import CONTROL, issue, load, merge, storage
from pv_worker import Audit as Base, BaseAudit
from route_live import Worker as Routed


class Pages:
    def __init__(self):
        plan = json.loads(Path("pages-plan.json").read_bytes())
        self.trace = plan["trace"]
        self.name = plan["arm"]
        op = json.loads(Path("page-op.json").read_bytes())
        assert op["complete"] and op["bus"] == int(os.environ["BW1000_EXPECTED_PCI_BUS"])
        z = op["tests"][self.name]
        self.mode, self.strategy = z["mode"], z["merge"]
        self.frozen, self.fun, self.library = load("page_pair.so")
        assert self.library == op["binary"] and self.mode >= 0
        assert hashlib.sha256(Path(CONTROL).read_bytes()).hexdigest() == op["frozen"]
        self.merge_id = z["merge_code"]
        self.baseline = matrix.matrix_value_decode
        self.count = 0
        self.entries = 48*127
        self.spec = None
        self.code = None
        if self.trace:
            # A fixed-size private probe. After the last replay only the
            # 512 prefill page numbers by layer remain. Export counts only.
            self.prefix_table = torch.empty((48,512),device="cuda",dtype=torch.int32)
            self.seen = torch.zeros(1,dtype=torch.long,device="cuda")
            self.index = torch.zeros_like(self.seen)
            from page_replay import canonical
            self.canonical = canonical
            self.log = torch.empty((self.entries,8),device="cuda",dtype=torch.float32)
        else:
            check = json.loads(Path("page-checked.json").read_bytes())
            assert check["verified"] and check["rows"] == self.entries
            assert check["library"] == self.library and check["merge"] == self.merge_id
            assert check["choice"] == self.name and check["bus"] == op["bus"]
            self.spec = check["geometry"]
        matrix.matrix_value_decode = self.run

    def run(self, launch, query, key, value, table, lengths, keys, out):
        if not (matrix.pipeline.shared._COUNT_CAPTURE and torch.cuda.is_current_stream_capturing()):
            return self.baseline(launch, query, key, value, table, lengths, keys, out)
        assert isinstance(key,MatrixKeyPages) and isinstance(value,MatrixValuePages)
        assert out.dtype == torch.bfloat16 and out.numel() == 4096 and out.is_contiguous()
        spec = [keys,table.shape[-1],key.codes.stride(0),value.codes.stride(0),
                key.scales.stride(0),value.scales.stride(0)]
        if self.spec is None:
            self.spec = spec
            print("page-pair capture",spec,flush=True)
        assert self.spec == spec and (keys+127)//128 == 257
        self.count += 1
        y = torch.empty_like(out) if self.trace else out
        tmp = storage(keys,out.device)
        issue(self.fun,self.mode,query,key,value,table,lengths,keys,tmp)
        self.code = binary_id(merge(self.strategy,tmp,y))
        assert self.code == self.merge_id, (self.code,self.merge_id)
        if self.trace:
            self.prefix_table[self.count-1].copy_(table.reshape(-1)[:512])
            z = self.baseline(launch, query, key, value, table, lengths, keys, out)
            assert z.data_ptr() == out.data_ptr()
            diff = (z.float()-y.float()).reshape(-1)
            # Trace only. Verify the exact partials before the reduction
            # order changes. Reuse the linked frozen mode 5 and replay the
            # old merge on canonicalized candidate data to close the chain.
            original = storage(keys,out.device)
            issue(self.frozen,-1,query,key,value,table,lengths,keys,original)
            restored = self.canonical(tmp,self.mode)
            prior = torch.empty_like(out)
            merge(0,restored,prior)
            parts = [(a!=b).float().sum() for a,b in zip(original,restored)]
            line = torch.stack((diff.square().sum(),z.float().square().sum(),
                                (y!=z).float().sum(),lengths.reshape(-1)[0].float(),
                                *parts,(prior!=z).float().sum()))
            self.log.index_copy_(0,self.index,line.reshape(1,8))
            self.seen.add_(1)
            self.index.add_(1).remainder_(self.entries)
        return out

    def info(self):
        assert self.count == 48 and self.spec and self.code == self.merge_id
        return dict(choice=self.name,library=self.library,geometry=self.spec,merge=self.code,
                    captured=self.count,shadow=self.trace)

    def verify(self):
        assert self.trace and self.seen.item()==self.entries and self.index.item()==0
        data = self.log.T.contiguous().view(8,127,48)
        delta,norm,changes,lengths = data[:4]
        breakdown = dict(zip(("numerator","maximum","mass","prior_merge"),
                             map(int,data[4:].double().sum((1,2)).tolist())))
        err = (delta/norm.clamp_min(1e-20)).sqrt()
        seq = torch.arange(32769,32896,device="cuda")[:,None]
        lengths_ok = bool((lengths==seq).all().item())
        result = dict(**self.info(),bus=int(os.environ["BW1000_EXPECTED_PCI_BUS"]),
                      rows=self.entries,lengths_ok=lengths_ok,
                      lengths=[int(lengths.min()),int(lengths.max())],
                      premerge_changed=breakdown,
                      mismatch_elements=int(changes.double().sum()),
                      mismatch_rows=int((changes!=0).sum()),exact_rows=int((changes==0).sum()),
                      worst_l2=float(err.max()),max_layer_l2=err.amax(0).tolist(),
                      l2=float((delta.double().sum()/norm.double().sum()).sqrt()))
        prefix=self.prefix_table.cpu().long()
        assert prefix.min()>=0 and (prefix.sort(1).values.diff(dim=1)>0).all()
        slot=torch.arange(256)
        pick=dict(plain=slot*0,flip1=slot&1,flip2=(slot>>1)&1,flip8=(slot>>3)&1,flip_xor=(slot^(slot>>3))&1)
        def dominance(j):
            odds=(prefix[:,slot*2+j]&1).sum(dim=1)
            counts=torch.maximum(odds,256-odds)
            return [int(counts.min()),int(counts.max())]
        result["decode_prefix"]=dict(replay=127,layers=48,per_layer=512,
            consecutive=int((prefix.diff(dim=1)==1).sum()),
            adjacent_pairs=int(((prefix[:,1::2]-prefix[:,::2]).abs()==1).sum()),
            dominant_first_parity={k:dominance(j) for k,j in pick.items()})
        result["verified"] = (lengths_ok and not any(breakdown.values())
                              and bool(torch.isfinite(err).all()) and
                              result["worst_l2"] < .01 and result["l2"] < .01)
        return result


class Worker(Routed):
    def load_model(self,*args,**kwargs):
        result=super().load_model(*args,**kwargs)
        self._pages_next = Pages()
        return result


class Audit(Base):
    def portable_capture(self):
        # Retain all inherited counters up to the original, mode-5-specific
        # hook. The candidate counts its actual packed-K launches separately.
        info = super(BaseAudit,self).portable_capture()
        h = self._pages_next.info()
        old = self._packed_k_capture_hits
        assert old == (48 if h["shadow"] else 0)
        assert h["captured"] == info["matrix_key_decode"] == 48
        return dict(info,packed_k_decode=h["captured"],matrix_mode5=old,page_pair=h)

    def begin_native_request(self):
        pages = self._pages_next
        if pages.trace:
            pages.index.zero_()
            pages.seen.zero_()
        return super().begin_native_request()

    def finish_native_request(self):
        report = super().finish_native_request()
        report["decode_pages"] = self._pages_next.info()
        return report

    def page_audit(self):
        return self._pages_next.verify()
