"""Untimed diagnostics for rare, request-dependent changes of reference state.

The reference attention output feeds the next layer in compare mode. Observe
its norm in *every* mode. Save a private fixture only on the first excursion
of the chosen layer. Do not put replay requests in the performance manifest.
"""
import itertools
import json
from pathlib import Path

import torch
from .serving import Binding, native
from .record import snapshot


class Watch(Binding):
    def begin(self, mode, protect):
        super().begin(mode,protect)
        self.observed=[]
        self.names=[]
        self.previous_saved=getattr(self,"previous_saved",False)
        self.capturing=False

    def __call__(self,q,k,v,table,seq,offsets,out,ctx,scale):
        layer=native.history_calls.get(ctx,0)
        result=super().__call__(q,k,v,table,seq,offsets,out,ctx,scale)
        if self.watching:
            if ctx==8192 and layer<=20 or layer==self.layer:
                self.observed.append(out.float().square().sum())
            if self.scan and ctx>8192 and layer==self.layer and not self.previous_saved:
                assert self.used[ctx][-1]==layer
                err,norm=self.scan_data[ctx][-1].tolist()
                if err >= .009**2*norm:
                    self.capturing=True
                if self.capturing:
                    self.names.append(snapshot(layer,(q,k,v,table,seq,offsets,ctx,scale),
                                               Path("/results/observed")))
        return result

    def finish(self):
        worker=super().finish()
        if self.watching:
            worker["first_and_target_norm2"]=torch.stack(self.observed).tolist()
            worker["excursions"]=self.names
            self.previous_saved |= bool(self.names)
        return worker


def investigate(engine,sampler,args,row,dispatch,check,token_hash):
    ids=row[1]
    actual=token_hash(ids)
    assert actual==Path(__file__).with_name("request_ids.txt").read_text().splitlines()[args.first]
    modes=list(itertools.permutations(["compare","candidate","frozen"]))
    with (args.output.parent/"diagnostic.jsonl").open("x") as fd:
        def log(rec):
            print(json.dumps(rec,separators=(",",":"),allow_nan=False),file=fd,flush=True)
        log(dict(untimed=True,index=args.first,layer=args.watch_layer,cycles=args.repeat_probe,
                 input_hash=actual,gpu=dispatch["gpu"],dispatch=dispatch["dispatch"]))
        for i in range(args.repeat_probe):
            for mode in modes[i%len(modes)]:
                engine.collective_rpc("begin_natural_s5000",timeout=60,args=(mode,args.protect,(),True))
                reply,=engine.generate([{"prompt_token_ids":ids}],sampler,use_tqdm=False)
                audit,=engine.collective_rpc("end_natural_s5000",timeout=60)
                check(audit,args.arm)
                assert reply.finished and not reply.num_cached_tokens and reply.prompt_token_ids==ids
                gen=list(reply.outputs[0].token_ids)
                assert len(gen)==128
                pv=audit["pv"]
                assert pv["active"]==(mode!="frozen") and len(pv["first_and_target_norm2"])==24
                assert audit["ingress"]["calls"]==(0 if mode=="frozen" else 192)
                output=token_hash(gen)
                log(dict(i=i,mode=mode,output_hash=output,worker=audit))
                print("fixed replay",i,mode,output[:12],len(pv["excursions"]),flush=True)
        log(dict(completed=3*args.repeat_probe))
