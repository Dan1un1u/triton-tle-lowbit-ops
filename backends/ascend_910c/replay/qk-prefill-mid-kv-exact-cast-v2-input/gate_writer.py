"""Gate the exact device Q cast using real mid-prefill inputs and complete writeback timing."""
import gc
from functools import partial
import json
from pathlib import Path
from statistics import median
import sys
from unittest.mock import patch

import torch

from replay_mid import BINARY_ID, MidReplay, Q, Support, capture, digest, graph_samples, native_calls, reference_result
from resident_value import ResidentValue
from verify_resident import NativeQueryQuantizer
from verify_native_rounding import link_kernel
from split_write import write as write_cache
import split_write
import resident_key

WRITER = Path("/result/dense-writer.o")
STOCK_SHA = "bafaf5a46ce63fd0d07f068afed170b94ae431c1996ed90abc25429226b8d042"
STOCK_COMPILED = Path("/result/stock-writer.o")


class LinkedWriter:
    def __init__(self):
        self.compiled = None
        self.canonical = split_write.write_split_resident_kv

    def __getitem__(self, grid):
        def run(*args, **options):
            if self.compiled is None:
                base = self.canonical.warmup(*args,grid=grid,**options)
                from hashlib import sha256
                assert sha256(base.asm["npubin"]).hexdigest() == STOCK_SHA
                self.compiled = link_kernel(base,WRITER,WRITER.with_suffix(".npubin"))
            self.compiled[grid](*args)
        return run


def check_writer(writer, replay):
    # Separate buffers prove the writer performs the same updates and leaves the same holes.
    def one(mode, slots):
        kstore,vstore=(torch.zeros_like(x) for x in replay.storage)
        k=resident_key.ResidentKey.from_reserved(kstore)
        v=replay.view(vstore,8)
        fn=partial(write_cache,replay.k[-Q:],replay.v[-Q:],slots,k,v,replay.scales,key_tokens=64)
        if mode:
            with patch.object(split_write,"write_split_resident_kv",writer):
                fn()
        else:
            fn()
        torch.npu.synchronize()
        return k.packed_codes,k.packed_scales,k.words,v.codes,v.scales
    dense=replay.slots[-Q:]
    mixed=dense.clone()
    mixed[:64] = dense[:64].flip((0,))
    mixed[129] = -1
    mixed[386] = replay.storage[0].shape[0]*128
    for slots in (dense,mixed):
        expected,actual=one(False,slots),one(True,slots)
        assert all(torch.equal(left,right) for left,right in zip(expected,actual))


FIXTURES = Path("/mid/fixtures")
CAST = Path("/q-cast/exact-cast.o")
ROUNDS = 48


def check_against_reference(out, sample, scales, starts):
    check = reference_result(out, sample, scales, starts)
    assert check["relative_l2"] < .01 and check["max_tile_l2"] < .01, check["relative_l2"]
    return {key: check[key] for key in ("relative_l2","max_tile_l2","tokens_checked")}


@torch.inference_mode()
def main(out):
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = False
    torch.set_num_threads(8)
    proof = json.loads(CAST.with_name("report.json").read_bytes())
    assert proof["completed"] and proof["binary_sha256"] == digest(CAST)
    assert len(proof["cases"]) == 4 and all(row["bitwise"] for row in proof["cases"])
    roots = {name: out.parent / name for name in ("mid_link", "cast_link")}
    for root in roots.values():
        root.mkdir()
    support = Support(roots["mid_link"])
    cast = NativeQueryQuantizer(torch.bfloat16, roots["cast_link"])
    cast.binary = CAST
    info = json.loads((FIXTURES.parent / "optimized.json").read_bytes())
    assert info["completed"] and len(info["fixtures"]) == 8
    mask = torch.ones((2048, 2048), device="npu", dtype=torch.bool).triu_(1)
    assert digest(STOCK_COMPILED) == STOCK_SHA, "lowered control differs from the original 910C binary"
    writer=LinkedWriter()
    result=dict(completed=False, rounds=ROUNDS, core_sha256=BINARY_ID, q_sha256=digest(CAST),
                kv_sha256=digest(WRITER),cases=[])
    for row in sorted(info["fixtures"], key=lambda x:(x["context"],x["layer"],x["rank"])):
        fixture=FIXTURES/row["file"]
        assert digest(fixture)==row["sha256"]
        sample=torch.load(fixture,map_location="cpu",weights_only=True)
        replay=MidReplay(sample,out.parent,support)
        if (row["rank"],row["layer"]) == (0,2):
            check_writer(writer,replay)
        view=ResidentValue(replay,replay.slots[-Q:])
        view.pack(replay.shadow_v)
        old, new = (torch.empty_like(replay.q) for _ in range(2))
        ready, update=native_calls(replay,torch.float16,mask)
        graphs={"fp16_ready":capture(ready),"fp16_update":capture(update)}
        graphs["base_ready"]=capture(partial(view.run,"ready",old,"packed_pv"))
        with patch.object(replay,"quantizer",cast):
            graphs["base_update"]=capture(partial(view.run,"operator_update",old,"packed_pv"))
            with patch.object(split_write,"write_split_resident_kv",writer):
                graphs["cast_update"]=capture(partial(view.run,"operator_update",new,"packed_pv"))
        graphs["base_update"]()
        graphs["cast_update"]()
        torch.npu.synchronize()
        assert torch.equal(old,new),row
        golden=new.clone()
        start=list(range(0,Q,64)) if (row["rank"],row["layer"])==(0,2) else [0,4096,8128]
        calc=check_against_reference(new,sample,replay.scales.cpu(),start)
        alter=None
        if (row["rank"],row["layer"]) == (0,2):
            changed=sample["query"].clone()
            changed[-64:,:2]*=4
            replay.q.copy_(changed)
            graphs["base_update"]()
            graphs["cast_update"]()
            torch.npu.synchronize()
            assert torch.equal(old,new),row
            alter=check_against_reference(new,dict(sample,query=changed),replay.scales.cpu(),[8128])
            replay.q.copy_(sample["query"])
            graphs["cast_update"]()
            torch.npu.synchronize()
            assert torch.equal(golden,new),row
        samples=graph_samples(graphs,ROUNDS)
        med={k:median(x) for k,x in samples.items()}
        ratio={a:med[a]/med["fp16_update"] for a in ("base_update","cast_update")}
        result["cases"].append(dict(fixture=row, medians_ms=med, samples_ms=samples, ratios=ratio,
                                    same_baseline=True, reference=calc, stress=alter))
        print("FLAGOS_WRITER_GATE",row["context"],row["rank"],row["layer"],med,ratio,flush=True)
        out.write_text(json.dumps(result,indent=2)+"\n")
        del graphs, ready, update, view, replay, old, new, golden
        gc.collect()
        torch.npu.empty_cache()
    result["completed"]=True
    out.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main(Path(sys.argv[1]))
