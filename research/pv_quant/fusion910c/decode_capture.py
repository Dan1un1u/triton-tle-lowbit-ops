"""Opt-in two-kernel to one-kernel rewrite at graph capture on supported C8 only.

A live candidate and its other arms share this graph. Compare different captures
only in separate processes and validate both with the regular arg_cache guard.
"""
from pathlib import Path
import json
import shutil

from probe_decode import COPIES


def install(m,stage,bench,cfg,study):
    for name,expected in COPIES.items():
        assert m.digest(stage/name)==expected
    route=stage/"decode_qk_rope_route.py"
    assert m.digest(route)=="289565f0d59a3d34138e4247c59d0b9bab018d6ca32d9e689b26cffa6af8e3d4"
    src=Path(__file__).with_name("decode_producer.py")
    pilot=study.decode_writer.resolve(strict=True)
    proof=json.loads(pilot.read_bytes())
    assert proof["digest"]==m.digest(src) and proof["completed"]
    assert proof["n"]==48 and len(proof["checks"])>=7
    assert all(not any(z["diff"]) for z in proof["checks"])
    assert [-1,0,1,63,94,126,127]==sorted(z["position"] for z in proof["checks"])
    shutil.copyfile(src,stage/src.name)
    cfg["decode_writer"]=dict(digest=m.digest(src),proof=m.digest(pilot),applies="all graph arms")
    m.replace_once(route,"            launch(x, q, k, v, wq, wk, pos, cos_sin)",'''
            if getattr(self.context, "capturing", False):
                import decode_producer
                decode_producer.hold(x, q, k, v, wq, wk, pos, cos_sin)
            else:
                launch(x, q, k, v, wq, wk, pos, cos_sin)''')
    overlay=stage/"c8_vllm_overlay.py"
    m.replace_once(overlay,"            state.write((key, value), slot)",'''            import decode_producer
            decode_producer.consume(query,key,value,state,slot,INPUT_TOKENS,PAGE)''')
    m.replace_once(bench,"    def flagos_qk_heads_verify(self):",'''    def flagos_producer_proof(self):
        import decode_producer
        assert self.flagos_qk_heads.captured==48
        assert self.flagos_c8 is not None
        return dict(rank=self.rank,captured=decode_producer.proof())

    def flagos_qk_heads_verify(self):''')
    k='    report["arg_reference_token_sha256"] = checked["output_token_sha256"]'
    m.replace_once(bench,k,k+'''
    report["writer_proof"] = sorted(get_workers(engine, "flagos_producer_proof"), key=lambda x:x["rank"])
    assert report["writer_proof"]==[dict(rank=r,captured=48) for r in (0,1)]
    print("FUSION_WRITER", report["writer_proof"],flush=True)''')
    for path in (route,overlay,bench):
        compile(path.read_text(),str(path),"exec")
