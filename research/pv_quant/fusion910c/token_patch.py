"""Bind the verified 8-vector Decode writer before capturing C8."""
import json
from pathlib import Path
import shutil

HERE=Path(__file__).resolve().parent


def evidence(m,pilot,board):
    data=json.loads(pilot.read_bytes())
    assert data["completed"] and data["board"]==board
    assert set(data["modes"])=={"torch.int32","torch.int64"}
    for mode in data["modes"].values():
        assert len(mode["checks"])==3 and all(p=={"old":0,"new":0} for p in mode["checks"])
    root=pilot.parent/"input"
    assert data["binary"]==m.digest(root/"write_token.o")
    assert m.digest(root/"write_token.cce")==m.digest(HERE/"write_token.cce")
    assert data["digest"]==m.digest(root/"token_runtime.py")
    current=(HERE/"token_runtime.py").read_text()
    staged=(root/"token_runtime.py").read_text()
    assert current.split("twins=[]")[0].strip()==staged.split("twins=[]")[0].strip()
    return dict(digest=m.digest(HERE/"token_runtime.py"),source=m.digest(HERE/"write_token.cce"),
                binary=data["binary"],proof=m.digest(pilot),applies="all graph arms")


def require_host_policy(study):
    if not study.fia:
        return
    assert not study.check_tokens
    if study.verified_host:
        # The pairing proofs and binary hashes are checked by bridge.install
        # after the private bench has been assembled and before it can run.
        import bridge

        assert bridge.allowed(study)
        return
    assert (study.fia_trial and study.fia_documents) or (
        study.host_grid and study.free and not study.fia_trial
    )
    assert not study.part and not study.trace_only


def install(m,stage,bench,cfg,study):
    assert study.kv=="static" and not study.decode_writer
    require_host_policy(study)
    pilot=study.token_writer.resolve(strict=True)
    record=evidence(m,pilot,study.board)
    if study.check_tokens:
        assert study.part and not study.trace_only
        record["debug"]=True
    cfg["token_writer"]=record
    shutil.copyfile(pilot.parent/"input"/"write_token.o",stage/"write_token.o")
    shutil.copyfile(HERE/"token_runtime.py",stage/"token_runtime.py")
    assert m.digest(stage/"c8_logical_pages.py")=="f375eb85c59c7d822db385cdee83c80d93ea816e413d819ce634681301a618f2"
    overlay=stage/"c8_vllm_overlay.py"
    # C8 captures several graphs. Only "down" is replayed for both arms.
    # Bind just that capture, and leave the initialization graphs untouched.
    trigger="""        down.enabled = True
        try:
            used_bytes = runner.capture_model()
            capture = model.concrete_aclgraph_entries"""
    m.replace_once(bench,trigger,"""        down.enabled = True
        import token_runtime
        assert not token_runtime.captures
        token_runtime.down_capture = True
        try:
            try:
                used_bytes = runner.capture_model()
            finally:
                token_runtime.down_capture = False
            assert len(token_runtime.captures) == 48, len(token_runtime.captures)
            capture = model.concrete_aclgraph_entries""")
    if study.check_tokens:
        shutil.copyfile(HERE/"token_verify.py",stage/"token_verify.py")
        record["independent_reference"]=m.digest(stage/"token_verify.py")
        m.replace_once(bench,"        token_runtime.down_capture = True",
                       "        token_runtime.reserve(self.flagos_c8.states)\n        token_runtime.down_capture = True")
    body="""            import token_runtime
            if getattr(token_runtime, "down_capture", False):
                token_runtime.write(state,key,value,slot,INPUT_TOKENS,PAGE)"""
    if study.check_tokens:
        body+="""
                token_runtime.duplicate(state,key,value,slot,INPUT_TOKENS,PAGE)"""
    body+="""
            else:
                state.write((key, value), slot)"""
    m.replace_once(overlay,"            state.write((key, value), slot)",body)
    k="    def flagos_qk_heads_verify(self):"
    m.replace_once(bench,k,'''    def flagos_token_prep(self):
        import token_runtime
        import torch
        with torch.inference_mode():
            return dict(rank=self.rank,ready=token_runtime.prepare())
    def flagos_token_proof(self):
        import token_runtime
        rec=token_runtime.proof()
        if token_runtime.twins:
            rec["checked"]=token_runtime.check()
        return dict(rank=self.rank,**rec)
\n'''+k)
    if study.check_tokens:
        # Clear the final page after warmup, before the 127 dynamic updates.
        k='    checked = run(candidate, "decode-host-argument-reference")'
        m.replace_once(bench,k,'    assert all(w["ready"] for w in get_workers(engine,"flagos_token_prep"))\n'+k)
    k='    report["arg_reference_token_sha256"] = checked["output_token_sha256"]'
    m.replace_once(bench,k,k+'''
    tested = sorted(get_workers(engine,"flagos_token_proof"),key=lambda x:x["rank"])
    assert [x["rank"] for x in tested]==[0,1] and all(x["layers"]==48 for x in tested)
    report["token_proof"]=tested
    print("FUSION_DECODE",tested,flush=True)''')
    for file in (overlay,bench):
        compile(file.read_text(),str(file),"exec")
