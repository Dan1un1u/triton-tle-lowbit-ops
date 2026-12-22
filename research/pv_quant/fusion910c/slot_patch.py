"""Opt-in dispatch for a private worker, without editing vLLM or its graph."""
import shutil
from pathlib import Path


def install(m,stage,bench,cfg):
    file=Path(__file__).with_name("slot_tiles.py")
    shutil.copyfile(file,stage/file.name)
    cfg["slot_tiles"]=m.digest(file)
    k="        self.flagos_host_decode = HostDecodeTest(self)"
    m.replace_once(bench,k,k+"""
        import slot_tiles
        self.slot_tiles = slot_tiles.Tiles(self)""")
    m.replace_once(bench,"        return self.flagos_host_decode.select(mode)",
                   """        self.slot_tiles.mode = mode
        return self.slot_tiles.report(self.flagos_host_decode.select(mode))""")
    m.replace_once(bench,"        return self.flagos_host_decode.status()",
                   "        return self.slot_tiles.report(self.flagos_host_decode.status())")
    k='    report["arg_reference"] = proof'
    m.replace_once(bench,k,k+'''
    assert all((x["slots_verified"],x["slots_prefill"],x["slots_decode"])==(128,1,127)
               for x in proof),proof''')
    k='            assert after["graph_fallbacks"] == before["graph_fallbacks"]'
    m.replace_once(bench,k,k+'''
            assert after["slots_prefill"] - before["slots_prefill"] == int(mode=="guard")
            assert after["slots_decode"] - before["slots_decode"] == 127*int(mode=="guard")''')
    if cfg.get("task_pack"):
        k='                    assert right["graph_calls"] - left["graph_calls"] == 127'
        m.replace_once(bench,k,k+'''
                    assert right["slots_decode"]-left["slots_decode"]==127*int(mode=="guard")
                    assert right["slots_prefill"]-left["slots_prefill"]==int(mode=="guard")''')
