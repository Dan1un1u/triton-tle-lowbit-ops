"""Pin the approved, separately tested 8K writeback binary. No decoding hooks."""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ORIGINAL=HERE.parents[1]/"backends/mthreads_s5000/native_qkv_writeback_v_page_tile_key_order.so"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def proof(folder):
    folder=Path(folder)
    f=json.loads((folder/"writer.json").read_text())
    assert __debug__ and f["mode"]==folder.name and f["cases"]>=16
    assert f["writer"]==digest(folder/"writer.so") and f["original"]==digest(ORIGINAL)
    assert f["source"]==digest(folder/"writeback.mu") and f["build"]==digest(folder/"build.json")
    return f


def seal(folder, records):
    record=json.loads((folder/"build.json").read_text())
    mode=record["mode"]
    assert mode==folder.name and "split4" in mode and "lane" in mode and "direct" not in mode
    assert record["writer"]==digest(folder/"writer.so") and record["source"]==digest(folder/"writeback.mu")
    hashes=[]
    shapes=[]
    for f in records:
        d=json.loads(f.read_text())
        assert d["checks"]>=4 and digest(f) not in hashes
        hashes.append(digest(f))
        for item in d["cases"]:
            for op,h in [("frozen",digest(ORIGINAL)),(mode,record["writer"])]:
                c=item["cases"][op]
                assert c["sha"]==h and c["mismatch"]==[] and item["median_ms"][op]>0
            shapes.append((item["layer"],item["context"]))
    assert set(shapes)>={(i,j) for i in (0,23,26,47) for j in (8192,16384,24576,32768)}
    doc=dict(mode=mode,writer=record["writer"],source=record["source"],original=digest(ORIGINAL),
             build=digest(folder/"build.json"),evidence=hashes,cases=len(shapes))
    with (folder/"writer.json").open("x") as f:
        json.dump(doc,f,indent=2)
    print(proof(folder))


class PrefillWriter:
    """Swap only the tiled 8K entry at request boundaries. Count actual calls."""
    def __init__(self):
        from backends.mthreads_s5000 import native_qkv_writeback as native
        cfg=json.loads(Path("/ingress-proof.json").read_text())
        lib=ctypes.CDLL("/ingress.so")
        self.hash=digest(lib._name)
        assert self.hash==cfg["writer"] and digest(ORIGINAL)==cfg["original"] and cfg["cases"]>=16
        original=native._entry
        frozen=original(True,False,True)
        entry=lib.flagos_qk_writeback
        entry.argtypes=frozen.argtypes
        entry.restype=frozen.restype
        self.cfg=cfg
        self.active=False
        self.calls=0

        def launch(*args):
            # Restrict the specialized entry point to the tested input pitch.
            assert args[12:14]==(8192,5120)
            rc=entry(*args)
            if rc==0:
                self.calls+=1
            return rc

        def get(tiled_v,head_major_scales,head_major_key=False):
            if self.active and tiled_v and not head_major_scales and head_major_key:
                return launch
            return original(tiled_v,head_major_scales,head_major_key)
        native._entry=get

    def begin(self,mode):
        self.calls=0
        self.active=mode in ("matched","candidate","compare")

    def end(self):
        assert self.calls==(192 if self.active else 0), self.calls
        result=dict(sha256=self.hash if self.active else self.cfg["original"],calls=self.calls)
        self.active=False
        return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("records",type=Path,nargs="+")
    a=p.parse_args()
    seal(a.folder,a.records)
