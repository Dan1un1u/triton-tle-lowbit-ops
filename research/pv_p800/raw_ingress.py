"""Instrument a disposable source checkout before staging. No production timing.

The extra capture contains post-RoPE BF16 Q, K and projection V, before *any*
page quantisation. Use only with the independent synthetic domain runner.
"""
from pathlib import Path


CAPTURE = '''
    if not decode and _PREFILL_COMPACT_CAPTURE:
        import json as _raw_json
        from pathlib import Path as _RawPath
        _root = _RawPath("/probe")
        _plan = _raw_json.loads((_root/"stage_plan.json").read_bytes())
        _domains = _plan["domains"]
        assert _domains and _plan["capture"] == list(range(144, 192))
        _raw_id = _PREFILL_COMPACT_CAPTURE_INDEX
        _choices = [_root/("original-"+s) for s in _domains]
        _previous = [p for p in _choices if not (p/"chunk-191.pt").exists()]
        _target = _previous[0]
        _target.mkdir(mode=0o700, exist_ok=True)
        _file = _target/f"chunk-{_raw_id}.pt"
        assert not _file.exists() and 0 <= _raw_id < 192
        assert n == 8192 and q.shape == (n,32,128) and k.shape == v.shape == (n,4,128)
        assert q.dtype == k.dtype == v.dtype == torch.bfloat16
        assert int(metadata.max_kv_len) == (_raw_id//48+1)*8192
        # Materialise exactly the valid views, never the backing allocation.
        _sample = dict(index=_raw_id, k=k.cpu().contiguous().clone(), v=v.cpu().contiguous().clone())
        if _raw_id >= 144:
            _sample["q"] = q.cpu().contiguous().clone()
        torch.save(_sample, _file)
'''


def inject(root):
    file = root/"src/lowbit_ops/backends/kunlun_p800/portable_runtime.py"
    original = file.read_text()
    marker = "    decode = metadata.num_prefill_tokens == 0\n    page_capacity = "
    assert original.count(marker) == 1 and "_raw_id" not in original
    new = original.replace(marker,marker.split("\n")[0]+CAPTURE+"    page_capacity = ")
    compile(new,str(file),"exec")
    file.write_bytes(new.encode())


if __name__=="__main__":
    inject(Path.cwd())
