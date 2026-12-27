"""Materialize only the measured launch changes in a disposable checkout."""
from pathlib import Path
from build_edge_io import pipe
from guard_work import change
from prefix_flow import once


def targets(n,qpack):
    assert n in (8,16,32,64,128)
    files=[]
    if n!=8:
        files+=["native/cohort_vector.xpu","prefill/cohort_buckets.py",
                "native/prefill_vector_guard.xpu","prefill/vector_guard_raw.py"]
    if qpack:
        files+=["native/quantize_query_vector_raw.xpu","prefill/q_pack_vector.py"]
    return tuple(files)


def candidate(folder,n,qpack):
    """The grid times the region count must stay equal to 512."""
    old={tag:(Path(folder)/tag).read_text() for tag in targets(n,qpack)}
    new={}
    groups=512//n
    if n!=8:
        assert 512%groups==0
        f="native/cohort_vector.xpu"
        new[f]=once(old[f],"constexpr int regions_per_block = 8;",f"constexpr int regions_per_block = {n};")
        f="prefill/cohort_buckets.py"
        new[f]=once(old[f],"order[(64,)](",f"order[({groups} if vector else 64,)](")
        f="native/prefill_vector_guard.xpu"
        new[f]=change(old[f],n)
        f="prefill/vector_guard_raw.py"
        new[f]=once(old[f],"\n    _kernel()[(64,)](",f"\n    _kernel()[({groups},)](")
    if qpack:
        f="native/quantize_query_vector_raw.xpu"
        new[f]=pipe(old[f],"q",8)
        f="prefill/q_pack_vector.py"
        new[f]=once(old[f],"pack_prefill_query_vector(query,tile=512)",
                    "pack_prefill_query_vector(query,tile=2048)")
    assert new.keys()==old.keys()
    for tag,val in new.items():
        assert val!=old[tag]
        if tag.endswith(".py"):
            compile(val,tag,"exec")
    return new


def materialize(folder,n,qpack):
    for tag,val in candidate(folder,n,qpack).items():
        (folder/tag).write_bytes(val.encode())
