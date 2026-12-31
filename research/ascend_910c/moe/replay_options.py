"""Optional live Prefill layouts for dense, externally comparable operator output."""
from __future__ import annotations
from pathlib import Path

from moe_policy import PLANES,unpack_for_audit
from vector_option import resolve
from hashlib import sha256


def validate(args):
    if not (args.plane_reuse or args.blocked_vector):
        return False
    if (args.down_stripes!=4 or not args.operator_graph or args.vector!="skew256"
            or args.local_restore or args.plan_review or args.reclaim or args.bank_study
            or (args.vendor,args.fold_tp,args.subgraph) not in
                [("nz",True,None),(None,False,["route16"]) ]):
        raise ValueError("use the graph four-slice NZ replay with a matching producer and no other study")
    if args.plane_reuse is not None and args.plane_reuse not in PLANES:
        raise ValueError("unknown plane lifetime")
    return True


def vector(args,current,root=Path("/stripes")):
    if not args.blocked_vector:
        return current
    from c8_fixpipe_runtime import NativeKernel
    folder=Path(root)/"vector"
    pins={s:h for h,s in (r.split() for r in (folder/"objects.sha256").read_text().splitlines())}
    file=folder/"blocked.o"
    symbol=resolve(args.blocked_vector,file,pins[file.name])
    worker=NativeKernel(symbol,file,"aiv",48)
    assert sha256(worker.binary).hexdigest()==pins[file.name]
    return worker


def logical(args,q):
    return unpack_for_audit(q) if args.blocked_vector else q


def histogram(ids):
    """Charge the local Down for preparing even the histogram it would inherit in a model."""
    import torch
    import moe_bins
    assert ids.shape==(32768,8) and ids.dtype==torch.int32 and ids.is_contiguous()
    hist=torch.empty((48,2,128),dtype=torch.int32,device=ids.device)
    moe_bins.invoke("moe_expand","moe_prefix_match",48,ids,hist)
    return hist


def report(args):
    active=validate(args)
    if not active:
        return {}
    return dict(replay=dict(layout=args.blocked_vector,workspace=args.plane_reuse,
                            dense_output=True,histogram="from_ids" if args.vendor else "from_dispatch"))
