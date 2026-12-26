"""Materialize a diagnostic sibling of the protected-tile implementation.

The production driver, module names, weights and captured planes stay intact.
Each logical 128-row repair can issue two 64-row tasks sharing segment slots.
The sparse and causal tests still use the full unmodified 512-query window.
"""
from pathlib import Path
from argparse import ArgumentParser


def substitute(text, old, new):
    assert text.count(old)==1,old
    return text.replace(old,new)


def emit(root):
    repaired=(root/"pv_repair.py").read_text()
    setup=[
        ("    q0 = block*BQ", """    qbank = tl.program_id(0)
    q0 = block*128+qbank*BQ"""),
        ("    b = (lane*SEGMENTS+seg)*BQ","    b = (lane*SEGMENTS+seg)*128+qbank*BQ"),
        ("(block%4)*2+(block%4)//2+1","(q0%512//BQ)*2+(q0%512)//256+1"),
        ("(block%4)+1","q0%512//BQ+1"),
        ("(BQ,128),(1,0)),mat)","(BQ,128),(1,0)),mat.to(Num.dtype.element_ty))"),
        ("key_rows=256, thin=False","key_rows=256, thin=False, qrows=128, use_mask=True"),
        ("    assert key_rows in", "    assert qrows in (64,128)\n    assert key_rows in"),
        ("_prefill_mask_bank(q.device,stream,128,key_rows,512)", "_prefill_mask_bank(q.device,stream,qrows,key_rows,512)"),
        ("grouped_recompute[(1,size,split)]","grouped_recompute[(128//qrows,size,split)]"),
        ("split,128,key_rows,**opts","split,qrows,key_rows,**opts"),
        ("from pv_reduction import scatter","from pv_variant_reduce import scatter"),
    ]
    for a,b in setup:
        repaired=substitute(repaired,a,b)
    (root/"pv_variant_repair.py").write_text(repaired)
    scatter=(root/"pv_reduction.py").read_text()
    scatter=substitute(scatter,"split in (32,64,96,128)","split in (16,32,48,64,96,128)")
    scatter=substitute(scatter,"cols in (32,64,128)","cols in (32,64,128,256,512)")
    (root/"pv_variant_reduce.py").write_text(scatter)
    probe=(root/"reduction_probe.py").read_text()
    for a,b in [
        ("from pv_repair import grouped","from pv_variant_repair import grouped"),
        ("from pv_reduction import scatter","from pv_variant_reduce import scatter"),
        ("reduce_cols=0 if (args.wide or args.thin) else d", "reduce_cols=0 if args.thin else (128 if args.wide else d)"),
        ("key_rows=512 if args.wide else 256,thin=args.thin","key_rows=512 if args.wide else 256,thin=args.thin,qrows=args.query"),
        ('p.add_argument("--wide",','p.add_argument("--query",type=int,choices=(64,128),default=128)\n    p.add_argument("--wide",'),
        ("wide=a.wide,thin=a.thin", "wide=a.wide,thin=a.thin,query=a.query"),
        ("if i<96:", "if i<192:"),
    ]:
        probe=substitute(probe,a,b)
    (root/"width_trial.py").write_text(probe)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("staged",type=Path)
    emit(p.parse_args().staged)
