"""Select a disjoint slice of the existing 16-question BW1000 screen.

The host uses the unmodified container launcher and frozen vLLM worker.
Only the list of questions changes inside the container. The grade function
and each 32K prompt are returned straight from the original reader.
"""
from pathlib import Path
import sys


def select(cases, slot, count):
    assert count in (1,2) and 0 <= slot < count
    assert len(cases)==16 and {s for s,_,_ in cases}=={0}
    assert {i for _,i,_ in cases}==set(range(16))
    assert [case[2][0] for case in cases[:3]]==["hotpot","squad","lookup"]
    return cases[slot::count]


def worker():
    import pv_common
    import pv_official
    assert not Path("/unseen/panel.json").exists()
    assert all(Path(v.__file__).resolve().parent==Path.cwd() for v in (pv_common,pv_official))
    assert sys.argv[1]=="--worker"
    slot,count=map(int,sys.argv[2:4])
    del sys.argv[1:4]
    original=pv_common.read_inputs

    def subset(shards,limit,*,extra_recall=False):
        assert shards==[0] and limit==16 and not extra_recall
        cases,grade=original(shards,limit)
        return select(cases,slot,count),grade

    pv_common.read_inputs=subset
    pv_official.main()


def host():
    import argparse
    import shlex
    root=Path(__file__).resolve().parents[2]
    sys.path.insert(0,str(root/"research/bw1000_pv"))
    import runner
    import checkout_receipt
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--slot",type=int,required=True)
    p.add_argument("--count",type=int,choices=(1,2),required=True)
    p.add_argument("--ref-src",required=True,type=Path)
    p.add_argument("--gpu",required=True)
    p.add_argument("--out",required=True)
    p.add_argument("--cases",required=True)
    p.add_argument("--arm",choices=("native","bf16"),required=True)
    a=p.parse_args()
    assert 0<=a.slot<a.count
    checkout_receipt.check(a.ref_src,"bb1be271d6321ded5dea8f1c070b77fc6a4bc05d")
    assert runner.sha(a.ref_src/runner.REPLAY.relative_to(root))==runner.SHELL_HASH

    class Slice:
        def stage(self, options, commands):
            assert options.action==a.arm and not options.panel
            args=commands[options.action]
            assert args==[a.arm,"official","/work/pv_official.py","--arm",a.arm]
            args[2:3]=["/work/quality_slice.py","--worker",str(a.slot),str(a.count)]
            return "cp "+shlex.quote(str(Path(__file__).resolve()))+' "$out"/quality_slice.py\n'

    sys.argv=[str(runner.__file__),"--gpu",a.gpu,"--out",a.out,"--inputs",a.cases,
              a.arm,"--natural","--limit","16","--shards","0"]
    runner.launch(HERE=a.ref_src.resolve()/"research/bw1000_pv",study=Slice())


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    if sys.argv[1:2]==["--worker"]:
        worker()
    else:
        host()
