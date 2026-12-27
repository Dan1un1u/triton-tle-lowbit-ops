"""Use the frozen mcc invocation with named, explicit scheduling options."""
import argparse
import hashlib
import json
from pathlib import Path
import os
import subprocess
import sys


VENDOR = ["opt-level=1","load-store-opt=1","fold-global-ldst=1",
          "load-cluster-mutation=1","store-cluster-mutation=1","memory-sched-mutation=1",
          "alloc-shared-memory-from-zero=1"]
OPTIONS = dict(mc0=[],mc1=VENDOR,mc2=["enable-int-hidden=1"],
               mc3=["combine-fadd-with-burst=1","combine-instr-with-burst=1","combine-fop-instr=1"],
               mc4=["fop-reorder-scheduling=1","enable-postra-sched=1"],
               mc5=["enable-max-ilp-scheduling-strategy=1"],
               mc6=["minreg=1","minreg-sched-forced=1"],
               mc7=["combine-instr-with-burst=0","combine-fadd-with-burst=0"],
               mc8=["enable-high-latency-schedule=1","enable-clustered-low-occupancy-reschedule=1"],
               mc9=["enable-high-latency-schedule=0"])


def compile_one(work,name):
    root=Path(os.environ.get('FLAGOS_S5000_ROOT','/data/flagos-qwen3-s5000'))
    b=Path(__file__).resolve().parents[2]/'backends/mthreads_s5000'
    tools=b/'tools'
    script=tools/'history.sh'
    assert hashlib.sha256(script.read_bytes()).hexdigest()=='dc6bf85a43d26bd7f9915319adbb2ed5e83ee9bfce737048873d34a0e2f93646'
    vendor=Path(os.environ.get('S5000_MUTLASS',root/'baselines/qwen3-30b-s5000-20261206/history-mutlass'))
    im=json.loads((b/'baselines/qwen3-30b-20261206/runtime-lock.json').read_text())['image']['id']
    flags=[x for x in name.split('-') if x in OPTIONS]
    assert len(set(flags))==len(flags)>0
    base="-".join(x for x in name.split('-') if x not in flags)
    out=(work/name).resolve()
    assert work.resolve()==out.parent and base.startswith(('fp-','e4-')) and not out.exists()
    subprocess.run(['bash',str(script),'prepare',str(out)],check=True)
    subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('generate.py')),str(out),base],check=True)
    subprocess.run(['sha256sum','-c',str(tools/'history-headers.sha256')],check=True,cwd=vendor)
    args=[w for flag in flags for key in OPTIONS[flag] for w in ('-mllvm','-mtgpu-'+key)]
    script=script.read_text()
    cmd=script[script.index('mcc -D'):script.index(" -lmusart'")].replace('\\\n',' ').split()+['-lmusart']+args
    meta=dict(variant=name,base=base,compiler_command=cmd)
    (out/'recipe.json').write_text(json.dumps(meta))
    with (out/'build.log').open('x') as log:
        subprocess.run(['docker','run','--rm','--pull=never','--network','none',
                        '-v',f'{out}:/work','-v',f'{vendor}:/vendor:ro','-w','/work',
                        '--entrypoint',cmd[0],im,*cmd[1:]],stdout=log,stderr=subprocess.STDOUT,check=True)
    subprocess.run([sys.executable,str(tools/'history_build.py'),str(out)],check=True)
    print("built",name,hashlib.sha256((out/'candidate.so').read_bytes()).hexdigest()[:12],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('work',type=Path)
    p.add_argument('name')
    a=p.parse_args()
    compile_one(a.work,a.name)
