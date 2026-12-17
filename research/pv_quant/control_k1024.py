"""Isolated same-die replay of the archived C8 K1024 candidate. No production edits."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

ap = argparse.ArgumentParser()
ap.add_argument('--board',type=int, required=True)
board = ap.parse_args().board
assert 0<=board<=7
root = Path('/data/flagos-qwen3-int8-2507/reports')
frozen = root/'quant-attention-resume-Jt8gkS'
name = 'c8-paged-int8-pv-replay-v11'
work = Path(tempfile.mkdtemp(prefix='quant-attention-resume-pv-',dir=root))
print(work,flush=True)
for f in frozen.iterdir():
    if f.is_dir() and f.name!=name:
        (work/f.name).symlink_to(f, target_is_directory=True)
stage=work/name/'input'
shutil.copytree(frozen/name/'input',stage)
def replace(path, old, new):
    text=path.read_text()
    assert text.count(old)==1,old
    path.write_text(text.replace(old,new))
launcher=stage/'run-replay.sh'
replace(launcher,'$1==1 && $2==0 && $3==2',f'$1=={board} && $2==0 && $3=={2*board}')
replace(launcher,'proc-mem -i 1 ',f'proc-mem -i {board} ')
replace(launcher,'for device in 0 1; do','for device in 0; do')
replace(launcher,'ASCEND_VISIBLE_DEVICES=2 ',f'ASCEND_VISIBLE_DEVICES={2*board} ')
replace(stage/'bench_c8_paged_int8_pv.py','logical_die=2',f'logical_die={2*board}')
subprocess.run(['bash',str(launcher),str(work)],check=True)
