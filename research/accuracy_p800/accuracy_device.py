"""Resolve an idle auxiliary P800 via PCI. Output is private shell input only."""
from pathlib import Path
import re
import shlex
import subprocess
import sys


def select(index, smi, uuids, pci, reserve=3):
    devices={}
    records=smi.splitlines()
    for i,s in enumerate(records[:-1]):
        part=s.split()
        if len(part)<7 or part[2]!="P800" or not part[1].isdigit():
            continue
        card=int(part[1])
        match=re.search(r"\|\s*(\d+)MiB\s*/\s*\d+MiB",records[i+1])
        assert match and card not in devices
        devices[card]=(part[6].lower()[-12:],int(match[1]))
    if index not in devices or devices[index][1] or sum(x[1]==0 for x in devices.values())<=reserve:
        raise ValueError("Selected card not idle or free-card reserve would be exhausted")
    path=[dev for dev,addr in pci.items() if addr.lower()==devices[index][0]]
    assert len(path)==1 and re.fullmatch(r"/dev/xpu\d+",path[0])
    rows=re.findall(rf"^XPU {index}:\s+P800 .+?\(UUID:\s*([^\s)]+)\)",uuids,flags=re.M)
    assert len(rows)==1 and len(rows[0])>=10
    return dict(P800_DEVICE=path[0],P800_UUID=rows[0])


if __name__=="__main__":
    assert __debug__
    nodes={f"/dev/{dev.name}":(dev/"device").resolve(strict=True).name
           for dev in Path("/sys/class/kunlun").glob("xpu[0-9]*")}
    d=select(int(sys.argv[1]),subprocess.check_output(["xpu-smi"],text=True),
             subprocess.check_output(["xpu-smi","-L"],text=True),nodes)
    for k,val in d.items():
        print(f"export {k}={shlex.quote(val)}")
