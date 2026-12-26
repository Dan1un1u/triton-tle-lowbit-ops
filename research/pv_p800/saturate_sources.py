"""One literal substitution in each specialized K640 body, on a *fresh* private clone."""
from argparse import ArgumentParser
from pathlib import Path

STATEMENT="const float mult=127.f/(a>1.e-7f?a:1.e-7f);"


def transform(source,target):
    if target not in (127,160,192,254):
        raise ValueError("Unsupported gain")
    macro=STATEMENT.replace("127.f","PV_P_TARGET")
    if source.count(macro)==2:
        return source.replace(macro,STATEMENT.replace("127.f",str(target)+".f"))
    if source.count(STATEMENT)!=2:
        raise ValueError("Not an original K640 source")
    return source.replace(STATEMENT,STATEMENT.replace("127.f",str(target)+".f"))


if __name__=="__main__":
    a=ArgumentParser(description=__doc__)
    a.add_argument("target",type=int)
    a.add_argument("--root",type=Path,default=Path("src/lowbit_ops/backends/kunlun_p800/native"))
    o=a.parse_args()
    path=o.root/"p800_history_640_depth3.xpu"
    path.write_bytes(transform(path.read_text(),o.target).encode())
