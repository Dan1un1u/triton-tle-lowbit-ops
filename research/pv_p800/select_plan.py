"""Select a build on the research checkout BEFORE running prepare."""
import argparse
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "src/lowbit_ops/backends/kunlun_p800/native"
PLANS = {"fp": 0, "arbitrary": 1, "serial": 2, "pipeline": 3,
         "no_pv": 10, "no_ew": 11, "no_pack_or_pv": 12}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=PLANS)
    p.add_argument("--no-ew", action="store_true")
    p.add_argument("--first", type=int, default=1)
    p.add_argument("--suffix", type=int, default=0)
    p.add_argument("--p-gain", type=float, default=1024.)
    p.add_argument("--v-gain", type=float, default=32.)
    p.add_argument("--ew", type=int, choices=(1, 2), default=2)
    p.add_argument("--op", type=int, choices=range(7), default=0, help="EW control. Nonzero modes are diagnostic only")
    p.add_argument("--vs", type=int, choices=(1,2), default=1)
    p.add_argument("--ps", type=int, choices=(2,3,4,6), default=2)
    p.add_argument("--guard", action="store_true")
    p.add_argument("--group-repairs", action="store_true")
    p.add_argument("--bucket-repairs",action="store_true",
                   help="Batch all affected windows, use at most six group sizes")
    p.add_argument("--early", action="store_true", help="Use the half LUT also in K384")
    p.add_argument("--evs", type=int,choices=(1,2),default=1)
    p.add_argument("--eps", type=int,choices=(2,3,4),default=2)
    p.add_argument("--dynamic",action="store_true",help="Use the measured 64-row post-EW peak for P encoding")
    p.add_argument("--adaptive",action="store_true",help="Limit the integer span using the V gain of each KV head")
    p.add_argument("--fused-gain",action="store_true",help="Read original V once via a pair of reductions")
    p.add_argument("--head",action="store_true",help="Compute a scalar V gain from the first 8K prefix, per KV head")
    p.add_argument("--count",type=int,default=0,help="Use at most this many K640 integer panels after --first. 0: no cap")
    args = p.parse_args()
    if args.count < 0 or args.first < 1 or args.v_gain > 127:
        p.error("keep tile 0 protected and the auxiliary mass column within INT8 range")
    if (args.fused_gain or args.adaptive) and not args.head:
        p.error("adaptive coverage and gain fusion require --head")
    if args.dynamic and args.name!="pipeline":
        p.error("--dynamic requires pipeline")
    if args.early and args.ew != 1:
        p.error("--early requires --ew 1")
    path = SOURCE / "p800_pv_config.hpp"
    assert args.first >= 0 and args.suffix >= 0 and 0 < args.p_gain <= 1.e30 and 0 < args.v_gain <= 1.e30
    data = path.read_text()
    for symbol, value in dict(PV_ADAPTIVE=int(args.adaptive),PV_FUSED_GAIN=int(args.fused_gain),PV_MODE=PLANS[args.name], PV_COUNT=args.count, PV_HEAD=int(args.head), PV_DYNAMIC=int(args.dynamic), PV_SHORT=int(args.early),
                              PV_EARLY_V_SLOTS=args.evs, PV_EARLY_P_SLOTS=args.eps, PV_FIRST=args.first, PV_SUFFIX=args.suffix,
                              PV_GAIN=f"{args.p_gain}f", V_GAIN=f"{args.v_gain}f", PV_TYPE=args.ew, PV_V_SLOTS=args.vs, PV_P_SLOTS=args.ps, PV_GUARD=int(args.guard), PV_REPAIRS=(2 if args.bucket_repairs else int(args.group_repairs)), PV_EW_OP=args.op, PV_NO_EW=int(args.no_ew or args.name=="no_ew")).items():
        data, count = re.subn(rf"^#define {symbol} .*$", f"#define {symbol} {value}", data, flags=re.M)
        assert count == 1, symbol
    path.write_bytes(data.encode())
    print(data)


if __name__ == "__main__":
    main()
