"""Prepare one optional issue/retirement separation variant in a private clone.

Edit the real producers *before* calling lab.sh prepare. Never run against
a shared checkout. The original symbol and full computation are retained.
"""
import argparse
from hashlib import sha256
from pathlib import Path


def modify(source, header, mode):
    assert mode in ("ordinary","pv","qk","both")
    if mode=="ordinary":
        return source,header
    assert "DEFERRED_PAIR" not in source
    source="// DEFERRED_PAIR "+mode+"\n"+source
    if mode in ("pv","both"):
        call="(step/query_parts)%PV_V_SLOTS,gains,s8,vg);"
        assert source.count(call)==2
        source=source.replace(call,call[:-2]+",step/query_parts+1<tiles);")
        args="_shared_ptr_ volatile float* gains,bool integer,float v_gain) {"
        assert header.count(args)==1
        header=header.replace(args,args[:-3]+",bool history) {")
        # Only the history, never the last tile. There are no output-ready
        # signals on earlier tiles. Each release stays within a single V.
        k=2
        first=header.index("__device__ inline void pv_burst")
        before=header[:first]
        after=header[first:]
        old="""    unlock(matrix_engine);
    __builtin_xpu_xfence();
    for(int h=0;h<n;++h) signal(p_space);
}"""
        assert after.count(old)==1
        replacement="""    unlock(matrix_engine);
    constexpr int retire = NRETIRED;
    static_assert(PV_BURST_PARTS==1 && PV_BURST==3 && PV_MAC_LEAD==0 && !PV_LOCAL &&
                  !PV_ADAPTIVE && PV_P_SLOTS>=2*retire && query_parts%retire==0,
                  "credit budget and history partition");
    const int nfold=(history && !integer) ? retire : 1;
    if ((step+1)%nfold) return;
    __builtin_xpu_xfence();
    for(int h=0;h<n*nfold;++h) signal(p_space);
}""".replace("NRETIRED",str(k))
        header=before+after.replace(old,replacement)
    if mode in ("qk","both"):
        qk="""    qk_compact(score_address(step),k_l1d+(tile%k_operand_slots)*keys*width,q_part,live);
    __builtin_xpu_xfence();
    if (q_part==query_parts-1) signal(k_operand_space);
    signal(qk_done);"""
        assert source.count(qk)==2
        alt="""    qk_compact(score_address(step),k_l1d+(tile%k_operand_slots)*keys*width,q_part,live);
    static_assert(score_slots>=3 && query_parts%2==0 && PV_MAC_LEAD==0, "paired QK credit");
    if (!(q_part&1)) return;
    __builtin_xpu_xfence();
    if (q_part==query_parts-1) signal(k_operand_space);
    signal(qk_done);
    signal(qk_done);"""
        source=source.replace(qk,alt)
    return source,header


def build(root, mode):
    files=[root/t for t in ("p800_history_640_depth3.xpu","p800_pv_pipeline.hpp")]
    a,b=[f.read_text() for f in files]
    results=modify(a,b,mode)
    for path,data in zip(files,results):
        if mode!="ordinary":
            path.write_bytes(data.encode())
        print(mode,path.name,sha256(path.read_bytes()).hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("ordinary","pv","qk","both"))
    p.add_argument("--root",type=Path,default=Path("src/lowbit_ops/backends/kunlun_p800/native"))
    opt=p.parse_args()
    build(opt.root,opt.mode)
