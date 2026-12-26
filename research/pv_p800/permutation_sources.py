"""Create two separate TLE page reader controls next to a prepared replay.

The reader is the production program up to its LM-to-GM destinations. Only
the 24 eligible K640 panels can be permuted. Per-token control loses the
four-row burst. The four-row control keeps it. Never write to physical KV.
"""
from pathlib import Path
import argparse


def update(s,old,new):
    assert s.count(old)==1, old
    return s.replace(old,new)


def build(root,unit):
    assert unit in (1,4)
    label=f"reorder{unit}"
    native=(root/"expand_paged_kv_tle.xpu").read_text()
    stub=(root/"expand_paged_kv_payload.py").read_text()
    caller=(root/"expand_paged_kv.py").read_text()
    native=update(native,"    int k_code_stride) {",
       "    int k_code_stride, _global_ptr_ const int* positions) {")
    native=update(native,"        const bool in_tail=token>=causal_start;","""        const bool in_tail=token>=causal_start;
        constexpr int move=@;
        static_assert(panel==4 && panel%move==0,"four-token burst");
        __local__ __attribute__((aligned(64))) int destinations[panel];
        const bool permute=live && token>=640 && token<16000;
        if(permute) GM2LM_ASYNC(positions+head*active+token,destinations,sizeof(destinations));""".replace("@",str(unit)))
    native=update(native,
        "            LM2GM_ASYNC(key_codes,k_result+(head*active+token)*code_words,sizeof(key_codes));",
        """            if (permute) {
                for(int j=0;j<panel;j+=move) {
                    LM2GM_ASYNC(key_codes+j*code_words,
                        k_result+(head*active+destinations[j])*code_words,move*code_words*4);
                }
            } else LM2GM_ASYNC(key_codes,k_result+(head*active+token)*code_words,sizeof(key_codes));""")
    native=update(native,"""        if(live) {
            const int index=head*active+token;""",
        """        if(permute) {
            for(int j=0;j<panel;j+=move) {
                const int index=head*active+destinations[j];
                LM2GM_ASYNC(key_scale+j,k_steps+index,move*4);
                LM2GM_ASYNC(value_scale+j,v_steps+index,move*4);
                LM2GM_ASYNC(bf16_values+j*value_words,v_bf16+index*value_words,move*value_words*4);
                LM2GM_ASYNC(dense+j*pv_words,history+(head*padded+destinations[j])*pv_words,move*pv_words*4);
            }
        } else if(live) {
            const int index=head*active+token;""")
    native=update(native,"        LM2GM_ASYNC(dense,history+","        if (!permute) LM2GM_ASYNC(dense,history+")
    stub=update(stub,"kc,kr,kc_stride):","kc,kr,kc_stride,order):")
    caller=update(caller,"Causal,Kc,Kr,","Causal,Kc,Kr,Order,")
    caller=update(caller,"tl.full((),KcStride,tl.int32),","tl.full((),KcStride,tl.int32),Order,")
    caller=update(caller,"history,causal,keys):","history,causal,keys,order):")
    caller=update(caller,"kpages.codes,keys,pages,","kpages.codes,keys,order,pages,")
    for text,suffix in ((native,"_tle.xpu"),(stub,"_payload.py"),(caller,".py")):
        dst=root/(label+suffix)
        s=text.replace("expand_paged_kv",label).replace("read_kv_pages","read_pages_"+label)
        if dst.exists():
            assert dst.read_bytes()==s.encode()
        else:
            dst.write_bytes(s.encode())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    a=p.parse_args()
    assert (a.root/"p800_pv_config.hpp").is_file()
    for unit in [1,4]:
        build(a.root,unit)
