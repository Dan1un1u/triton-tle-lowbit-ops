"""Render the LDS intervention next to same-device replay rates."""
import argparse
import json
from pathlib import Path
from statistics import fmean

import achieved
import figure_study
from milestone import combine


def derive(folder, probes):
    def get(name, root=folder):
        return json.loads((root/(name+".json")).read_bytes())
    assert figure_study.verify(folder, "m260", "fixed") == "p_duet+cross"
    a = get("m260-accounting")
    op = get("m260op-op")
    pmc = get("m260-pmc")
    decode = get("m260-dpmc")
    assert a == combine(get("m260ab"), get("m260ab-timing"), op, pmc, decode)
    roof = get("m262-op", probes)
    wave = get("m247d-op", probes)
    assert a["study"] == op["study"] and op["fixture"] == roof["fixture"]
    comp = achieved.rates(a, roof)
    checked = achieved.occupancy(op, wave)
    sweep = []
    names = {"gate":"Gate/Up 与 SwiGLU", "down":"Down", "encode":"整行编码",
             "post":"Post RMSNorm", "joint":"归并与下一层归一化"}
    for k,label in names.items():
        row = checked[k]
        original = min(map(int,row["diagnostic"]))
        lhs = str(original)
        rhs = str(36864 if k in ("gate","down") else row["release_lds"])
        times = [fmean(wave["observations"][k][v]["stock_us"]) for v in (lhs,rhs)]
        active = [row["diagnostic"][v]["waves_per_cu"] for v in (lhs,rhs)]
        sweep.append((label, int(lhs), int(rhs), row["release_lds"], times, active))
    samples = []
    for phase, keys in (("prefill", ("gate_p_duet","encode_p_duet","down_p_duet")),
                        ("decode", ("productgate","producttail"))):
        for name in keys:
            z = comp[phase][name]
            if phase == "prefill":
                raw = a["prefill_lab"]["on_device"][name]
                assert pmc["kernels"][name]["sha256"] == checked[name.split("_")[0]]["stock_sha256"]
                res = raw["resources"]
            else:
                raw = a["decode_lab"][name]
                res = raw["reported"]
            assert res["scr"] == 0
            samples.append(dict(read=raw["read_MiB"], write=raw["write_MiB"],
                                lds=res["lds"], vgpr=res["arch_vgpr"], **z))
    return a["study"], sweep, samples, comp["control"]


def draw(folder, probes, dest, face, bold):
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfbase.pdfmetrics import registerFont, stringWidth
    from reportlab.lib.colors import HexColor as color
    rev, sweep, records, controls = derive(folder, probes)
    for path, f in ((face,"Body"),(bold,"Strong")):
        registerFont(TTFont(f,str(path)))
    p = Canvas(str(dest),pagesize=(1080,743),invariant=1)
    p.setTitle("BW1000 MoE | M260 实机计数与并发对照")
    p.setAuthor("FlagOS · BW1000")
    ink, muted, grid, pos, neg = "#132F43", "#456273", "#C6D4DD", "#007261", "#B63522"

    def txt(x,y,s,size=12,c=ink,b=False,right=False,limit=None):
        font = "Strong" if b else "Body"
        width = stringWidth(s,font,size)
        left = x-width if right else x
        assert left >= 31 and left+width < 1047 and (not limit or width < limit), (s,width)
        p.setFillColor(color(c))
        p.setFont(font,size)
        p.drawString(left,743-y,s)

    def line(y):
        p.setStrokeColor(color(grid))
        p.setLineWidth(.7)
        p.line(35,743-y,1045,743-y)

    def allocation(n):
        return f"{n//1024} KiB" if n>=1024 else f"{n} B"

    def pair(x):
        return f"{x[0]:.2f}  →  {x[1]:.2f}"

    txt(35,32,"BW1000    /    Qwen3-30B-A3B-Instruct-2507    /    MoE 专项",12,pos,True)
    txt(1045,32,"S296   →   M260     ·     "+rev[:12],12,muted,right=True)
    txt(35,73,"两次投影需要较高并发，整行归约适度降低并发更快",24,ink,True)
    txt(35,100,"每组只增加动态 LDS 配额。投影与整行编码测四处真实路由，联合归并测三处。耗时取未插桩核，另用时钟探针观察在途 wave。",12,muted)
    line(116)
    txt(35,144,"同一份机器码下，增加每个工作组的 LDS 配额",15,ink,True)
    txt(1045,144,"时间降幅用绿色表示，增幅用红色表示",11.5,muted,right=True)
    txt(35,172,"Prefill 步骤",11.5,muted)
    for x,l in ((329,"每组 LDS"), (511,"在途 wave / CU"),(694,"耗时 / µs"),(938,"耗时变化"),(1044,"M260 采用")):
        txt(x,172,l,11.5,muted,right=True)
    center = 768
    p.setStrokeColor(color(grid))
    p.line(center,743-184,center,743-335)
    for i,(k,a,b,pick,time,waves) in enumerate(sweep):
        y = 204+i*31
        txt(35,y,k,12,ink,True,limit=153)
        txt(329,y,allocation(a)+"  →  "+allocation(b),12,muted,right=True)
        txt(511,y,pair(waves),12,ink,right=True)
        txt(694,y,pair(time),12,ink,right=True)
        delta = time[1]/time[0]-1
        col = pos if delta < 0 else neg
        assert -.14 < delta < .38 and (b if delta<0 else a)==pick
        wid = delta*268
        p.setFillColor(color(col))
        p.rect(min(center,center+wid),743-y+1,abs(wid),10,fill=1,stroke=0)
        txt(938,y,f"{delta:+.1%}".replace("-","−"),12,col,True,right=True)
        txt(1044,y,allocation(pick),12,ink,True,right=True)
    line(346)
    txt(35,371,"在途量按时钟覆盖的总波前时间除以全卡跨度和 80 个计算单元。探针改变了指令，因此不把它的运行时间当成原核时间。",11.5,muted)
    txt(35,395,"编码从 20 KiB 继续加到 32 KiB 就会变慢。M260 按算子分别选取配额，端到端的同图对照另见实验记录。",11.5,muted)
    line(417)
    txt(35,446,"M260 的实际计算与读写",15,ink,True)
    txt(1045,446,"Prefill 取末层 32K 尾块，Decode 取单层实机回放",11.5,muted,right=True)
    txt(35,475,"步骤",11.5,muted)
    xs = (303,435,565,686,802,912,1044)
    for x,l in zip(xs, ("耗时 / µs","读 / MiB","写 / MiB","有效 TOP/s","读写 GB/s","VGPR","LDS / 组")):
        txt(x,475,l,11.5,muted,right=True)
    for i,(key,row) in enumerate(zip(("Prefill · Gate/Up 与 SwiGLU","Prefill · 整行编码","Prefill · Down","Decode · Gate/Up","Decode · Down 与归并"),records,strict=True)):
        y = 503+i*27
        txt(35,y,key,12,ink,True,limit=190)
        rate = f'{row["useful_TOPs"]:.2f}' if "useful_TOPs" in row else "—"
        cells = (f'{row["us"]:.2f}', f'{row["read"]:.3f}', f'{row["write"]:.3f}',
                 rate,f'{row["counter_GBs"]:,.1f}',str(row["vgpr"]),allocation(row["lds"]))
        for x,s in zip(xs,cells):
            txt(x,y,s,12,ink,right=True)
    line(629)
    txt(35,656, f'同卡参照    重复 INT8 点积后归约 {controls["repeat_reduce_TOPs"]:.1f} TOP/s     ·     512 MiB 复制 {controls["copy_GBs"]:,.1f} GB/s     ·     各核 Scratch 均为零',12,pos,True)
    txt(35,683,"有效运算量只计有效路由行。读写取设备计数器与未插桩计时，VGPR 和 LDS 取实际分配粒度。计数与时延分次采集。",11.5,muted)
    txt(35,708,"复制、归约和专家层的缓存复用与读写比例不同。这里的设备速率不代表显存引脚带宽，不能把各项相加还原整层用时。",11.5,muted)
    p.showPage()
    p.save()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "probes", "dest", "face", "bold"):
        cli.add_argument(name,type=Path)
    opt = cli.parse_args()
    draw(**vars(opt))
