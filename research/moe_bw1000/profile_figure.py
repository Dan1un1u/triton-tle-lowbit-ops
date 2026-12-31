"""Make a single vector page from the checked, public aggregate files only.

python profile_figure.py evidence m140 out.pdf --font ... --bold ...
Requires ReportLab, plus two caller-supplied Chinese TrueType font faces.
"""
import argparse
import json
from pathlib import Path

import figure_study
from screening import summarize
from milestone import timings, vendor


def source(folder, prefix):
    selected = figure_study.verify(folder, prefix, "fixed")
    def get(key):
        return json.loads((folder / (prefix + key + ".json")).read_bytes())
    a = get("ab")
    b = get("ab-timing")
    x = get("op-op")
    data = get("-accounting")
    q = summarize(a)
    assert not q["natural"] and q["unit"] == "ms" and a["graph_replays"] == 127
    assert b["requests"] == a["source"] and x["study"] == a["commit"] == data["study"]
    for key, item in timings(a, b).items():
        assert data[key] == item
    arm = q["candidate"]
    assert arm == selected
    independent = vendor(x, arm.removesuffix("+cross"))
    assert data["prefill_lab"]["external_fp16"] == independent
    if prefix == "m183r" or prefix not in figure_study.LEGACY:
        wide = vendor(x, arm.removesuffix("+cross"), materialized=True)
        for stage in ("gate", "down"):
            assert wide[stage]["vendor_us"] == independent[stage]["vendor_us"]
            independent[stage+"_wide"] = wide[stage]
    assert data["prefill_lab"]["peak_relative_l2"] < 0.01
    return data, q, independent


def make(folder, prefix, destination, face, bold):
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfbase.pdfmetrics import registerFont, stringWidth
    from reportlab.lib.colors import HexColor as color
    for f, name in ((face, "Body"), (bold, "Strong")):
        registerFont(TTFont(name, str(f)))
    a, fixed, lab = source(folder, prefix)
    arms = a["arms"]
    arm = fixed["candidate"]
    base, alt = arms["s296"], arms[arm]
    ident = figure_study.label(prefix)
    p = Canvas(str(destination), pagesize=(1080, 743), invariant=1)
    p.setTitle("BW1000 MoE | S296 与 " + ident + " 的同卡测量")
    p.setAuthor("FlagOS · BW1000")
    ink, muted, grid, pos, neg = "#132F43", "#456273", "#C6D4DD", "#007261", "#B63522"

    def label(x, y, s, size=12, fill=ink, heavy=False, align="left", width=0):
        font = "Strong" if heavy else "Body"
        p.setFont(font, size)
        p.setFillColor(color(fill))
        w = stringWidth(s, font, size)
        assert not width or w <= width, (s, round(w), width)
        x -= w if align == "right" else w/2 if align == "center" else 0
        assert x >= 0 and x + w < 1080 and 0 < y < 743
        p.drawString(x, 743-y, s)

    def line(x, y, x2, y2, fill=grid, size=.7):
        p.setLineWidth(size)
        p.setStrokeColor(color(fill))
        p.line(x, 743-y, x2, 743-y2)

    def rect(x, y, w, h, fill):
        p.setFillColor(color(fill))
        p.rect(x, 743-y-h, w, h, fill=1, stroke=0)

    def num(x, y, s, fill=ink, heavy=False, size=12):
        label(x, y, s, size, fill, heavy, "right")

    def signed(val):
        return f"{val:+.2f}".replace("-", "−")

    def gain(val):
        return pos if val > 0 else neg if val < 0 else muted

    label(35, 32, "BW1000    /    Qwen3-30B-A3B-Instruct-2507    /    MoE 专项", 12, pos, True)
    num(1045, 32, f"S296   →   {ident}     ·     "+a["study"][:12], muted)
    net = fixed["wall"]["saved_ms"]
    headline="净省" if net>=0 else "增加"
    head = f"固定轨迹下整请求{headline} {abs(net):.2f} ms，Prefill 和 Decode 分段对照"
    label(35, 73, head, 24, ink, True, width=1000)
    label(35, 100, "单卡 TP=1    ·    并发 1    ·    32,768 输入    ·    128 输出    ·    8,192 分块    ·    关闭前缀缓存    ·    每请求重放 127 次 Decode 图", 12, muted)
    rect(35, 119, 1010, 100, "#EDF4F6")
    for i, (key, title) in enumerate((("prefill","Prefill"),("decode","Decode"),("wall","整请求"))):
        x = 53 + 337*i
        if i:
            line(x-18, 132, x-18, 205)
        t = fixed[key]
        v = t["saved_ms"]
        label(x, 143, title, 13, ink, True)
        verb = "净省" if v>=0 else "增加"
        num(x+298, 143, verb+f" {abs(v):.2f} ms", gain(v), True)
        label(x, 176, f'{t["s296"]:,.2f}  →  {t[arm]:,.2f} ms', 18, ink, True, width=301)
        lo, hi = t["ci95_block_ms"]
        if v < 0:
            lo,hi=-hi,-lo
        label(x, 200, f"{verb} 95% 区间    {lo:.2f} 至 {hi:.2f} ms".replace("-", "−"), 11, muted)
    line(613, 244, 613, 640)
    label(35, 260, "MoE 时间线", 17, ink, True)
    label(152, 260, "单次额外采样，各环节累计时间（ms）", 11.5, muted)
    label(634, 260, "同卡 FP16 对照", 17, ink, True)
    label(784, 260, "独立图重放（µs）", 11.5, muted)
    keys = (("prefill_ms", "Prefill   ·   192 个层块", [
        ("Post RMSNorm", "post_norm"), ("Router 和 TopK", "router topk"),
        ("专家排列", "dispatch"), ("Gate/Up 和 SwiGLU", "gate_swiglu"),
        ("整行定标与编码", "encode"), ("Down", "down"),
        ("八路归并与下层归一化", "weighted_merge_and_next_norm")]),
        ("decode_ms", "Decode   ·   127 步", [
        ("归一化与 Router", "router_norm"),("Gate/Up", "gate"),("Down 与归并", "tail"),
        ("相邻 Hidden 与 QKV", "hidden")]))
    distances=[sum(base[phase][k]-alt[phase][k] for k in terms.split())
               for phase,_,fields in keys for _,terms in fields]
    length=min(2.38,144/max(1.,max(distances)),42/max(1.,-min(distances)))
    for i, (phase, title, fields) in enumerate(keys):
        h = 292 if i==0 else 517
        label(35, h, title, 11.5, muted, True)
        for x, text in ((253, "S296"),(330, ident),(589, "净省")):
            num(x, h, text, muted, size=11.5)
        line(35, h+10, 590, h+10)
        line(384, h+15, 384, h+29+26*(len(fields)-1)+4, grid, .9)
        for row, (name, terms) in enumerate(fields):
            y = h + 30 + 26*row
            left, right = (sum(t[phase][k] for k in terms.split()) for t in (base,alt))
            d = left-right
            label(35, y, name, 12, width=165)
            num(253, y, f"{left:.2f}", muted)
            num(330, y, f"{right:.2f}")
            # One signed scale for all timeline entries, in milliseconds.
            rect(384+min(0,length*d), y-9, length*abs(d), 9, gain(d))
            num(589, y, signed(d), gain(d), abs(d)>5)
    for x, s in ((634,"计时范围"),(842,"FP16"),(924,"自研"),(1045,"加速比")):
        label(x, 292, s, 11.5, muted, align="left" if x==634 else "right")
    line(634, 302, 1045, 302)
    fields=[("gate","Gate/Up"),("swiglu","SwiGLU"),("down","Down"),
            ("moe","已知 TopK 至输出"),("routed","含 Router，原选路")]
    if "scores" in lab: fields.append(("scores","从分数起，含新 Top8"))
    if "gate_wide" in lab:
        fields[:3]=[("gate","Gate/Up · 常规"),("gate_wide","Gate/Up · 宽列"),
                    ("swiglu","SwiGLU"),("down","Down · 常规"),("down_wide","Down · 行数分档")]
    for i, (k, title) in enumerate(fields):
        v = lab[k]
        y = 321+{5:31,6:25,8:20}[len(fields)]*i
        if k=="moe":
            line(634, y-(13 if len(fields)==8 else 16), 1045, y-(13 if len(fields)==8 else 16))
        label(634, y, title, 12, width=130)
        num(842, y, f'{v["vendor_us"]:,.2f}', muted)
        num(924, y, f'{v["ours_us"]:,.2f}')
        num(1045, y, f'{v["ratio"]:.3f}×', gain(v["ratio"]-1), True)
    label(634, 483, "独立 SwiGLU 包含逐行量化和恢复到 FP16 的开销。", 12, ink, True)
    note=("最后一行使用同一 BF16 路由分数，含选路和归并，省去 Router 投影。"
          if "scores" in lab else "整模由 Gate/Up 直接产生 BF16 乘积，再按行编码给 INT8 Down。")
    label(634, 504, note, 11, muted, width=413)
    line(634, 516, 1045, 516)
    label(634, 544, "数值校验与计时边界", 13, ink, True)
    worst = 100*a["prefill_lab"]["peak_relative_l2"]
    for i,s in enumerate((f"四处真实路由的归并输出与 S296 逐位一致，最差相对 L2 为 {worst:.5f}%。",
                          "误差基准为同精度、同实现的 PyTorch，单算子时间不可直接相加。",
                          "Decode 末行含跨层的 QKV 投影，单列在 MoE 范围外。")):
        label(634, 570+22*i, s, 11, muted, width=413)
    line(35, 644, 1045, 644)
    label(35, 671, f"整请求均值取同卡交替的 {fixed['n']} 对固定轨迹。区间按相邻反序两对一组，重采样 20,000 次。自然生成与独立留出的成绩另报。", 11.5, muted)
    label(35, 695, "主图的正值表示省时，负值表示回退。时间线在计时外另采一次，不能把局部差值直接当成整请求的净收益。", 11.5, muted)
    label(35, 720, "数据    "+prefix+"ab.json    ·    "+prefix+"ab-timing.json    ·    "+prefix+"op-op.json    ·    "+prefix+"-accounting.json", 10.5, muted)
    p.showPage()
    p.save()


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("evidence", type=Path)
    ap.add_argument("prefix", type=figure_study.prefix_arg)
    ap.add_argument("target", type=Path)
    ap.add_argument("--font", type=Path, required=True)
    ap.add_argument("--bold", type=Path, required=True)
    q=ap.parse_args()
    make(q.evidence, q.prefix, q.target, q.font, q.bold)
