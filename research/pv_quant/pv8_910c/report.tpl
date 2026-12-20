<!doctype html>
<html lang="zh-Hans">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:">
<title>910C · Prefill PV 量化实验</title>
<style>
:root{color-scheme:light dark;--paper:#fff;--base:#f2f4f6;--ink:#152e40;--sub:#466173;--line:#dee5eb;--teal:#007667;--navy:#3d68bd;--warn:#be4a29;--rare:#8e4785;--grid:#edf1f5}
@media(prefers-color-scheme:dark){:root{--paper:#14232b;--base:#0c181e;--ink:#ebf6ff;--sub:#b2c9d4;--line:#334a56;--teal:#52d4c4;--navy:#9bbcff;--warn:#ff987d;--rare:#e1a4da;--grid:#233942}}
*{box-sizing:border-box}
body{margin:0;font:15px/1.65 system-ui,"Microsoft YaHei","PingFang SC",sans-serif;color:var(--ink);background:var(--base);font-variant-numeric:tabular-nums}
main{margin:auto;max-width:1140px;padding:24px 28px 48px}
header{padding:22px 0 20px}
.eyebrow{font-size:13px;color:var(--teal);letter-spacing:.08em;font-weight:650}
h1{font-size:clamp(25px,3.6vw,40px);margin:6px 0;letter-spacing:-.025em;line-height:1.32}
h2{font-size:21px;margin:4px 0 8px;line-height:1.35}
h3{font-size:17px;margin:20px 0 5px}
p{margin:5px 0}
.sub,small{color:var(--sub);font-size:13.5px}
section{background:var(--paper);border-radius:12px;margin-bottom:16px;padding:22px 24px}
.stack{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
.kpis{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin-bottom:20px}
.kpi{padding:17px 20px;border-top:3px solid var(--teal);background:var(--paper);border-radius:0 0 10px 10px}
.kpi small{display:block}.kpi b{font-size:clamp(26px,3vw,34px);line-height:1.4;font-weight:640;color:var(--ink)}
label,select{font:inherit;color:var(--ink);font-size:14px}
select{border:1px solid var(--line);padding:8px 9px;border-radius:7px;background:var(--paper)}
.row{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.grid{overflow:auto;margin:10px 0;max-width:100%}
table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px}
th,td{text-align:right;padding:9px 10px;border-bottom:1px solid var(--line)}
th{font-size:13px;font-weight:500;color:var(--sub);background:var(--base)}
td:first-child,th:first-child{text-align:left}
tr:last-child td{border-bottom:none}
td.good,.good{color:var(--teal);font-weight:620}
td.warn,.warn{color:var(--warn);font-weight:620}
.num{font-size:13px;color:var(--navy)}
.plot{margin-top:8px;min-height:245px;font:12px system-ui,"Microsoft YaHei",sans-serif}
svg{display:block;max-width:100%;color:var(--sub)}
.rule{stroke:var(--line);stroke-width:1}
.threshold{stroke:var(--warn);stroke-dasharray:4 4;stroke-width:1.25}
.pt{fill:var(--teal)}.pt.alt{fill:var(--navy)}.pt.fail{fill:var(--warn)}
.axis{fill:var(--sub)}
.focus{stroke:var(--sub);stroke-dasharray:3 3}
.note{color:var(--sub);border-left:3px solid var(--line);padding:2px 12px;margin-top:13px;font-size:14px}
.box{background:var(--base);padding:9px 14px;border-radius:6px;margin:12px 0}
a{color:var(--navy);text-underline-offset:.2em}
.line{display:grid;grid-template-columns:minmax(165px,1.6fr) minmax(80px,4fr) minmax(85px,1fr);align-items:center;gap:12px;margin:11px 0;font-size:14px}
.line b{font-weight:600;text-align:right}
.track{height:13px;background:var(--grid);overflow:hidden;border-radius:2px}
.bar{height:100%;background:var(--teal)}
.bar.over{background:var(--warn)}
.tag{border:1px solid var(--line);font-size:12px;padding:2px 8px;border-radius:12px;color:var(--sub)}
input[type=range]{accent-color:var(--teal);width:140px}
summary{font-size:16px;font-weight:620;cursor:pointer}
footer{padding:7px 0}
@media(max-width:740px){main{padding:10px 12px 25px}section{padding:16px 13px}.kpis{grid-template-columns:1fr;gap:8px}.kpi{padding:10px 14px}.kpi b{display:block}.line{grid-template-columns:1fr auto;gap:1px 4px}.track{grid-row:2;grid-column:1/-1}select{max-width:100%;min-height:42px}.plot{font-size:11px}h2{font-size:19px}.stack{gap:4px}table{font-size:13px}}
@media print{:root{--base:#fff;--paper:#fff;--ink:#172734;--sub:#344e5c;--line:#ccc;--teal:#006555;--navy:#234780;--warn:#962819}main{padding:0}section{break-inside:avoid;margin:12px 0;padding:8px 0}.grid{overflow:visible}table,th{font-size:11px}th,td{padding:5px}.kpi{padding:7px}*{print-color-adjust:exact}}
</style>
</head>
<body>
<main>
<header>
<div class="eyebrow">昇腾 910C　/　Qwen3-30B-A3B-Instruct-2507　/　Prefill Attention</div>
<h1>长上下文 PV 量化 · 近六页保留余量</h1>
<p id="hardware" class="sub"></p>
</header>
<div id="kpis" class="kpis"></div>
<section>
<div class="stack"><h2>整模节省的时间</h2><label>请求　<select id="traj"><option value="fixed">归档性能请求 · 16 对</option><option value="tasks">长文自由生成 · 387 对</option></select></label></div>
<div id="model" class="grid"></div>
<p class="sub" id="mNote"></p>
<p class="note">C8 和新方案在同一引擎交替运行。二者共用 W8A8 投影、INT8 QK、KV 缓存与 Decode，差别集中在 Prefill 的 PV。原始 BF16 整模在同板另起进程，只用于观察整体部署效果。</p>
<h3>8K 新查询的 Attention 图重放</h3>
<div class="row"><label>计时范围　<select id="boundary"><option value="update">从 KV 写页到输出</option><option value="ready">输入就绪到输出</option></select></label><span class="tag">单 die · 每项 60 对</span></div>
<div id="op" class="grid"></div>
<p class="sub" id="opNote"></p>
<div id="matched" hidden>
<h3>32K 尾块 · 早期快版与新方案同场轮换</h3>
<div id="matchedTable" class="grid"></div>
<p id="matchedNote" class="sub"></p>
</div>
</section>
<section>
<h2>误差是否集中在少数层</h2>
<div class="row">
<label>输入　<select id="fixture"><option value="service">387 道长文</option><option value="articles">开发长文</option><option value="archive">归档性能请求</option></select></label>
<label>总 KV　<select id="context"><option value="32768">32K</option><option value="24576">24K</option><option value="16384">16K</option></select></label>
<label>指标　<select id="metric"></select></label>
</div>
<p class="box" id="agg" aria-live="polite"></p>
<div id="plot" class="plot"></div>
<div class="stack"><label class="row">查看层　<input id="layer" type="range" min="0" max="47" step="1"></label><span id="detail"></span></div>
<p class="note" id="scope"></p>
<div id="coverage" class="grid"></div>
<p id="guard" class="sub"></p>
<p class="sub">每份输出为 8,192 × 16 × 128 个元素。全局 L2 等于所有平方误差之和除以所有参考平方和后再开方。每份张量另算一次相对 L2。逐层比较时冻结上游，候选结果不传入下一层。</p>
</section>
<section>
<div class="stack"><h2>下游答题结果</h2><label>范围　<select id="subset"><option value="all">387 题</option><option value="holdout">排除先导测试的 384 题</option></select></label></div>
<div id="score" class="grid"></div>
<p class="sub" id="scoreFoot"></p>
<div id="repBox"><h3>颠倒先后顺序后，结果是否稳定</h3><div id="repeated" class="grid"></div><p class="sub" id="repNote"></p></div>
<p class="note">从 LongBench v2 选出经 Qwen 分词后不少于 32K 的题，保留前后各 16K。三组独立贪心生成 128 个 token，按第一个结束标记截取答案。按题配对重采样 5,000 次。区间跨过零时，不能据此证明统计等效。</p>
</section>
<section id="abWrap">
<div class="stack"><h2>哪些处理让误差下降</h2><span class="tag">开发长文 · 32K 尾块</span></div>
<p class="sub">每层每个 rank 均匀抽取 192 行，使用所有 16 个头。对同一份冻结 C8 输出计算全局相对 L2。以下逐项去掉机制的对照在 CPU 重算。</p>
<div id="bars"></div>
<p class="sub" id="abNote"></p>
</section>
<section>
<h2>主核里哪些流水发生了变化</h2>
<div class="grid" id="profile"></div>
<p class="sub">32K 尾块、rank 0。主核单独采集各硬件流水的活跃时间，多个单元会重叠运行。这些数无法相加得到墙钟时延。整段性能以最上方的图计时为准。</p>
</section>
<section><details><summary>计算规则与数据来源</summary>
<p>首个 8K 沿用冻结路径。16K、24K 和 32K 三个分块，每次处理 8K 新查询。Q、K 与 V 沿用 C8 的 INT8 码。分数按每行每 512 个键缩放，前两个位置单独保留浮点权重，历史页对 V 中心化，每个 P 主码占一字节。16K 段的最近三页、24K 和 32K 段的最近六页用原 V 码和第二个有符号余量字节，在 Cube 上再算一次 INT8 点积。分母使用 P 取整前的权重和，最后恢复中心并输出 BF16。</p>
<p>单算子回放两份 TP 输入。整模使用相同的 arg_cache 与 pipe8，外层调度预算 32K。图模式 FULL_DECODE_ONLY，每个 rank 重放 127 步。下游分析与逐层核验均不使用题目标签来决定回退。</p>
<p>数据来自同板实测和独立 PyTorch 重算。任务资料见 <a href="https://longbench2.github.io/">LongBench v2</a>、<a href="https://huggingface.co/datasets/zai-org/LongBench-v2/blob/main/data.json">数据集</a>、<a href="https://github.com/THUDM/LongBench/blob/main/pred.py">提示与评分程序</a>。本地固定 32K 的评估有独立的取样和生成限制，不能直接用于榜单排名。</p>
</details></section>
<footer class="sub">表内的时间单位均为 ms，加速比取两组中位数之比。</footer>
</main>
<script type="application/json" id="bundle">__REPORT__</script>
<script>
"use strict";
const $=id=>document.getElementById(id), data=JSON.parse($("bundle").textContent), a=data.audit,t=a.tasks;
const num=(n,k=2)=>Number(n).toFixed(k),signed=(n,k=2)=>(n>0?"+":"")+num(n,k),pct=(v,k=3)=>num(v*100,k)+"%",speed=v=>num(v,3)+"×",bracket=(list,k=2)=>"["+list.map(v=>num(v,k)).join(", ")+"]";
const table=(id,cols,rows)=>{$(id).innerHTML="<table><thead><tr>"+cols.map(c=>"<th>"+c+"</th>").join("")+"</tr></thead><tbody>"+rows.map(row=>"<tr>"+row.map(c=>"<td>"+c+"</td>").join("")+"</tr>").join("")+"</tbody></table>"};
const fmt=(v,d=2)=>'<span class="'+(v>0?"good":v<0?"warn":"")+'">'+signed(v,d)+'</span>';
const bestCount=t.audit.below+'/'+t.audit.count;
$("hardware").textContent="板 "+data.board+" · die "+data.dies.join(" / ")+" · TP 2 · 单请求 · 32,768 输入 / 128 输出 · vLLM "+data.version+" · FULL_DECODE_ONLY";
const card=(label,value,sub)=>'<div class="kpi"><small>'+label+'</small><b>'+value+'</b><small>'+sub+'</small></div>';
$("kpis").innerHTML=card("固定轨迹 · 整模 Prefill 加速比",speed(a.full.prefill_ms.speedup),"相对 C8，净省 "+num(a.full.prefill_ms.delta_ms,1)+" ms")+
card("长文 · 相对 C8 的全局 L2",pct(t.audit.global_l2),"单份最高 "+pct(t.audit.worst)+"，"+bestCount+" 低于 1%")+
(t.repeat?card("长文 · 两轮平均正确率差",signed(100*t.repeat.overall.c8.delta,2)+" 个百分点","新方案 "+pct(t.repeat.overall.c8.candidate_rate,2)+"，C8 "+pct(t.repeat.overall.c8.control_rate,2)):card("长文 · 答对题数的差值",signed(t.overall.wins-t.overall.losses,0)+" 题","新方案 "+t.overall.pv8+" 题，C8 "+t.overall.baseline+" 题"));
function model(){
 const fixed=$("traj").value==="fixed",q=data.model[$("traj").value];
 table("model",["阶段","原始 BF16","冻结 C8","新方案","相对 C8","配对净省中位数 [95% 区间]","更快轮数"],q.map((z,i)=>[
 ["Prefill","Decode","整请求"][i],z.bf16_ms==null?"—":num(z.bf16_ms),num(z.baseline_ms),num(z.candidate_ms),speed(z.speedup),
 fmt(z.paired_median_ms)+" "+bracket(z.paired_median_95_ms),z.wins+"/"+z.rounds]));
 $("mNote").textContent=(fixed?"归档输入使用固定伪随机 token，输出轨迹相同。预热 2 对，正式运行 16 对。":"每题前后各取 16K，自由生成。W8A8 为首轮成对计时。原始 BF16 仅列不与 CPU 对拍并发的第二轮。配对区间按题抽样。")+" 各阶段分别取中位数，整请求另含框架开销。";
}
function op(){
 const kind=$("boundary").value,rows=[];
 for(let c of [16384,32768])for(let r of [0,1]){
  const k=c+"/"+r+"/"+kind+"/",x=a.op[k+"c8"],y=a.op[k+"cann"];
  rows.push([c/1024+"K",r,y?num(y.baseline_ms,3):"—",num(x.baseline_ms,3),num(x.candidate_ms,3),speed(x.speedup),y?speed(y.speedup):"—",x.wins+"/"+x.rounds])
 }
 table("op",["总 KV","输入 rank","CANN FP16","C8","新方案","相对 C8","相对 CANN","更快于 C8"],rows);
 $("opNote").textContent=(kind==="update"?"包含 KV 写页、Q 与 V 准备、主核、检测及回退。":"两边提前准备好输入，保留主核、检测及回退。")+" 同一 die 分别回放两个 rank 的输入。16K 未单测 CANN，24K 在整模逐层回放中单列。";
 if(data.matched){
   const stages=[data.matched["0"],data.matched["1"]],b=kind==="update"?"times":"ready";
   const records=[["cann","厂商 FP16"],["s8","冻结 C8"],["probe","固定倍率探针"],["three","保护近三页"],["pv8","长段保护近六页"]].map(([k,label])=>{
     return [label,...stages.map(q=>num(q[b].median_ms[k],3)),...stages.map(q=>k==="cann"?"—":pct(q.l2[k],4)),...stages.map(q=>speed(q[b].median_ms.s8/q[b].median_ms[k]))];
   });
   $("matched").hidden=false;
   table("matchedTable",["路径","rank 0 · ms","rank 1 · ms","对 C8 误差 · 0","对 C8 误差 · 1","对 C8 速度 · 0","对 C8 速度 · 1"],records);
   $("matchedNote").textContent="同一层、同一输入和同一进程，五个版本每轮轮换顺序，共 60 轮。六页版相对早期固定倍率探针为 "+stages.map(q=>speed(q[b].compared_to.probe.speedup)).join(" / ")+"。误差为完整输出的相对 L2。固定倍率探针只测单算子。";
 }
}
function scores(){
 const hold=$("subset").value==="holdout",x=t[hold?"holdout":"overall"],y=t[hold?"holdout_original":"against_original"];
 table("score",["对照","首轮答对","新方案首轮答对","新答对 / 新答错","正确率差（百分点）","配对 95% 区间"],[x,y].map((r,i)=>[i?"原始 BF16":"冻结 C8",r.baseline+" / "+r.n+" · "+pct(r.baseline/r.n,1),r.pv8+" / "+r.n+" · "+pct(r.pv8/r.n,1),r.wins+" / "+r.losses,fmt(r.delta*100),bracket(r.bootstrap95.map(x=>100*x))]));
 $("repBox").hidden=!t.repeat;
 if(t.repeat){
  const r=t.repeat[hold?"holdout":"overall"],flips=r.c8.repeat_flips;
  table("repeated",["对照","第二轮答对","新方案第二轮答对","两轮平均正确率","新方案平均正确率","平均差（百分点）","配对 95% 区间"],["c8","bf16"].map((k,i)=>{
   const v=r[k],j=r.second[k];return [i?"原始 BF16":"冻结 C8",j.baseline+" / "+v.n,j.pv8+" / "+v.n,pct(v.control_rate,2),pct(v.candidate_rate,2),fmt(v.delta*100),bracket(v.bootstrap95.map(x=>x*100))]
  }));
  $("repNote").textContent="同一版本在两轮中的正误发生变化，原始 BF16、C8 和新方案分别有 "+[flips.bf16,flips.c8,flips.pv8].join("、")+" 道题。两轮在同一题上先取平均再重采样，样本量仍为 "+x.n+"。";
 }
 $("scoreFoot").textContent="未识别到有效选项按答错计。原始 BF16、C8 和新方案分别有 "+[y.missing[0],x.missing[0],x.missing[1]].join("、")+" 例。"+(hold?" 其中 3 道先前用于排查误差的题已排除。":"");
}
let points=[],metric="",bounds=null;
const sev={median:"每层中位数",p95:"每层第 95 百分位",maximum:"每层最大值",pooled:"每层全局 L2"};
const ref={vs_c8:"相对冻结 C8",contract:"同实现 PyTorch",fixed:"相同 QK 与缓存 V 的浮点 PV",archive_full:"C8 相对全浮点参考",full:"新方案相对全浮点参考"};
function options(){
 const svc=$("fixture").value==="service",q=svc?sev:ref;
 $("metric").replaceChildren(...Object.entries(q).map(([k,v])=>new Option(v,k)));
 $("metric").value=svc?"maximum":"vs_c8";change();
}
function change(){
 const src=$("fixture").value, c=+$("context").value, svc=src==="service";
 metric=$("metric").value;
 points=(svc?data.records:data.samples[src]).filter(x=>x.context===c);
 const max=points.reduce((m,q)=>q[metric]>m[metric]?q:m);
 $("layer").value=max.layer;
 const info=svc?t.per_context[c]:(src==="articles"?a.articles:a).layers[c][metric];
 $("agg").innerHTML=(svc?"387 题 · ":"")+"96 个层与 rank 组合。全局 L2 <b>"+pct(info.global_l2)+"</b>，最大单份 <b>"+pct(info.worst)+"</b>。"+(metric.includes("full")?"":("低于 1% 的有 <b>"+info.below+"/"+info.count+"</b> 份。"));
 $("scope").textContent=svc?"每个点汇总同一层与 rank 在 387 道题中的误差。圆点代表 rank 0，方点代表 rank 1。选择上方指标或滑动查看单层。":
  "每个点对应一份完整输出。圆点代表 rank 0，方点代表 rank 1。"+(metric.includes("full")?"全浮点参考使用量化前 Q、K、V，包含原有 QK 与缓存误差。此项不使用 PV 增量的 1% 门槛。":metric==="contract"?"从实际量化码按相同数值规则重算，检查实现偏差。":metric==="fixed"?"使用相同的 QK 分数与反量化 V，Softmax 和乘加在 FP32 上重算。":"C8 和候选共用上游输入，比较从 P 处理到输出的净变化。");
 $("guard").hidden=!svc;
 $("guard").textContent="整套长文共 "+(t.audit.count*1024).toLocaleString("en-US")+" 个查询块，候选重算 "+t.rejections.toLocaleString("en-US")+" 个。"+(t.flag_changes?("两路有 "+t.flag_changes+" 个半块的标记不同。对所有差异另用冻结路径强制重算，逐项核对回退输出。表中 L2 仍使用原始输出。"):"全部回退标记一致。");
 const per=svc?t.per_context:(src==="articles"?a.articles:a).layers;
 table("coverage",["总 KV","份数","全局 L2","单份中位数","单份最大值",metric.includes("full")?"用途":"低于 1%"],[16384,24576,32768].map(n=>{
  const q=svc?per[n]:per[n][metric];return [n/1024+"K",q.count,pct(q.global_l2),pct(q.median),pct(q.worst),metric.includes("full")?"诊断":q.below+"/"+q.count]
 }));
 draw();
}
function draw(){
 const wrap=$("plot"),W=wrap.clientWidth,H=250,L=57,R=W-13,B=H-28,T=18;
 if(W<100||!points.length)return;
 const cutoff=!metric.includes("full");
 const high=Math.max(cutoff ? .0105:0,...points.map(q=>q[metric]*1.08));
 const n=high<.025?.0025:high<.10 ? .01:.05,M=Math.ceil(high/n)*n;
 const X=x=>L+(R-L)*x/47,Y=y=>B-(B-T)*y/M;
 let s='<svg width="'+W+'" height="'+H+'" role="img" aria-label="每层两个 rank 的误差。下方可逐层查看数值。">';
 function tx(x,y,text,anc="end",cls="axis"){s+='<text class="'+cls+'" x="'+x+'" y="'+y+'" text-anchor="'+anc+'">'+text+'</text>'}
 function line(x1,y1,x2,y2,cls){s+='<line x1="'+x1+'" y1="'+y1+'" x2="'+x2+'" y2="'+y2+'" class="'+cls+'"/>'}
 let step=n*Math.ceil(M/n/6);
 for(let y=0;y<M+1e-9;y+=step){line(L,Y(y),R,Y(y),"rule");tx(L-6,Y(y)+4,pct(y,n<.01?2:0))}
 if(cutoff)line(L,Y(.01),R,Y(.01),"threshold");
 for(let i of W<500?[0,12,24,36,47]:[0,6,12,18,24,30,36,42,47])tx(X(i),B+19,i,"middle");
 const focus=+$("layer").value;
 line(X(focus),T,X(focus),B,"focus");
 for(const p of points){
  const v=p[metric],x=X(p.layer),y=Y(v),radius=p.layer===focus?4.6:3.1;
  const style=' class="pt'+(p.rank?" alt":"")+(cutoff&&v>=.01?" fail":"")+'"';
  s+=p.rank?'<rect x="'+(x-radius)+'" y="'+(y-radius)+'" width="'+(2*radius)+'" height="'+(2*radius)+'"'+style+'/>':'<circle cx="'+x+'" cy="'+y+'" r="'+radius+'"'+style+'/>';
 }
 wrap.innerHTML=s+"</svg>";bounds=[L,R];
 $("detail").textContent="第 "+focus+" 层　"+points.filter(p=>p.layer===focus).sort((u,v)=>u.rank-v.rank).map(p=>(p.rank?"■ 1　":"● 0　")+pct(p[metric],4)).join("　　 ");
}
function profile(){
 const p=data.profile,ref=p.s8.direct,exp=p.pv8.direct;
 const metrics={"Duration(us)":"主核墙钟","aic_mac_time(us)":"Cube 矩阵计算","aiv_vec_time(us)":"Vector 计算","aiv_scalar_time(us)":"Vector 标量控制","aic_fixpipe_time(us)":"Cube 写回","aic_mte2_time(us)":"Cube 读入","aiv_mte2_time(us)":"Vector 读入","aiv_mte3_time(us)":"Vector 写出"};
 table("profile",["流水","C8","新方案","减少的活跃时间","变化"],Object.entries(metrics).map(([k,v])=>[v,num(ref[k]/1000,3),num(exp[k]/1000,3),fmt((ref[k]-exp[k])/1000,3),signed(100*(exp[k]/ref[k]-1),1)+"%"]));
}
function bars(){
 if(!a.articles){$("abWrap").hidden=true;$("fixture").querySelector('[value=articles]').remove();return}
 const z=a.articles.ablation, variants={page:"单页定标",no_anchors:"去掉开头两位置保护",no_digits:"去掉近六页余量码",first_recent:"去掉历史 V 中心化",all:"三种机制同时保留",real_pv8:"实机输出"};
 const peak=Math.max(...Object.keys(variants).map(k=>z[k].global_l2));
 $("bars").innerHTML=Object.keys(variants).map(k=>{
  let x=z[k].global_l2;
  return '<div class="line"><span>'+variants[k]+'</span><div class="track"><div class="bar'+(x>=.01?' over':'')+'" style="width:'+num(x/peak*100,2)+'%"></div></div><b>'+pct(x)+'</b></div>';
 }).join("");
 $("abNote").textContent="只替换 V 的受控比较中，保留首位置和最近 4 个位置时，全局相对 L2 为 "+pct(z.one_v_only.global_l2)+"。再保护第 2 个位置后降为 "+pct(z.two_v_only.global_l2)+"。两者均使用同一份浮点概率与解码后的缓存 V 作参考。";
}
$("traj").onchange=model;$("boundary").onchange=op;$("subset").onchange=scores;
$("fixture").onchange=options;$("context").onchange=change;$("metric").onchange=change;
$("layer").oninput=draw;$("plot").onclick=event=>{
 if(bounds){const [L,R]=bounds;$("layer").value=Math.max(0,Math.min(47,Math.round(47*(event.clientX-$("plot").getBoundingClientRect().left-L)/(R-L))));draw()}
};
model();op();scores();profile();bars();options();new ResizeObserver(draw).observe($("plot"));
</script>
</body>
</html>
