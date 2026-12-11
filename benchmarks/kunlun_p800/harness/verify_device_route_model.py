import json
from pathlib import Path
from statistics import median

tag = "split-decode-query-scales-fused"
assert Path(f"{tag}.status").read_text().strip() == "0"
d = json.loads(Path("results", f"{tag}.json").read_text())
assert d["completed"] and d["effective_graph_mode"] == "FULL_DECODE_ONLY"
assert (d["input_tokens"],d["output_tokens"]) == (32768,128)
c = d["options"]
assert (c["max_num_batched_tokens"],c["tensor_parallel_size"],c["max_num_seqs"]) == (8192,1,1)
assert d["qk_pipeline_capture"] == {"fp16":96,"staged":96}
assert d["write_slot_audit"]["status"] == "ok"
assert d["bounded_route_cases"]["maximum_padding"] == 73600
assert d["bounded_route_model_audit"] == {"calls":192,"checks":192}
assert d["projection_logits"]["rows"] == 128 and d["projection_logits"]["different_logit_rows"] == 0
assert d["projection_logits"]["different_argmax_rows"] == []
rows = {arm:[] for arm in ("stock","candidate")}
for index,row in enumerate(d["samples"]):
    order = ("stock","candidate") if (index // 2) % 2 == 0 else ("candidate","stock")
    arm = order[index%2]
    assert row["projection_arm"] == arm and row["audit"]["graph_replays"] == 127
    assert row["projection"]["calls"] == {"qkv":192,"o":192,"qscale":192}
    assert row["scheduled_norm_calls"] == row["sram_norm_calls"] == 380
    assert row["mixed_sram_down"]["calls"] == row["paired_gate"]["calls"] == 192
    assert row["write_slot_checks"] == {"checks":4,"hits":188}
    assert row["bounded_routes"] == {"calls":192 if arm=="candidate" else 0,"checks":0}
    assert row["long_history_binaries"] == {"24576":"p800_history_640_depth3","32768":"p800_history_640_depth3"}
    rows[arm].append(row)
assert len(rows["stock"]) == len(rows["candidate"]) == 9
metrics = ("prefill_s","decode_s","wall_s")
official = dict(prefill_s=4.551753101870418,decode_s=2.56710333027872,wall_s=7.121889433053327)
medians = {arm:{k:median(r[k] for r in samples) for k in metrics} for arm,samples in rows.items()}
saving = {k:[1000*(a[k]-b[k]) for a,b in zip(rows["stock"],rows["candidate"],strict=True)] for k in metrics}
out = dict(medians_s=medians,speedup={k:official[k]/medians["candidate"][k] for k in metrics},
           gap_to_1_5x_ms=1000*(medians["candidate"]["wall_s"]-official["wall_s"]/1.5),
           paired_saving_ms={k:median(v) for k,v in saving.items()},
           faster_pairs={k:sum(t>0 for t in v) for k,v in saving.items()},
           minmax_saving_ms={k:[min(v),max(v)] for k,v in saving.items()},
           samples_ms=saving, route_cases=d["bounded_route_cases"], model_audit=d["bounded_route_model_audit"],
           logits=d["projection_logits"])
Path("device-route-verified-summary.json").write_text(json.dumps(out,indent=2)+"\n")
print(json.dumps(out,indent=2))

