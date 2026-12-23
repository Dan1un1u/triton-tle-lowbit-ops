"""Capture the actual mixed path while it feeds the next layer.

This diagnostic covers a single untimed 32K document. No second Attention
call, floating continuation or additional MoE arm runs on its live states.
"""

from hashlib import sha256
from pathlib import Path
import json

import bridge
from quality_matrix import signature
from score import check_cfg, read

# Prefix flags must come from this very launch. In the pinned C8 entry,
# observe=True records that pointer after the original fallback pack ran.
SAVE = """
    if FLOW_ACTIVE:
        assert MODE == "guard" and buf is output
        target = Path("/result") / f"pv-r{rank}"
        record = target / f"served-{layer}-{context}.pt"
        assert not record.exists()
        mask = ~shared.reject_flags.cpu().bool().all(1)
        assert mask.numel() == 1024 and output.dtype == torch.bfloat16
        _capture(state, prepared, output, rank, context, layer)
        if context==32768:
            values=state.fused_rope.pv_raw.view(32768,2,128)
            torch.save(_cpu(values),target / f"value-{layer}.pt")
        torch.save(dict(layer=layer,rank=rank,context=context,arm=custom,
            binary=shared.binary_ids[custom],reject=mask),record)
"""


def install(m, stage, bench, cfg):
    assert cfg["qa_modes"] == ["guard"] and cfg["task_pack"]["count"] == 1
    bridge.check_config(cfg)
    assert not cfg.get("fusion_capture")
    worker = stage / "live_probe.py"
    cfg["trajectory_capture"] = True
    m.replace_once(
        bench,
        "                enable(engine,'flagos_select_pv',mode)",
        """                assert mode=='guard' and case==0
                enable(engine,'flagos_select_pv','flow-guard')""",
    )
    m.replace_once(
        worker,
        "def select(mode):",
        """FLOW_ACTIVE=False

def select(mode):
    global FLOW_ACTIVE
    FLOW_ACTIVE = mode=="flow-guard"
    if FLOW_ACTIVE:
        assert CFG["trajectory_capture"]
        mode="guard" """.rstrip(),
    )
    m.replace_once(
        worker,
        '        call(custom, buf, MODE == "shadow")',
        '        call(custom, buf, MODE == "shadow" or FLOW_ACTIVE)',
    )
    key = "    assert link.launches == before + 1"
    m.replace_once(worker, key, key + SAVE)


def verified(folder, other=None):
    path = Path(folder) / "c8-result.json"
    capture = read(path)
    cfg = capture["pv"]
    assert cfg["trajectory_capture"] and capture["retrieval_completed"]
    assert not cfg.get("fusion_capture") and not cfg.get("all_documents")
    board = capture["physical_board"]
    check_cfg(capture, board)
    bridge.check_report(capture)
    (row,) = capture["retrieval"]
    assert row["guard"]["calls"] == [144, 144] and row["guard"]["graph_replays"] == 127
    info = dict(
        board=board,
        signature=bridge.tag(signature(capture)),
        sample=[row[k] for k in ("dataset", "block", "index")],
        source=sha256(path.read_bytes()).hexdigest(),
        graph_steps=[p[-1] for p in row["host_proof"]],
    )
    if other is not None:
        regular = read(other)
        assert regular["retrieval_completed"] and not regular["pv"].get(
            "trajectory_capture"
        )
        check_cfg(regular, board)
        bridge.check_report(regular)
        assert signature(capture) == signature(regular)
        assert cfg["verified_host"] == regular["pv"]["verified_host"]
        (hit,) = [
            t
            for t in regular["retrieval"]
            if t["input_token_sha256"] == row["input_token_sha256"]
        ]
        assert hit["guard"] == row["guard"]
        info["matched"] = sha256(Path(other).read_bytes()).hexdigest()
        info["tokens_identical"] = True
    return cfg, info


def save_summary(root, other, path, output):
    from math import isclose, sqrt
    from layer_plan import select, proof
    from trajectory_cpu import pin

    cfg, trace = verified(root, other)
    result = read(path)
    assert result["pin"] == pin(root)
    rows = result["rows"]
    expected = {
        (r, i, c) for r in range(2) for i in range(48) for c in (16384, 24576, 32768)
    }
    assert (
        len(rows) == 288
        and {(r["rank"], r["layer"], r["context"]) for r in rows} == expected
    )
    for row in rows:
        layer, ctx = row["layer"], row["context"]
        assert row["binary"] == proof(cfg, "guard", layer, ctx)
        assert row["arm"] == select(cfg, "guard", layer, ctx)
        assert 0 <= row["rejects"] <= 1024
        for field in ("implementation", "floating_pv"):
            m = row[field]
            assert m["reference_sq"] > 0 and isclose(
                m["l2"] ** 2, m["error_sq"] / m["reference_sq"], abs_tol=1e-14
            )

    def stats(items):
        out = dict(count=len(items), rejects=sum(p["rejects"] for p in items))
        for key in ("implementation", "floating_pv"):
            z = max(items, key=lambda r: r[key]["l2"])
            assert z["implementation"]["l2"] < 0.01
            out[key] = dict(
                max=z[key]["l2"],
                at=[z[k] for k in ("rank", "layer", "context")],
                pooled=sqrt(
                    sum(x[key]["error_sq"] for x in items)
                    / sum(x[key]["reference_sq"] for x in items)
                ),
            )
        return out

    out = dict(
        trace,
        pin=result["pin"],
        result=sha256(Path(path).read_bytes()).hexdigest(),
        all=stats(rows),
        arms={
            a: stats([r for r in rows if r["arm"] == a])
            for a in sorted({r["arm"] for r in rows})
        },
    )
    Path(output).write_text(
        json.dumps(out, allow_nan=False, indent=2, sort_keys=True) + "\n"
    )
    print(out["all"])
