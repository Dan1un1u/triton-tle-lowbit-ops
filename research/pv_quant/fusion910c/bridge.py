"""Use typed graph updates only after matched deterministic request crossovers.

The model, graph and number of updates are unchanged. Only argument submission
to the 48 FIA nodes moves to a typed loop. The baseline always uses arg_cache.
"""

from hashlib import sha256
import json
from pathlib import Path

from upper_mass import ORDERED_LIMIT, ORDERED_LIMIT9, ordered_tag

HERE = Path(__file__).resolve().parent
PINS = {
    "binding": "67b6fb66b87da9e30c53f4b886c2f31ff7fb88690a11fde8853c04c30798065a",
    "cpp": "baa7f3a5923cbbf1786d5df48e72ec765f30b0ef682fce6ea9287ffb8d6d7754",
}
BOUND = "30694b4e905a6b10"
BOUND9 = "4065bae9c0c24cd1"
PAIRED = {ORDERED_LIMIT: BOUND, ORDERED_LIMIT9: BOUND9}
HOST_PAIR = {
    "frozen": "arg_cache",
    "inner16": "arg_cache",
    "orbit8": "arg_cache",
    "guard": "typed",
}


def tag(x):
    from quality_matrix import policy

    x = policy(x)
    return sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()[:16]


def allowed(o):
    if not o.verified_host:
        return False
    return bool(
        o.fia
        and not o.fia_trial
        and not o.fia_stability
        and not o.fia_documents
        and o.mass_panels
        and not o.mass_pair
        and not o.projected
        and not o.host_grid
        and o.gate_math
        and o.gate_math[0] == "div"
        and o.reduction
        and o.reduction[0] == "scaled"
        and o.route_fast
        and not o.reduction_check
        and (o.free or o.trace_only or (o.part and o.arms == "guard"))
    )


def pairing(paths, board, required=ORDERED_LIMIT):
    from host_pair import analyze
    from score import read
    from workload import DIRECTIONS

    proofs = {}
    tokens = []
    for direction, path in zip(DIRECTIONS, paths):
        raw = read(path)
        row = analyze(path, board)
        assert required in PAIRED and tag(row["config"]) == required
        assert row["order"] == direction and {k: row[k] for k in PINS} == PINS
        assert row["fixed"]["equal_outputs"] == row["fixed"]["requests"] == 16
        assert row["natural"]["equal_outputs"] == row["natural"]["requests"] == 64
        codes = {}
        for pair in raw["multi"]:
            key = (pair["task"], pair["input_sha"])
            assert key not in codes
            a, b = (pair[h]["output_token_sha256"] for h in ("arg_cache", "typed"))
            assert a == b
            codes[key] = a
        tokens.append(codes)
        proofs[direction] = row["source"]
    assert len(paths) == len(set(proofs.values())) == 2
    assert tokens[0] == tokens[1] and len(tokens[0]) == 64
    return proofs


def check_config(cfg):
    proof = cfg["verified_host"]
    assert proof["build"] == PINS
    assert len(set(proof["inputs"].values())) == 2
    assert set(proof["inputs"]) == {"forward", "reverse"}
    assert cfg["fia"] == dict(source=PINS["cpp"], so=PINS["binding"], trial=False)
    assert cfg["reduction"]["kind"] == "scaled" and not cfg["reduction"]["audit"]
    assert len(bytes.fromhex(cfg["reduction"]["fast"]["pilot"])) == 32
    assert cfg["gate_math"]["variant"] == "div" and not cfg["mass_limits"]["paired"]


def check_report(data):
    from quality_matrix import signature

    check_config(data["pv"])
    assert data["host_by_arm"] == HOST_PAIR
    cfg = signature(data)
    assert tag(cfg) == PAIRED[ordered_tag(cfg)]
    for trial in data.get("retrieval", []):
        assert trial["order"] == ["guard"]
        counts = trial["host_proof"]
        assert counts == [[0, 127, 127], [1, 127, 127]]


def install(m, stage, bench, cfg, opt):
    from quality_matrix import signature
    from upper_mass import prior_signature

    assert allowed(opt)
    preset = ordered_tag(signature({"pv": cfg}))
    assert tag(signature({"pv": cfg})) == preset
    prior_signature(signature({"pv": cfg}), cfg["mass_limits"])
    assert m.digest(HERE / "fia_bind.cpp") == PINS["cpp"]
    assert m.digest(stage / "pv_fia.so") == PINS["binding"]
    cfg["verified_host"] = dict(
        build=PINS, inputs=pairing(opt.verified_host, opt.board, preset)
    )
    check_config(cfg)
    assert tag(signature({"pv": cfg})) == PAIRED[preset]
    # Preserve the stock arg_cache preflight, then identify the actual method
    # per arm. Save step counts, not the addresses of tensors or graph handles.
    key = '    report["host_modes"] = ["arg_cache"]'
    m.replace_once(bench, key, key + '\n    report["host_by_arm"] = ' + repr(HOST_PAIR))
    key = '        return metrics(row) | {"pv_workers":proofs,'
    m.replace_once(
        bench,
        key,
        """        assert host==report["host_by_arm"][mode]
        delta=[[a["rank"],b["graph_calls"]-a["graph_calls"],b["typed_steps"]-a["typed_steps"]]
               for a,b in zip(state,end,strict=True)]
        return metrics(row) | {"host_proof":delta,"pv_workers":proofs,""",
    )
    if opt.part:
        key = "                generated=pv_ids.pop(label)"
        m.replace_once(
            bench,
            key,
            key
            + """
                result["host_proof"]=[[a["rank"],b["graph_calls"]-a["graph_calls"],b["typed_steps"]-a["typed_steps"]]
                    for a,b in zip(before,after,strict=True)]
                assert result["host_proof"]==[[0,127,127],[1,127,127]]""",
        )
