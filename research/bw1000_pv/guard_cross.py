"""Untimed two-by-two check of guard rules and input trajectories in real vLLM.

Only the selected primary result is returned to vLLM. At the exact same
attention call, reuse its actual integer query, physical K/V and page table,
run both policies on separate scratch and compare with live BF16 outputs.
"""

import argparse
import json
from pathlib import Path

ARMS = (1099, 1119)
KEYS = (8192, 16384, 24576, 32768)
SITES = {(0, 20): [(32768, 0)], (2, 24): [(n, 25) for n in KEYS], (3, 57): [(8192, 33)]}


def selected_sites(values):
    """Validate optional sharded call sites and preserve the frozen pilot if omitted."""
    if values is None:
        return SITES
    if not values:
        raise ValueError("Supply at least one call site")
    sites = {}
    for raw in values:
        s, i, n, layer = map(int, raw.split(":"))
        key = s, i
        if not (0 <= s < 6 and 0 <= i < 64 and n in KEYS and 0 <= layer < 48):
            raise ValueError(f"Invalid site {raw}")
        point = (n, layer)
        if point in sites.setdefault(key, []):
            raise ValueError(f"Duplicate site {raw}")
        sites[key].append(point)
    return {k: sorted(sites[k]) for k in sorted(sites)}


def extension():
    import torch
    from front_error import decompose
    from operator_base import distance
    from pv_worker import complete_geometry, fit, pack
    from sensitive import Audit as Base
    from sensitive import compare

    class Cross(Base):
        def install_cross(self, primary):
            op = self._pv
            assert op.variant == primary and primary in ARMS
            original = op.attend
            self._cross = {}
            self._positions = set()

            def twins(q, k, v, table, lengths, offsets, **kw):
                site = op.current
                value = original(q, k, v, table, lengths, offsets, **kw)
                if site not in self._positions:
                    return value
                n, lid = site
                assert op.mixed[site] == 256 and site not in self._cross
                frozen_meta = op.meta[lid].clone()
                assert frozen_meta.numel() == 1032 and value.dtype == torch.bfloat16
                sample = self._cross[site] = {}
                for version in ARMS:
                    # Reconstruct both roundings from the same integer cache, including
                    # a replay of the selected arm as a binding check.
                    meta = fit(v, table, version, n)
                    args = pack(q, k, v, table, lengths, n, 256, meta, version)
                    geo = complete_geometry(table, lengths, offsets, n, 8192, 64, k.codes.shape[0])
                    dst = torch.empty((8192, 32, 128), device=value.device, dtype=value.dtype)
                    flags = op.api.flags(value.device)
                    op.api.complete(geo, args, dst, flags, 256, version, k, v, table, lengths, offsets)
                    assert torch.equal(frozen_meta[:1028], meta[:1028])
                    if version == primary:
                        assert torch.equal(frozen_meta, meta) and torch.equal(
                            value.reshape(-1).view(torch.int16), dst.view(-1).view(torch.int16)
                        )
                        assert torch.equal(op.buffer[len(op.hits) - 1], flags)
                    sample[version] = (dst, flags, meta[1028:1032].tolist())
                return value

            op.attend = twins
            return self.install_sensitive(True, primary, self._positions)

        def cross_select(self, positions):
            assert not self._checks and not self._cross and not self._history
            self._positions.clear()
            self._positions.update(tuple(r) for r in positions)
            return len(self._positions)

        @torch.inference_mode()
        def cross_results(self):
            assert set(self._checks) == set(self._cross) == self._positions
            assert len(self._history) == 192 and self._pending is None
            precision = torch.get_float32_matmul_precision()
            records = []
            try:
                torch.set_float32_matmul_precision("highest")
                for n, lid in sorted(self._positions):
                    q, out, _, marks = self._checks[n, lid]
                    pairs = [self._history[b, lid] for b in KEYS if b <= n]
                    raw = (q, *(torch.cat(t, dim=0) for t in zip(*pairs, strict=True)))
                    samples = self._cross[n, lid]
                    assert (
                        torch.equal(out, samples[self._pv.variant][0])
                        and marks == samples[self._pv.variant][2]
                    )
                    results = {}
                    for version in ARMS:
                        y, flags, cut = samples[version]
                        assert not bool(flags.any())
                        check = compare(raw, y, flags, cut, version)
                        params = (2048, 1.25, 4) if n == 8192 else (0, 1.0, 64)
                        r = decompose(lid, *params, raw=raw, loss_budget=4096 if version == 1119 else None)
                        s = r["earliest"][str(r["guard"])]
                        assert s == [int(x) if x < n else None for x in cut]
                        assert abs(check["pv_only_l2"] - r["incremental_l2"]["all"]) < 1e-5
                        assert check["same_l2"] < 0.01 and r["elements"] == 33554432
                        results[str(version)] = {
                            "observed": check,
                            "parts": r["incremental_l2"],
                            "marks": s,
                            "projection": r["projection"],
                            "max_energy": r["max_lost_energy"],
                        }
                    a, b = (samples[v][0] for v in ARMS)
                    changes = (a.view(torch.int16) != b.view(torch.int16)).reshape(8192, 4, 8 * 128)
                    heads = changes.long().sum((0, 2)).tolist()
                    # One 128-row tile ends in an always-floating 256-position suffix.
                    # No query tile preceding the first changed interior can be different.
                    prefixes = []
                    for h in range(4):
                        ca, cb = [samples[v][2][h] for v in ARMS]
                        stop = (
                            8192
                            if ca // 128 == cb // 128
                            else max(0, min(8192, int(min(ca, cb) // 128) * 128 + 256 - (n - 8192)))
                        )
                        assert not bool(changes[:stop, h].any())
                        prefixes.append(stop)
                    records.append(
                        dict(
                            layer=lid,
                            keys=n,
                            values=results,
                            difference=distance(b, a),
                            identical_prefix=prefixes,
                            changed_elements=heads,
                        )
                    )
            finally:
                torch.set_float32_matmul_precision(precision)
                self._checks.clear()
                self._history.clear()
                self._cross.clear()
                self._positions.clear()
            return records

    return Cross


def __getattr__(name):
    # Offline verification only reads the constants and scalar results.
    if name == "Audit":
        globals()[name] = extension()
        return globals()[name]
    raise AttributeError(name)


def analyze(twins, trial, proof, sites=None):
    import math

    if sites is None:
        sites = SITES
    assert sites
    assert {x["primary"] for x in twins} == set(ARMS) and len(twins) == 2
    by_input = {}
    for group in trial["diagnostics"]:
        for result in group["results"]:
            a = result["variant"]
            if a in ARMS:
                by_input[a, group["shard"], group["index"]] = result
    summary = {}
    for data in twins:
        u = data["primary"]
        assert data["complete"] and len(data["samples"]) == len(sites)
        assert all(
            data[k] == trial[k]
            for k in ("case_set", "image", "source", "op", "graph", "board", "stage", "binary", "sampling")
        )
        assert data["probe"] == twins[0]["probe"]
        assert data["op"] == proof
        assert {(x["shard"], x["index"]) for x in data["samples"]} == set(sites)
        for group in data["samples"]:
            s, i = group["shard"], group["index"]
            ref = by_input[u, s, i]
            assert group["calls"] == 192 and group["graphs"] == 127 and not group["forced"]
            assert group["output_hash"] == ref["output_hash"] and group["input_hash"] == ref["input_hash"]
            assert [(m["keys"], m["layer"]) for m in group["checks"]] == sites[s, i]
            checks = {(q["keys"], q["layer"]): q for q in ref["checked"]}
            for m in group["checks"]:
                n, lid = m["keys"], m["layer"]
                assert len(m["changed_elements"]) == len(m["identical_prefix"]) == 4
                assert all(
                    0 <= c <= (8192 - p) * 1024 and 0 <= p <= 8192 and p % 128 == 0
                    for c, p in zip(m["changed_elements"], m["identical_prefix"])
                )
                assert math.isfinite(m["difference"]) and m["difference"] >= 0
                arms = m["values"]
                assert set(arms) == {"1099", "1119"}
                assert arms["1099"]["max_energy"] == arms["1119"]["max_energy"]
                compact = {}
                for k, r in arms.items():
                    t = r["observed"]
                    assert t["elements"] == 33554432 and t["same_l2"] < 0.01 and t["waves"] == 0
                    assert all(math.isfinite(x) and x >= 0 for x in r["parts"].values())
                    assert abs(sum(r["projection"].values()) - 1) < 1e-5
                    assert abs(t["pv_only_l2"] - r["parts"]["all"]) < 1e-5
                    assert len(r["marks"]) == 4
                    assert all(a is None or n - 8192 <= a < n - 256 and a % 32 == 0 for a in r["marks"])
                    if k == "1119":
                        assert all(
                            (a is not None) == (e >= 4096) for a, e in zip(r["marks"], r["max_energy"])
                        )
                    if int(k) == u and (n, lid) in checks:
                        assert all(
                            abs(t[f] - checks[n, lid][f]) < 1e-8
                            for f in ("same_l2", "pv_only_l2", "algorithm_l2", "actual_l2")
                        )
                    compact[k] = dict(
                        pv=t["pv_only_l2"],
                        same=t["same_l2"],
                        clip=r["parts"]["clip"],
                        rounding=r["parts"]["round"],
                        probability=r["parts"]["P"],
                        marks=r["marks"],
                    )
                summary[f"{s}:{i}:{n}:{lid}:{u}"] = dict(
                    formulas=compact,
                    delta=m["difference"],
                    changed=sum(m["changed_elements"]),
                    prefixes=m["identical_prefix"],
                )
    assert len(summary) == 2 * sum(map(len, sites.values()))
    return summary


def main():
    from bw1000_official_aiter_graph import publish
    from grid import budget
    from pv_common import (
        BASE,
        CASE_HASH,
        install,
        natural_request,
        read_inputs,
        rpc,
        sampler,
    )
    from vllm import LLM

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--primary", type=int, required=True, choices=ARMS)
    p.add_argument("--sites", nargs="+", help="shard:index:keys:layer, chosen offline by cross_sites.py")
    a = p.parse_args()
    sites = selected_sites(a.sites)
    launch = json.loads(Path("run.json").read_bytes())
    budget()
    options = dict(
        json.loads((BASE / "w8a8.json").read_bytes())["options"],
        worker_cls="bw1000_decode_load_worker.Worker",
        worker_extension_cls="guard_cross.Audit",
    )
    engine = LLM(**options)
    state = install(engine, True, True)
    plan = rpc(engine, "arm_pv", a.primary, list(KEYS), 256)
    test = launch["tested"]
    assert state["dispatch"]["pci_bus_id"] == int(test["pci"][5:7], 16)
    assert plan["binary"] == test["proof"]["binary"] and plan["stage"] == test["proof"]["stage"]
    assert rpc(engine, "install_cross", a.primary) and rpc(engine, "select_pv", True)
    params = sampler(True)
    info = dict(
        primary=a.primary,
        complete=False,
        samples=[],
        op=test["proof"]["sha256"],
        source=launch["pinned"],
        probe=launch["probe"],
        image=test["image"],
        board=state["dispatch"]["pci_bus_id"],
        case_set=CASE_HASH,
        stage=plan["stage"],
        binary=plan["binary"],
        graph=state["graph_mode"],
        sampling=[params.temperature, params.min_tokens, params.max_tokens, params.ignore_eos],
    )
    dest = Path("guard-cross.json")
    publish(dest, info)
    for (s, i), positions in sites.items():
        budget()
        entries, _ = read_inputs([s], 0)
        shard, index, item = entries[i]
        assert (shard, index) == (s, i)
        assert rpc(engine, "cross_select", positions) == len(positions)
        r, _ = natural_request(engine, params, item[1])
        audit = r["audit"]
        obs = audit["pv"]
        assert obs["calls"] == obs["fit_calls"] == 192 and obs["variant"] == a.primary
        assert {int(k): v for k, v in obs["by_keys"].items()} == dict.fromkeys(KEYS, 48)
        (rows,) = engine.collective_rpc("cross_results", timeout=900, args=())
        assert [(q["keys"], q["layer"]) for q in rows] == positions
        info["samples"].append(
            dict(
                shard=s,
                index=i,
                input_hash=r["input_hash"],
                output_hash=r["output_hash"],
                calls=obs["calls"],
                graphs=audit["graph_replays"],
                forced=audit["frozen_output_steps"],
                checks=rows,
            )
        )
        print(
            "Fixed activations",
            s,
            i,
            [(q["keys"], q["layer"], q["changed_elements"]) for q in rows],
            flush=True,
        )
        publish(dest, info)
    info["complete"] = True
    publish(dest, info)


if __name__ == "__main__":
    main()
