"""Untimed RPC boundaries around an explicitly instrumented copy of the C8 runner.

The original parameter update still runs once. Retain all graph and precision
checks. Distinguish CPU service from elapsed time. The gap alone cannot tell
NPU work, scheduling delay, and synchronization apart.
"""

from statistics import median


def patch(m, stage, bench):
    host = stage / "decode_host_compat.py"
    m.replace_once(
        host,
        "            self.times = []\n            self.origin",
        """            import resource, threading
            self.times = []
            self.begin_stamps = []
            self.load_before = os.getloadavg()
            self.origin""",
    )
    m.replace_once(
        host,
        "                w0, c0 = perf_counter_ns(), thread_time_ns()",
        """                ru = resource.getrusage(resource.RUSAGE_THREAD)
                self.begin_stamps.append((perf_counter_ns(),thread_time_ns(),
                    ru.ru_nvcsw,ru.ru_nivcsw,threading.get_native_id()))
                w0, c0 = perf_counter_ns(), thread_time_ns()""",
    )
    m.replace_once(
        host,
        "        return dict(rank=self.worker.rank, updates=self.times)",
        """        return dict(rank=self.worker.rank, updates=self.times,
                    starts=self.begin_stamps, load_before=self.load_before,
                    load_after=os.getloadavg())""",
    )
    m.replace_once(
        bench,
        '        enable(engine, "flagos_begin_fixed_decode")',
        """        engine.collective_rpc("flagos_host_update_trace",timeout=60,args=(True,))
        enable(engine, "flagos_begin_fixed_decode")""",
    )
    m.replace_once(
        bench,
        '        replaced = get_workers(engine, "flagos_finish_fixed_decode")',
        """        detail=engine.collective_rpc("flagos_host_update_trace",timeout=60,args=(False,))
        assert sorted(x["rank"] for x in detail)==[0,1]
        replaced = get_workers(engine, "flagos_finish_fixed_decode")""",
    )
    m.replace_once(
        bench,
        'return metrics(row) | {"pv_workers":proofs,',
        'return metrics(row) | {"decode_trace":detail,"pv_workers":proofs,',
    )
    compile(host.read_text(), str(host), "exec")


def request_stats(worker):
    # Some engines invoke the handler on the single prefill as well. Use
    # only its last 127 calls and return the observed untrimmed count.
    starts = worker["starts"]
    updates = worker["updates"]
    count = len(starts)
    assert count == len(updates) and count in (127, 128)
    starts = starts[-127:]
    updates = updates[-127:]
    assert len({x[4] for x in starts}) == 1
    adjacent = [(starts[i - 1], starts[i]) for i in range(1, len(starts))]
    assert all(
        b[0] > a[0] and all(x <= y for x, y in zip(a[1:4], b[1:4])) for a, b in adjacent
    )
    wall, cpu, voluntary, involuntary = [
        end - start for start, end in zip(starts[0][:4], starts[-1][:4])
    ]
    return {
        "callbacks": count,
        "interval_ms": wall / 1e6,
        "scheduled_ms": cpu / 1e6,
        "not_running_ms": (wall - cpu) / 1e6,
        "voluntary": voluntary,
        "involuntary": involuntary,
        "updates_wall_ms": sum(x[0] for x in updates) / 1e3,
        "updates_cpu_ms": sum(x[1] for x in updates) / 1e3,
        "slowest_gap_ms": max(b[0] - a[0] for a, b in adjacent) / 1e6,
        "load_one": worker["load_after"][0],
    }


def report(data):
    assert data["pv"]["observe_decode"] and data["completed"]
    arms = ("frozen", "guard", "inner16", "int8")
    seq = []
    for index, s in enumerate(data["samples"]):
        for arm in s["order"]:
            w = s[arm]
            pair = sorted(w["decode_trace"], key=lambda x: x["rank"])
            assert [x["rank"] for x in pair] == [0, 1] and w[
                "decode_graph_replays"
            ] == 127
            for worker in pair:
                seq.append(
                    {
                        "index": index,
                        "rank": worker["rank"],
                        "arm": arm,
                        "decode_ms": w["decode_s"] * 1e3,
                        **request_stats(worker),
                    }
                )
    assert len(seq) == 2 * 24 * 4

    def aggregate(rows):
        return {
            k: median(r[k] for r in rows)
            for k in seq[0]
            if k not in ("index", "arm", "rank")
        }

    sorted_ids = sorted(range(0, len(seq), 2), key=lambda i: seq[i]["decode_ms"])
    out = {
        "callback_counts": sorted({r["callbacks"] for r in seq}),
        "requests": len(seq) // 2,
    }
    for i in (0, 1):
        rows = [r for r in seq if r["rank"] == i]
        out[str(i)] = {
            "lower_quartile": aggregate([seq[j + i] for j in sorted_ids[:24]]),
            "upper_quartile": aggregate([seq[j + i] for j in sorted_ids[-24:]]),
            "arm_medians": {
                a: aggregate([r for r in rows if r["arm"] == a]) for a in arms
            },
        }
    return out
