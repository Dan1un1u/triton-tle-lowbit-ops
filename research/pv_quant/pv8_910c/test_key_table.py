"""Guard against swapping the wrong KV buffer or conflating references."""

import copy
import unittest

import key_audit as a
import key_live


def tables():
    return {
        "key_study": True,
        "tables": {
            tag: [
                {
                    "mode": tag,
                    "rank": i,
                    "layers": 48,
                    "change": i + 1,
                    "relative": 0.3,
                    "v": f"{i:064x}",
                    "k": f"{i + 7 + 2 * j:064x}",
                }
                for i in (0, 1)
            ]
            for j, tag in enumerate(a.LABELS)
        },
    }


class KeyStudy(unittest.TestCase):
    def test_keys_only(self):
        example = tables()
        self.assertNotEqual(*a.tables(example).values())
        for key, value in [
            ("mode", "stock_k"),
            ("rank", 0),
            ("layers", 47),
            ("k", example["tables"]["stock_k"][1]["k"]),
            ("v", "e" * 64),
            ("change", 12),
            ("relative", 0.32),
        ]:
            row = copy.deepcopy(example)
            row["tables"]["dev_k"][1][key] = value
            with self.subTest(key=key), self.assertRaises(AssertionError):
                a.tables(row)

    def test_coverage(self):
        ids = a.tables(tables())
        counts = {(0, 0, 16384), (1, 47, 32768)}
        self.assertTrue(counts <= a.qa.KEYS)
        raw = [list(key) + [1e-6, 1.0, 0.001, 0.0, 0, 0] for key in sorted(a.qa.KEYS)]
        assert len(raw) == 288
        ref = dict(
            input_sha="5" * 64, id="A", index=0, kind="squad", tokens=32768,
            length_bin="f" * 64, difficulty="x",
        )
        t = dict(ref, suite=0, order=list(a.LABELS), check_table=ids["dev_k"], audit=raw)
        for label in a.LABELS:
            t[label] = dict(
                table=ids[label], hits=[144, 144], replays=[127, 127],
                elapsed_ms=[1600.0, 1000.0, 2610.0], answer_sha="1" * 64, correct=True, token_f1=1.0, response_tokens=3,
            )
        row = a.check_row(t, 0, ref, ids)
        self.assertEqual((row["tensors"], row["over"]), (288, 0))
        for path, value in [
            (["stock_k", "elapsed_ms"], [1600.0, 1000.0, 1000.0]),
            (["dev_k", "table"], ids["stock_k"]),
            (["stock_k", "hits"], [144, 143]),
            (["dev_k", "replays"], [127, 126]),
            (["check_table"], ids["stock_k"]),
            (["order"], list(reversed(a.LABELS))),
            (["audit"], raw[:-1]),
            (["audit"], raw[:-1] + raw[:1]),
        ]:
            x = copy.deepcopy(t)
            if len(path) == 1:
                x[path[0]] = value
            else:
                x[path[0]][path[1]] = value
            with self.subTest(path=path), self.assertRaises(AssertionError):
                a.check_row(x, 0, ref, ids)

    def test_switching(self):
        src = key_live.tasks(key_live.live.TASK_PHASE)
        compile("def run():\n    if True:\n" + src, "tasks", "exec")
        compile("class Worker:\n" + key_live.METHOD, "method", "exec")
        self.assertIn('set_key("dev_k")', src)
        self.assertIn('enable(engine,"flagos_select_pv","int8")', src)
        self.assertTrue(src.strip().endswith('set_key("stock_k")'))
        self.assertIn(key_live.SCALES, key_live.METHOD)

    def test_joint(self):
        import both_audit as joint

        scheme = joint.run
        src = scheme.tasks(scheme.live.TASK_PHASE)
        compile("def run():\n    if True:\n" + src, "tasks", "exec")
        compile("class Worker:\n" + scheme.METHOD, "method", "exec")
        self.assertIn('set_key("dev_kv")', src)
        self.assertIn('a["v"]!=b["v"]', src)
        self.assertTrue(src.strip().endswith('set_key("stock_kv")'))
        self.assertIn(key_live.SCALES, scheme.METHOD)
        self.assertIn(joint.value_live.SCALES, scheme.METHOD)
        t = tables()["tables"]
        rec = {
            "joint_study": True,
            "tables": {"stock_kv": t["stock_k"], "dev_kv": t["dev_k"]},
            "pv": {
                "joint_diagnostic": {
                    "source": joint.digest(joint.BASE / "both_live.py"),
                    "template": joint.digest(joint.BASE / "key_live.py"),
                    "input_hash": key_live.REQUEST,
                    "scales": [key_live.SCALES, joint.value_live.SCALES],
                }
            },
        }
        for key, group in rec["tables"].items():
            for entry in group:
                entry["mode"] = key
                entry["delta"] = [[12, 0.05], [9, 0.04]]
        # If the V buffer is untouched this is only a K test and must fail.
        with self.assertRaises(AssertionError):
            joint.validate_sources(rec)
        for entry in rec["tables"]["dev_kv"]:
            entry["v"] = str(entry["rank"] + 3) * 64
        joint.validate_sources(rec)
