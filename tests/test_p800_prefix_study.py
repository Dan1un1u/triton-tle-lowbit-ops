from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT=Path(__file__).resolve().parents[1]
LAB=ROOT/"research/pv_p800/prefix_study"
sys.path.insert(0,str(LAB))
import length_driver as d
import score_lengths as score
import stage_lengths as stage
from prefix_tiles import prepare,WIDTHS
import prefix_inputs as panels
from prefix_flow import specialize, VARIANTS
import json


class PrefixDriver(unittest.TestCase):
    def test_source_revisions(self):
        harness=ROOT/"benchmarks/kunlun_p800/harness"
        worker=ROOT/"src/lowbit_ops/integrations/vllm/kunlun_p800"
        for ours in (False,True):
            root=harness if ours else harness/"official"
            text=(root/("model_timeline.py" if ours else "model_timeline_official.py")).read_text()
            driver=stage.main_driver(text,ours)
            compile(driver,"test_driver","exec")
            compile(stage.timeline(((worker if ours else root)/"timeline_worker.py").read_text()),
                    "test_timeline","exec")
            audit=stage.trajectory((root/"p800_portable_progress.py").read_text())
            self.assertIn("len(prompt) // CHUNK",audit)
            self.assertIn('token_hash(response) != OUTPUT_HASH',audit)
            self.assertIn('max_num_batched_tokens=CHUNK',driver)
            self.assertIn('FULL_DECODE_ONLY',driver)
            self.assertIn('install_native_audit", fixed',driver)
            if ours:
                self.assertIn('report["layout_proof"]',driver)
                self.assertIn('return lengths.history(',driver)
            with self.assertRaises(RuntimeError):
                stage.trajectory(audit)

    def test_prefix_order_and_event_lengths(self):
        contexts=list(d.CONTEXTS)
        self.assertEqual(score.inputs()["32768"],
            "e73d5c2e0b7ef8ce5af3ddeaae40903b87e330b164ff029cfe2c35493d909432")
        rows=list(d.schedule(9))
        self.assertEqual(len(rows),36)
        for offset in range(4):
            self.assertEqual(set(n for _,n in rows[offset:16:4]),set(contexts))
        for i,n in enumerate(contexts,1):
            ev=[(f"P{j+1}",8192,1.) for j in range(i)]
            ev+=[(f"D{j+1:03d}",1,2.) for j in range(127)]
            self.assertEqual(d.event_rows({},ev,n)["phase_event_ms"][-1],["D",127,254.])
            with self.assertRaises(AssertionError):
                d.event_rows({},ev[:-1],n)
            with self.assertRaises(AssertionError):
                d.event_rows({},ev,4096)

    def test_complete_source_paragraph_preserved(self):
        ids=[1]*32+[2]+[3]*20333+[2]+[4]*251+[2]
        ids+=[5]*(32768-5-len(ids))+[2,7,8,9,10]
        example=dict(input=ids,tokens=len(ids),request_sha256=panels.ids_hash(ids),
                     starts=[20367],docs=2,domain="squad",id="independent",difficulty=1)
        for n in d.CONTEXTS:
            out,docs,kept=panels.shorten(example,({2},7,8),n)
            self.assertEqual((len(out),docs,kept),(n,1,252))
            self.assertEqual(out[-5:],[2,7,8,9,10])
            self.assertEqual(out.count(4),251)
            if n==32768:
                self.assertEqual(out,ids)
        with self.assertRaises(AssertionError):
            panels.shorten(dict(example,starts=[20366]),({2},7,8),8192)

    def test_recheck_nine_pairs(self):
        if not (LAB.parent/"evidence/prefix_lengths.json").exists():
            self.skipTest("public comparison has not been staged")
        evidence=json.loads((LAB.parent/"evidence/prefix_lengths.json").read_bytes())
        control=json.loads((LAB.parent/"evidence/stage_fixed.json").read_bytes())["evidence"]
        self.assertEqual(score.compare(evidence["raw"],control),evidence["report"])
        arm=evidence["raw"]["early-flags"]
        arm["rows"][0]["graphs"]-=1
        with self.assertRaises(AssertionError):
            score.valid_run(arm,"early-flags",control["early-flags"])

    def test_flow_options_preserve_math(self):
        kernel=ROOT/"src/lowbit_ops/backends/kunlun_p800/native/p800_critical_early_kv.xpu"
        src=kernel.read_text()
        for name in VARIANTS:
            code=specialize(src,name)
            self.assertEqual(code.count("__builtin_xpu_mm("),src.count("__builtin_xpu_mm("))
            self.assertEqual(code.count("__builtin_xpu_mm_acc("),src.count("__builtin_xpu_mm_acc("))
            self.assertEqual(code.count("void p800_critical_early_kv("),1)
            self.assertEqual("staged Q touches" in code, "q" in name)
            self.assertEqual("extra DMA buffer" in code, "o" in name)

    def test_tile_arguments_follow_one_header(self):
        src=ROOT/"src/lowbit_ops/backends/kunlun_p800/native"
        with TemporaryDirectory() as t:
            temp=Path(t)
            for path in [src/"p800_critical_early_kv.xpu",*src.glob("*compact_causal_key384.hpp")]:
                (temp/path.name).write_bytes(path.read_bytes())
            for w in WIDTHS[1:]:
                prepare(temp,w)
                text=(temp/f"px_k{w}.xpu").read_text()
                self.assertIn(f"constexpr int keys = {w};",text)
                self.assertNotIn("causal_key384.hpp",text)
                self.assertIn("void px_k"+str(w)+"(",text)
                self.assertIn("static_assert",text)
                self.assertIn("qk_compact",text)


if __name__=="__main__":
    unittest.main()
