"""CPU-only checks for isolated P800 XProfiler trials."""
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
LAB=ROOT/"research/pv_p800"
BENCH=ROOT/"benchmarks/kunlun_p800"
with patch.object(sys,"path",[str(LAB),*sys.path]):
    import natural_profile as profil
    import natural_stage
    import replay_case


class IsolatedProfile(unittest.TestCase):
    def test_profile_markers_are_limited_to_one_natural_request(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ,{},clear=True):
            stage=Path(tmp)
            ref=stage/"ref"
            ref.mkdir()
            for n in ("stage_eval.py","stage_qa.py","recall.py"):
                (ref/n).touch()
            pairs=[dict(values=dict(bf16=dict(input_hash=str(j)))) for j in range(384)]
            (ref/"stage_pairs.json").write_text(json.dumps(pairs))
            model=BENCH/"harness/model_timeline.py"
            shutil.copy2(model,stage/"model_timeline.py")
            natural_stage.generate(stage,"portable",ref,[0],1)
            profil.mark(stage)
            self.assertEqual(model.read_bytes(),(stage/"model_timeline.py").read_bytes())
            generated=(stage/"natural_model.py").read_text()
            self.assertIn("live_trace = index>=0",generated)
            self.assertIn('rpc(engine,"prepare_timeline",live_trace)',generated)
            self.assertEqual(generated.count('rpc(engine, "install_native_audit", [])'),1)
            self.assertNotIn("min_tokens=OUTPUT_TOKENS",generated)
            self.assertEqual(json.loads((stage/"stage_plan.json").read_bytes())["limit"],1)
            self.assertIn("phase_event_ms",(stage/"natural_run.py").read_text())

    def test_read_only_inputs(self):
        script=profil.arm_script(BENCH)
        self.assertIn("-v \"$PV_CASES:/cases:ro\"",script)
        self.assertIn("-v \"$P800_MODEL_DIR:/models:ro\"",script)
        self.assertIn("exec python -u /probe/natural_model.py",script)
        self.assertIn("--network none",script)
        self.assertIn("xprofiler",script)

    def test_bootstrap_uses_device_free_container_and_checks_provenance(self):
        for tag in ("factorial","crossover"):
            with TemporaryDirectory() as tmp:
                root=Path(tmp)
                trial=root/"run"
                (trial/"results").mkdir(parents=True)
                src=trial/"results"/(tag+".json")
                src.write_text("real output placeholder")
                expected={"board":"abc","k640":"123"}
                board="other"
                def fake(shell,lab,action,folder,runner,source,out):
                    self.assertEqual((shell,action,folder),("bash","cpu",trial))
                    self.assertEqual(lab,LAB/"lab.sh")
                    self.assertEqual(folder/source,src)
                    self.assertEqual((folder/runner).read_bytes(),(LAB/(tag+"_score.py")).read_bytes())
                    payload={"board":board}
                    payload["source" if tag=="factorial" else "source_sha"]=replay_case.digest(src)
                    payload["binary" if tag=="factorial" else "k640"]=expected["k640"]
                    (folder/out).write_text(json.dumps(payload))
                with self.assertRaises(AssertionError):
                    replay_case.score_pairs(root,tag,expected,fake)
                board="abc"
                replay_case.score_pairs(root,tag,expected,fake)
                self.assertFalse(list(trial.glob("cpu-score-*")))
                self.assertEqual(json.loads((root/(tag+".json")).read_bytes())["board"],board)
                with self.assertRaises(SystemExit):
                    replay_case.score_pairs(root,tag,expected,fake)

    def test_matching_policy_switch_preserves_auxiliary_settings(self):
        for tag in ("fusion","targeted","bound"):
            a,actual=replay_case.PLANS[tag]
            b,control=replay_case.PLANS[tag+"0"]
            self.assertEqual(a,b)
            self.assertEqual(actual.count("--policy 29"),1)
            self.assertEqual(actual.replace("--policy 29","--policy 24"),control)
            self.assertIn("--merge-repairs",actual)
            self.assertEqual("--targeted 8" in actual,tag in ("targeted","bound"))
            self.assertEqual("--bind-rows" in actual,tag=="bound")


if __name__=="__main__":
    unittest.main()
