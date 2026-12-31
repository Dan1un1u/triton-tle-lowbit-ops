"""Never infer a new run's label or recipe from the old 384-question sets."""
from pathlib import Path
import json
import unittest
from unittest.mock import patch

import figure_study as study
import panel_figure
import profile_figure
from evidence_review import review_flags


class StudyFigures(unittest.TestCase):
    def test_quality_margin_is_not_a_confidence_interval(self):
        folder = Path(__file__).with_name("evidence")
        arms = json.loads((folder/"m183rx-aggregate.json").read_bytes())["summary"]
        robust = json.loads((folder/"m183rxrobust.json").read_bytes())
        c = "p_top8+cross"
        quality = arms["pairs"][c+"_vs_native"]["tasks"]["all"]
        checks = robust["controls"]["native"]["quality"]["all"]
        quality["ci95"][0] = -.04
        with self.assertRaises(AssertionError):
            review_flags(arms,robust,c,2.10)
        checks["lower_ci_clears_margin"] = False
        self.assertTrue(review_flags(arms,robust,c,2.10)["native"])
        quality["delta"] = checks["delta"] = -.03125
        arms["engineering"]["native"] = False
        self.assertFalse(review_flags(arms,robust,c,2.10)["native"])

    def test_archive(self):
        f=Path(__file__).with_name("evidence")
        for key in ("m140","m183r"):
            panels,single=panel_figure.data(f,True,key)
            account,summary,labs=profile_figure.source(f,key)
            self.assertEqual(set(account["arms"]),{"s296",study.LEGACY[key]})
            self.assertEqual(len(panels),2)
            self.assertTrue(single)
            self.assertTrue(labs)
            self.assertTrue(all(p["candidate"]==summary["candidate"] for p in panels))

    def test_unknown(self):
        for name in ("a/b","m237/../m140","m140.json","../m183","m140\n"):
            with self.assertRaises(ValueError):study.prefix_arg(name)
        with patch("research_check.check",side_effect=AssertionError("unregistered")):
            with self.assertRaisesRegex(AssertionError,"unregistered"):
                panel_figure.data(Path("."),True,"m239r")

    def test_selected(self):
        self.assertEqual(study.label("m239r"),"M239")
        for phase in ("fixed","independent","rebuild"):
            result=dict(candidate="p_duet+cross",through=phase)
            with patch("research_check.check",return_value=result) as check:
                self.assertEqual(study.verify(Path("."),"m239r",phase),"p_duet+cross")
                check.assert_called_once_with(Path("."),through=phase,prefix="m239r")


if __name__=="__main__":unittest.main()
