"""An assessment directory alone is sufficient on a clean worker."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from collect_report import panel_record


class PanelDirectory(unittest.TestCase):
    def test_directory_and_previous_flat_layout(self):
        with TemporaryDirectory() as tmp:
            base=Path(tmp)/"testd-aggregate"
            base.mkdir()
            nested=base/"aggregate.json"
            extra=base.with_name(base.name+".json")
            data={"summary":{"n":384},"study":"sample"}
            nested.write_text(json.dumps(data),encoding="utf-8")
            self.assertEqual(panel_record(base),data)
            self.assertFalse(extra.exists())
            extra.write_text(json.dumps(data,indent=1),encoding="utf-8")
            self.assertEqual(panel_record(base),data)
            extra.write_text("{}",encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"disagree"):
                panel_record(base)
            self.assertEqual(json.loads(nested.read_bytes()),data)

    def test_flat_alone_fails(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)/"testx-aggregate"
            folder.with_suffix(".json").write_text("{}",encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                panel_record(folder)


if __name__=="__main__":
    unittest.main()
