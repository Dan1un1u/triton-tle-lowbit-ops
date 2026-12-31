"""Build the three-page M260 briefing only after a complete evidence check."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import counter_figure
import panel_figure
import profile_figure
import research_check


def build(folder, dest, face, bold):
    from pypdf import PdfReader, PdfWriter
    verified = research_check.check(folder, "rebuild", "m260")
    assert verified["candidate"] == "p_duet+cross"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as scratch:
        directory = Path(scratch)
        front = directory / "validation.pdf"
        middle = directory / "profile.pdf"
        last = directory / "hardware.pdf"
        panel_figure.draw(folder, front, face, bold, True, "m260")
        profile_figure.make(folder, "m260", middle, face, bold)
        counter_figure.draw(folder, folder, last, face, bold)
        result = PdfWriter()
        for path, name in ((front, "两组自然生成"), (middle, "时延分解和算子对照"), (last, "片上并发与实际读写")):
            reader = PdfReader(path)
            assert len(reader.pages) == 1
            page = reader.pages[0]
            text = page.extract_text()
            assert "M260" in text and verified["source"][:12] in text
            assert list(page.mediabox) == [0,0,1080,743]
            result.add_page(page)
            result.add_outline_item(name, len(result.pages)-1)
        result.add_metadata({"/Author":"FlagOS · BW1000","/Title":"BW1000 低比特 MoE | M260 阶段实测"})
        tmp = directory / "joined.pdf"
        result.write(tmp)
        assert len(PdfReader(tmp).pages) == 3
        tmp.replace(dest)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--evidence", type=Path, default=Path(__file__).resolve().parent/"evidence")
    p.add_argument("--font", type=Path, required=True)
    p.add_argument("--bold", type=Path, required=True)
    opt = p.parse_args()
    build(opt.evidence, opt.dest, opt.font, opt.bold)
