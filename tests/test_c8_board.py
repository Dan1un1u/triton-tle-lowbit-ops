"""A frozen input board must never override the selected execution board."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1] / "research/ascend_910c/c8_orbit"
spec = importlib.util.spec_from_file_location("orbit_board", ROOT / "orbit_board.py")
board = importlib.util.module_from_spec(spec)
spec.loader.exec_module(board)


class BoardSelection(unittest.TestCase):
    def test_mapping(self):
        board.check(0, "0 0 0\n0 1 1\n0 2 -")
        with self.assertRaises(ValueError):
            board.check(2, "2 0 4\n2 1 7")
        for invalid in (-1, 8, True):
            with self.assertRaises(ValueError):
                board.dies(invalid)

    def test_private_bindings(self):
        for old, new in ((7, 0), (7, 7), (0, 6), (5, 2)):
            for model in (True, False):
                with (
                    self.subTest(old=old, new=new, model=model),
                    tempfile.TemporaryDirectory() as tmp,
                ):
                    root = Path(tmp)
                    sh = root / ("run.sh" if model else "run-replay.sh")
                    py = root / (
                        "bench_c8_vllm_32k.py" if model else "bench_c8_paged_int8_pv.py"
                    )

                    def fixture(b):
                        die = 2 * b
                        ids = f"{die},{die + 1}" if model else str(die)
                        pre = f"pv-private-board-{b}.lock proc-mem -i {b} -c ASCEND_VISIBLE_DEVICES={ids} "
                        if model:
                            return (
                                pre,
                                f"physical_devices={[die, die + 1]}, physical_board={b},",
                            )
                        return (
                            pre + f"$1=={b} && $2==0 && $3=={die} ",
                            f"logical_die={die})",
                        )

                    a, b = fixture(old)
                    sh.write_text(a)
                    py.write_text(b)
                    board.bind(root, old, new, model=model)
                    self.assertEqual((sh.read_text(), py.read_text()), fixture(new))
                    with self.assertRaises(ValueError):
                        board.bind(root, (new + 1) % 8, old, model=model)
