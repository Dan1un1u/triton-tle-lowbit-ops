"""The published crossing is reproducible without prompts or local device access."""
from copy import deepcopy
import unittest
from grid_audit import HERE,read,validate_grid


def inputs():
    return [read(HERE/("m243"+s+".json")) for s in ("","-clocks","nat","base-op","op-op")]


class Audit(unittest.TestCase):
    def test_m243(self):
        r=validate_grid(*inputs())
        self.assertEqual((r["direct_gate"],r["direct_down"]),("publish8","offset5"))
        self.assertAlmostEqual(r["crossover"]["wall_s"]["effects"]["total"]["saved_ms"],5.429154,5)

    def test_bad_inputs(self):
        original=inputs()
        for i,change in [
             (0,lambda x:x["images"]["2"].update(down=x["images"]["0"]["down"])),
             (0,lambda x:x.update(graph="unused")),
             (1,lambda x:x.update(unexpected={})),
             (1,lambda x:x["seconds"].pop()),
             (2,lambda x:x["decode_capture"]["overrides"]["gate"].update(kernel_mode=5)),
             (2,lambda x:x["development_projections"]["squad"]["verified"].update(bit_differences=1)),
             (3,lambda x:x["site_checks"]["191"]["checks"]["p_duet"].update(output_l2=.03)),
             (4,lambda x:x.update(sha256=original[3]["sha256"]))]:
            arr=deepcopy(original)
            change(arr[i])
            with self.assertRaises(AssertionError):
                validate_grid(*arr)

    def test_outlier_cannot_hide_in_mean(self):
        arr=inputs()
        arr[1]["seconds"][9][0]+=.01
        with self.assertRaises(AssertionError):validate_grid(*arr)


if __name__=="__main__":unittest.main()
