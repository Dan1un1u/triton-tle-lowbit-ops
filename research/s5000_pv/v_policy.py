"""FP8 policy A30. First 8192 queries, physical pages and decode are unchanged."""
if __package__:
    from .runtime import Workspace
else:
    from runtime import Workspace

BASE=(0,4,14,22,23,24,25,45)
WIDE=(4,14,22,23,24,25)


class ZeroCenter(Workspace):
    def calibrate(self):
        assert self.e4 and self.epi
        super().calibrate()
        # One device clear at 16K. The next two chunks reuse the same metadata.
        self.meta[:512].zero_()
