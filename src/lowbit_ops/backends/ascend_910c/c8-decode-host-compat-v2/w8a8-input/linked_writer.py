"""Bind the device writer to the validated resident-cache ABI."""
from hashlib import sha256
from pathlib import Path

import split_write
from verify_native_rounding import link_kernel


BINARY = Path("/cast-kv/dense-writer.o")
BINARY_ID = "142984d0eca4c9e3b78b0e4bef4b064aaefe75d89fafedf164ec93551e8b524b"
STOCK_ID = "bafaf5a46ce63fd0d07f068afed170b94ae431c1996ed90abc25429226b8d042"


class LinkedWriter:
    def __init__(self, directory):
        directory.mkdir()
        assert sha256(BINARY.read_bytes()).hexdigest() == BINARY_ID
        self.original = split_write.write_split_resident_kv
        self.compiled = None
        self.destination = directory / "dense-writer.npubin"
        self.launches = 0

    def __getitem__(self, grid):
        def run(*args, **options):
            if self.compiled is None:
                canonical = self.original.warmup(*args, grid=grid, **options)
                assert sha256(canonical.asm["npubin"]).hexdigest() == STOCK_ID
                self.compiled = link_kernel(canonical, BINARY, self.destination)
            self.compiled[grid](*args)
            self.launches += 1
        return run
