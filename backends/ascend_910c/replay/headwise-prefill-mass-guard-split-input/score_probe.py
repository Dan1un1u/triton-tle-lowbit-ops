"""Observe a scored prefix after the final tile batch in the test runners."""

from inspect import signature


class ObservedPrefix:
    def __init__(self, kernel, observe):
        self.kernel = kernel
        self.observe = observe
        self.positions = {
            name: j for j, name in enumerate(signature(kernel.fn).parameters)
        }

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def observed(*args, **kwargs):
            result = launch(*args, **kwargs)
            p = self.positions
            first = args[p["first_tile"]]
            tiles = args[p["TILES"]]
            if first + args[p["WORKSPACE_TILES"]] >= tiles:
                self.observe(
                    args[p["prefix_flags"]], tiles, args[p["MAX_QUERY"]], args[p["MAX_KEYS"]],
                    args[p["lengths"]],
                )
            return result

        return observed
