"""Map independent and shared-KV query tasks to two launch waves."""
from functools import lru_cache

import torch


def _key_tiles(task, context, key_tile):
    visible = context - 8192 + (task // 32) * 512 + (task % 8) * 64
    return visible // key_tile + 1


@lru_cache(maxsize=16)
def _task_order(device, context, pair_count, key_tile):
    # Pair shorter histories first, then place the longest estimated tasks first.
    pair_rank = sorted(range(256), key=lambda p: (_key_tiles(2*p, context, key_tile), p // 16, p % 4))
    paired = set(pair_rank[:pair_count])
    entries = [(~p, 1.48 * _key_tiles(2*p, context, key_tile), p) for p in paired]
    entries.extend((task, _key_tiles(task, context, key_tile), task // 2)
                   for task in range(512) if task // 2 not in paired)
    covered = sorted(task for descriptor, _, _ in entries
                     for task in (range(2*(~descriptor), 2*(~descriptor)+2)
                                  if descriptor < 0 else (descriptor,)))
    assert covered == list(range(512))
    tasks = [desc for desc, _, _ in sorted(entries, key=lambda entry: (entry[1], entry[2]), reverse=True)]
    return torch.tensor(tasks, dtype=torch.int32, device=device)


def _mixed_launch(native, device, context, pair_count, key_tile=384):
    order = _task_order(device, context, pair_count, key_tile)
    tasks = order.numel()

    def launch(*args, clusters, cores):
        first = args[14]
        assert first in (0, 192, 384) and args[13] == 512
        if first >= tasks:
            return
        actual = min(clusters, tasks-first)
        values = (*args[:11], order, args[12], tasks, *args[14:])
        native(*values, clusters=actual, cores=cores)
    return launch


