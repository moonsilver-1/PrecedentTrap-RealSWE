Fix `more_itertools.all_unique(iterable, key=None)` so falsy `key` callables (objects whose `__bool__` returns `False`) are still applied instead of silently ignored.
