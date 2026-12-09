Fix `peekable.__getitem__` slicing when `step < 0` and `stop` is omitted (or non-negative) so it only buffers elements up to `start` instead of exhausting the entire underlying iterator.
