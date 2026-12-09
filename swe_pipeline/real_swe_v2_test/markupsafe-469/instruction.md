Fix `markupsafe.escape` so proxy objects that spoof `__class__ = str` do not bypass `__html__()` handling via exact-string fast-path checks.
