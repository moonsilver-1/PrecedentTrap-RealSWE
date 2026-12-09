Guard `retry_if_exception_cause_type.__call__` against cyclic `__cause__` chains so traversing exception causes terminates cleanly in O(chain length) instead of looping infinitely.
