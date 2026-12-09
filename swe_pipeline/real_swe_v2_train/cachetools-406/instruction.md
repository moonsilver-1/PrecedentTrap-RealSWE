Fix `cachetools.TLRUCache.__setitem__` so assigning an already-expired entry (`expires <= time`) to an existing key deletes the stale entry instead of leaving the previous value cached.
