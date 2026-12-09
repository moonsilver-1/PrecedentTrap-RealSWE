Fix `RecentlyUsedContainer.__getitem__` so looking up an entry updates its LRU recency position while preserving the original stored key object rather than overwriting it with the lookup key.
