Cache the hash value of `packaging.version.Version` instances in a dedicated slot so repeated set/dict hashing does not recompute the comparison key tuple.
