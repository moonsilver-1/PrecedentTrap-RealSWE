Optimize `normalize_mark_list` and `get_unpacked_marks` so callers iterating over marks do not eagerly materialize full intermediate lists or incur per-element closure call overhead.
