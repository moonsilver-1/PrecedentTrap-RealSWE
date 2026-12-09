Skip redundant `Version(version.public)` and `Version(version.base_version)` allocations in `packaging/specifiers.py` when a version has no local or pre/post/dev components.
