Harden `FileSystemLoader.get_source` path construction so template path segments cannot escape the configured search directory via OS-specific drive letters or UNC path interpretations.
