Escape literal path segments when compiling route regexes in `starlette.routing.compile_path` so regex metacharacters (such as `.`, `+`, or parentheses) in static path segments match literally.
