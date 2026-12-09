Fix `CORSMiddleware.is_allowed_origin` so `allow_origin_regex` matches the entire origin string rather than only a prefix, preventing bypasses via trailing domain suffixes.
