Avoid calling `super_len(data)` unnecessarily in `PreparedRequest.prepare_body` when `data` is not a stream, keeping `Content-Length` calculation accurate for both streams and form/string bodies.
