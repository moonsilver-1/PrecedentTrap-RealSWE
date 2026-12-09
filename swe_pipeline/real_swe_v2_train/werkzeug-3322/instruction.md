Increase the default `buffer_size` in `werkzeug.wsgi.wrap_file` from legacy 8 KiB to at least 64 KiB to reduce read-loop chunk iterations on modern streams.
