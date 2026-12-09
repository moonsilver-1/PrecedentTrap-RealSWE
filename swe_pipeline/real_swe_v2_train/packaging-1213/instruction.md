Fix `packaging._parser.Value.serialize()` so marker values containing double quotes serialize validly with single quotes (and vice versa) instead of emitting malformed unescaped quotes.
