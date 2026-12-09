Fix `structlog.processors.LogfmtRenderer` so embedded newline characters inside rendered field values are escaped as `\n` rather than breaking logfmt single-line records.
