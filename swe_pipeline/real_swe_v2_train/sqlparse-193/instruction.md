Fix `sqlparse.engine.filter.StatementFilter._change_splitlevel` so `DECLARE` keywords nested inside a `BEGIN ... END` block do not corrupt statement splitting boundaries.
