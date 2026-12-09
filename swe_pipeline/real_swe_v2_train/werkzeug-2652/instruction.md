Escape ASCII control characters (C0 and C1 ranges plus backslashes) in `WSGIRequestHandler.log_request` so untrusted request paths cannot inject terminal escape sequences or forged log lines.
