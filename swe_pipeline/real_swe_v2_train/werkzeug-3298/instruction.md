Update `werkzeug.middleware.proxy_fix.ProxyFix` so `X-Forwarded-Host` and `X-Forwarded-Port` update `HTTP_HOST` without overwriting WSGI `SERVER_NAME` or `SERVER_PORT`.
