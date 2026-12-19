"""The server answers only its own page.

ReelStudio listens on this machine with no login. Without these checks any web page open in
the same browser could press its buttons (cross-site request), read its live stream (cross-site
WebSocket), or reach it under a name of its own (DNS rebinding) and read the settings.
One ASGI layer in front of every route, so a new route cannot forget it:

    G1  Host must be this machine: localhost, an IP address, this computer's name, or a name
        listed in settings server.allowed_hosts. (Rebinding needs a DNS name; an IP is safe.)
    G2  A state-changing request (not GET/HEAD/OPTIONS) or a WebSocket that names an Origin
        must name ours; a browser's Sec-Fetch-Site must not be cross-site / same-site.
    G3  No Origin at all (curl, scripts, the /reel skill) is allowed: only browsers attach
        one, and only browsers can be tricked into sending a request.
    G4  Every response carries the hardening headers; a project file opened as a page is
        sandboxed, so HTML a model wrote cannot act as the app. The GUI's own files are
        always revalidated (no-cache), so after an update the browser never mixes an old
        script with a new page.
(OWASP ASVS 5.0 V3.4-V3.5; WSTG client-side testing 7-9.)"""
from __future__ import annotations

import ipaddress
import json
import socket
from urllib.parse import urlsplit

SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}
CSP = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
       "media-src 'self'; font-src 'self'; connect-src 'self' ws://{host} wss://{host}; object-src 'none'; "
       "base-uri 'none'; frame-ancestors 'none'; form-action 'self'")


def host_name(host: str) -> str:
    """'Example.com:80' -> 'example.com', '[::1]:8765' -> '::1'."""
    host = host.strip().lower()
    if host.startswith("["):
        return host[1:].partition("]")[0]
    return host.rpartition(":")[0] if host.count(":") == 1 else host


def host_allowed(host: str, extra=()) -> bool:                                    # G1
    name = host_name(host)
    if not name:
        return False
    if name == "localhost" or name in extra:
        return True
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        me = socket.gethostname().lower()
        return name in (me, f"{me}.local")


def same_origin(headers: dict, host: str) -> bool:                                # G2, G3
    if headers.get("sec-fetch-site") in ("cross-site", "same-site"):
        return False
    origin = headers.get("origin")
    return origin is None or urlsplit(origin).netloc.lower() == host.strip().lower()


class Guard:
    def __init__(self, app, extra_hosts=lambda: ()):
        self.app, self.extra_hosts = app, extra_hosts

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        host = headers.get("host", "")
        problem = None
        if not host_allowed(host) and not host_allowed(host, self.extra_hosts()):
            problem = "this address is not ReelStudio's - open it as http://127.0.0.1:<port>"
        elif (scope["type"] == "websocket" or scope["method"] not in SAFE_METHODS) and not same_origin(headers, host):
            problem = "refused: this request came from another site"
        if problem and scope["type"] == "websocket":
            return await send({"type": "websocket.close", "code": 1008})
        extra = self._headers(host if not problem else "", scope["path"])
        if problem:
            body = json.dumps({"detail": problem}).encode()
            await send({"type": "http.response.start", "status": 403,
                        "headers": [(b"content-type", b"application/json"), *extra]})
            return await send({"type": "http.response.body", "body": body})
        if scope["type"] == "websocket":
            return await self.app(scope, receive, send)

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                message = {**message, "headers": [*message.get("headers", []), *extra]}
            await send(message)
        await self.app(scope, receive, send_with_headers)

    @staticmethod
    def _headers(host: str, path: str) -> list[tuple[bytes, bytes]]:               # G4
        csp = CSP.format(host=host or "'none'")
        if path.startswith("/api/projects/") and path.endswith("/file"):
            csp += "; sandbox"
        fresh = [] if path.startswith("/api/") else [(b"cache-control", b"no-cache")]
        return [(b"content-security-policy", csp.encode("latin-1")),
                (b"x-content-type-options", b"nosniff"),
                (b"referrer-policy", b"no-referrer"),
                (b"cross-origin-opener-policy", b"same-origin"), *fresh]
