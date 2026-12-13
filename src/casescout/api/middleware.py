"""One pure-ASGI middleware: request id, body-size cap, security headers, access log.

Pure ASGI (not ``BaseHTTPMiddleware``) so the ``request_id`` contextvar the endpoint rebinds is
still visible when the response headers are written, and so the body cap sees the raw stream.
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Final

from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from casescout.api.errors import BODY_TOO_LARGE, INTERNAL, problem_response
from casescout.api.logs import request_id_var
from casescout.api.static import ASSET_URLS

log = logging.getLogger("casescout.api.access")

# No inline or third-party script/style/image/connect; no framing; no plugins; no <base>.
CSP: Final = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self'; "
    "connect-src 'self'; font-src 'self'; object-src 'none'; base-uri 'none'; "
    "form-action 'self'; frame-ancestors 'none'"
)
SECURITY_HEADERS: Final = {
    "Content-Security-Policy": CSP,
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Cache-Control": "no-store",
}
KNOWN_PATHS: Final = frozenset({"/research", "/health"}) | ASSET_URLS


class BodyTooLarge(Exception):
    """The request stream exceeded ``max_body_bytes`` (rendered as a 413 problem)."""


class HardeningMiddleware:
    def __init__(self, app: ASGIApp, *, max_body_bytes: int) -> None:
        self.app = app
        self._max = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        token = request_id_var.set("req_" + uuid.uuid4().hex)
        started = time.monotonic()
        status = 0

        async def send_wrapper(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                headers = MutableHeaders(scope=message)
                for name, value in SECURITY_HEADERS.items():
                    headers[name] = value
                headers["X-Request-ID"] = request_id_var.get()
            await send(message)

        received = 0  # request bytes seen so far

        async def receive_wrapper() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self._max:
                    raise BodyTooLarge
            return message

        try:
            declared = dict(scope["headers"]).get(b"content-length", b"")
            if declared.isdigit() and int(declared) > self._max:
                response = problem_response(BODY_TOO_LARGE, request_id_var.get())
                await response(scope, receive, send_wrapper)
            else:
                await self.app(scope, receive_wrapper, send_wrapper)
        except Exception as exc:
            # Last resort, inside this middleware so the 500 still carries the security headers and
            # request id. Class name only: the message/traceback may hold user text or model output.
            log.error("unhandled_error", extra={"fields": {"error": type(exc).__name__}})
            if status == 0:
                await problem_response(INTERNAL, request_id_var.get())(scope, receive, send_wrapper)
        finally:
            path = scope.get("path", "")
            log.info(
                "http",
                extra={
                    "fields": {
                        "method": scope.get("method", ""),
                        "path": path if path in KNOWN_PATHS else "<other>",
                        "status": status,
                        "ms": round((time.monotonic() - started) * 1000),
                    }
                },
            )
            request_id_var.reset(token)
