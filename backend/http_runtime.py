"""Request identity, access control and bounded operational counters."""

from collections import OrderedDict
from hmac import compare_digest
from ipaddress import ip_address
import json
import re
from logging import INFO, Formatter, StreamHandler, getLogger
from time import monotonic, perf_counter
from uuid import uuid4

from fastapi import Request
from fastapi.responses import JSONResponse

from backend.settings import settings

logger = getLogger("polygen.http")
logger.setLevel(INFO)
logger.propagate = False
if not logger.handlers:
    handler = StreamHandler()
    handler.setFormatter(Formatter("%(message)s"))
    logger.addHandler(handler)
WINDOW = 60
MAX_PEERS = 4096
GENERATION_POSTS = {
    "/generate", "/generation/text/jobs", "/generation/text/glb/jobs",
    "/generation/texture", "/generation/texture/jobs", "/generation/image/jobs",
    "/generation/image/notebook/jobs",
    "/generation/native/jobs",
    "/generation/text/native/jobs",
    "/generation/image/hybrid/jobs",
    "/generation/router/jobs",
}


def principal(request: Request) -> str:
    authenticated = request.headers.get("x-polygen-user", "") if settings.auth_at_proxy else ""
    if re.fullmatch(r"[a-zA-Z0-9_.@-]{1,128}",authenticated):
        return f"proxy:{authenticated}"
    return "operator" if settings.api_token or settings.auth_at_proxy else "local"


class HttpRuntime:
    def __init__(self):
        self.rate: OrderedDict[str, tuple[float, int]] = OrderedDict()
        self.totals = {f"{kind}xx": 0 for kind in range(2, 6)}
        self.seconds = 0.0
        self.active = 0

    def authorize(self, request: Request):
        token = settings.api_token
        if request.url.path in {"/health", "/ready"} or token is None:
            return None
        supplied = request.headers.get("authorization", "").encode()
        expected = f"Bearer {token.get_secret_value()}".encode()
        if not compare_digest(supplied, expected):
            return JSONResponse({"detail": "Authentication required."}, status_code=401,
                                headers={"WWW-Authenticate": "Bearer"})
        return None

    def rate_limit(self, request: Request):
        post_job = request.method == "POST" and request.url.path.rstrip("/") in GENERATION_POSTS
        cancel_job = request.method == "DELETE" and request.url.path.startswith(
            ("/generation/image/jobs/","/generation/router/jobs/"))
        if not (post_job or cancel_job):
            return None
        peer = request.client.host if request.client else "unknown"
        forwarded = request.headers.get("x-polygen-client-ip")
        if settings.auth_at_proxy and forwarded:
            try:
                peer = str(ip_address(forwarded))
            except ValueError:
                pass
        now = monotonic()
        while self.rate and now - next(iter(self.rate.values()))[0] >= WINDOW:
            self.rate.popitem(last=False)
        if peer not in self.rate and len(self.rate) >= MAX_PEERS:
            return self._limited(WINDOW)
        started, count = self.rate.get(peer, (now, 0))
        if count >= settings.requests_per_minute:
            return self._limited(max(1, int(WINDOW - (now - started)) + 1))
        self.rate[peer] = (started, count + 1)
        return None

    @staticmethod
    def _limited(seconds):
        return JSONResponse({"detail": "Request limit exceeded."}, status_code=429,
                            headers={"Retry-After": str(seconds)})

    async def __call__(self, request: Request, call_next):
        request_id = uuid4().hex
        started = perf_counter()
        status = 500
        self.active += 1
        try:
            response = self.authorize(request) or self.rate_limit(request)
            if response is None:
                response = await call_next(request)
            response.headers["X-Request-ID"] = request_id
            response.headers["X-Content-Type-Options"] = "nosniff"
            if request.url.path.startswith(("/artifacts", "/generation", "/metrics")):
                response.headers["Cache-Control"] = "private, no-store"
            status = response.status_code
            return response
        finally:
            elapsed = perf_counter() - started
            self.active -= 1
            self.seconds += elapsed
            bucket = f"{status // 100}xx"
            self.totals[bucket] = self.totals.get(bucket, 0) + 1
            route = getattr(request.scope.get("route"), "path", None)
            logger.info(json.dumps({"event": "http_request", "request_id": request_id,
                                    "method": request.method, "route": route,
                                    "status": status, "duration_ms": round(elapsed * 1000, 2)}))
