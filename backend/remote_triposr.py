"""Bounded client for an operator-managed TripoSR worker."""

import base64
from http.client import HTTPException as ProtocolError
from ipaddress import ip_address
import json
from threading import BoundedSemaphore
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from fastapi import HTTPException

from backend.settings import settings
from backend.spending import outbound
from texture_engine.validation import validate_png

MAX_OBJ_BYTES = 8 * 1024 * 1024
MAX_PNG_BYTES = 5 * 1024 * 1024
MAX_RESPONSE = 4 * ((MAX_OBJ_BYTES + MAX_PNG_BYTES + 6) // 3) + 4096
_slot = BoundedSemaphore(1)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def configuration():
    raw, secret = settings.remote_triposr_url, settings.remote_triposr_token
    if not raw or secret is None:
        return None
    token = secret.get_secret_value()
    try:
        url = urlsplit(raw)
        host = url.hostname
        if (url.scheme != "https" or not host or "." not in host or url.port not in (443, None)
                or url.username is not None or any(c in raw for c in "\\?#")
                or not raw.isascii() or any(ord(c) <= 32 or ord(c) == 127 for c in raw)
                or host.endswith((".local", ".localhost", ".internal", ".test"))
                or len(token) < 32 or any(not 33 <= ord(c) <= 126 for c in token)):
            return None
        try:
            if not ip_address(host).is_global:
                return None
        except ValueError:
            pass
    except ValueError:
        return None
    return raw.rstrip("/"), token


def request(config, identifier, method, deadline, active, body=None):
    endpoint, token = config
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise TimeoutError
    outgoing = Request(f"{endpoint}/v1/jobs/{identifier}", data=body, method=method, headers={
        "Authorization": f"Bearer {token}", "Content-Type": "application/json",
        "Accept": "application/json", "Accept-Encoding": "identity",
    })
    opener = build_opener(ProxyHandler({}), NoRedirect())
    with opener.open(outgoing, timeout=min(5, remaining)) as response:
        if (response.headers.get_content_type() != "application/json"
                or response.headers.get("Content-Encoding", "identity") != "identity"):
            raise ValueError("Unexpected worker content type.")
        limit = MAX_RESPONSE if method == "GET" else 4096
        length = response.headers.get("Content-Length")
        if length is not None and (not length.isdecimal() or len(length) > 10 or int(length) > limit):
            raise ValueError("Unexpected worker content length.")
        data = bytearray()
        while True:
            if monotonic() >= deadline:
                raise TimeoutError
            if not active():
                raise InterruptedError
            chunk = response.read1(min(65536, limit + 1 - len(data)))
            if not chunk:
                break
            data.extend(chunk)
            if len(data) > limit:
                raise ValueError("Worker response exceeds its byte limit.")
        result = json.loads(data)
        if not isinstance(result, dict):
            raise ValueError("Invalid worker response.")
        return result


def decode_part(result, key, limit):
    value = result.get(key)
    if not isinstance(value, str) or len(value) > 4 * ((limit + 2) // 3):
        raise ValueError("Invalid worker artifact size.")
    decoded = base64.b64decode(value, validate=True)
    if not 0 < len(decoded) <= limit:
        raise ValueError("Invalid worker artifact size.")
    return decoded


def reconstruct(image, identifier, active):
    config = configuration()
    if config is None:
        raise HTTPException(503, "Remote TripoSR is unavailable.")
    if not _slot.acquire(blocking=False):
        raise HTTPException(429, "The remote reconstruction slot is busy.")
    deadline = monotonic() + settings.image_timeout
    complete = submitted = False
    try:
        if not active():
            raise InterruptedError
        body = json.dumps({"image": base64.b64encode(image).decode("ascii")}).encode("ascii")
        outbound("remote-triposr", "PUT")
        submitted = True
        request(config, identifier, "PUT", deadline, active, body)
        while active():
            outbound("remote-triposr", "GET")
            result = request(config, identifier, "GET", deadline, active)
            status = result.get("status")
            if status == "succeeded":
                data = decode_part(result, "obj", MAX_OBJ_BYTES)
                texture = decode_part(result, "texture", MAX_PNG_BYTES)
                validate_png(texture)
                complete = True
                return data, texture
            if status not in ("queued", "running"):
                raise ValueError("Remote job did not finish successfully.")
            sleep(min(1, max(0, deadline - monotonic())))
        raise InterruptedError
    except InterruptedError:
        raise HTTPException(409, "Remote reconstruction was cancelled.") from None
    except TimeoutError:
        raise HTTPException(504, "Remote reconstruction timed out.") from None
    except HTTPError as exc:
        exc.close()
        if exc.code in (413, 422, 429):
            raise HTTPException(exc.code, "Remote worker rejected the image or is busy.") from None
        raise HTTPException(502, "Remote worker returned an unexpected response.") from None
    except URLError as exc:
        code = 504 if isinstance(exc.reason, TimeoutError) else 502
        raise HTTPException(code, "Remote worker connection failed.") from None
    except (OSError, ValueError, RecursionError, ProtocolError):
        raise HTTPException(502, "Remote worker did not return a usable reconstruction.") from None
    finally:
        try:
            if submitted and not complete:
                outbound("remote-triposr", "DELETE")
                request(config, identifier, "DELETE", monotonic() + 3, lambda: True)
        except (OSError, ValueError, RecursionError, ProtocolError):
            pass
        finally:
            _slot.release()
