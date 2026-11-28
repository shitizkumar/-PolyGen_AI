"""Bounded JSON admission shared by the generation routes."""

import asyncio
from threading import BoundedSemaphore
from typing import TypeVar

from fastapi import HTTPException, Request
from pydantic import BaseModel, ValidationError
from starlette.requests import ClientDisconnect

Payload = TypeVar("Payload", bound=BaseModel)


def busy() -> HTTPException:
    return HTTPException(429, "Generation capacity is full. Try again shortly.",
                         headers={"Retry-After": "1"})


async def read_json(request: Request, schema: type[Payload], byte_limit: int,
                    slots: BoundedSemaphore, timeout: float) -> Payload:
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json":
        raise HTTPException(415, "Send an application/json request.")
    length = request.headers.get("content-length", "").lstrip("0")
    if length.isascii() and length.isdecimal():
        if len(length) > len(str(byte_limit)) or int(length) > byte_limit:
            raise HTTPException(413, "Generation request exceeds the size limit.")
    if not slots.acquire(blocking=False):
        raise busy()
    try:
        body = bytearray()
        async with asyncio.timeout(timeout):
            async for chunk in request.stream():
                if len(body) + len(chunk) > byte_limit:
                    raise HTTPException(413, "Generation request exceeds the size limit.")
                body.extend(chunk)
        return schema.model_validate_json(body)
    except ValidationError as exc:
        raise HTTPException(422, "Invalid generation request.") from exc
    except (TimeoutError, ClientDisconnect) as exc:
        raise HTTPException(408, "Generation upload did not complete.") from exc
    finally:
        slots.release()
