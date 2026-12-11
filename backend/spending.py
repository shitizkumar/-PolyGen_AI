"""Conservative remote dispatch accounting scoped to a durable worker claim."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from fastapi import HTTPException

from backend.routing_store import RoutingLimit
from backend.settings import settings

_context = ContextVar("polygen_remote_meter",default=None)


@dataclass
class Meter:
    store: object
    claim: object
    owner: str
    identifier: str | None = None

    def reserve(self, engine):
        price = {
            "remote-triposr": settings.remote_triposr_price_paise,
            "remote-texture": settings.remote_texture_price_paise,
            "groq-prompt": settings.groq_price_paise,
        }[engine]
        try:
            self.identifier = self.store.reserve(self.claim,self.owner,engine,price,
                                                 settings.monthly_budget_paise,settings.user_monthly_remote_attempts)
        except RoutingLimit as exc:
            raise HTTPException(402,str(exc)) from None


@contextmanager
def metered_job(store,claim):
    meter = Meter(store,claim,store.route_owner(claim.id) or "local")
    token = _context.set(meter)
    try:
        yield meter
    finally:
        _context.reset(token)
        if meter.identifier:
            store.release(meter.identifier)


def outbound(engine, method, *, require_meter=False):
    meter = _context.get()
    if meter is None:
        if require_meter:
            raise HTTPException(503, "Remote dispatch requires an active budget reservation.")
        return
    if method in ("POST","PUT") and meter.identifier is None:
        meter.reserve(engine)
    if meter.identifier is not None:
        try:
            meter.store.record_send(meter.claim,meter.identifier,method)
        except RoutingLimit as exc:
            raise HTTPException(409,str(exc)) from None
