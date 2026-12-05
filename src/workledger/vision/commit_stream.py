"""Tenant-scoped commit notifications; authoritative history remains in SQLite."""

import asyncio
import logging
import time

from sqlalchemy import func, select

from workledger.domain import digest
from workledger.models import DoorCrossing, EventReview, SourceEvent


def revision(factory, company, site):
    with factory() as db:
        door = db.execute(
            select(func.count(DoorCrossing.id), func.max(DoorCrossing.received_at)).where(
                DoorCrossing.company_id == company, DoorCrossing.site_id == site
            )
        ).one()
        source = db.execute(
            select(func.count(SourceEvent.id), func.max(SourceEvent.received_at)).where(
                SourceEvent.company_id == company, SourceEvent.site_id == site
            )
        ).one()
        reviews = db.execute(
            select(func.count(EventReview.event_id), func.max(EventReview.approved_at))
            .join(SourceEvent, SourceEvent.id == EventReview.event_id)
            .where(SourceEvent.company_id == company, SourceEvent.site_id == site)
        ).one()
        return digest([list(door), list(source), list(reviews)])


async def notifications(factory, company, site, disconnected, interval=0.5):
    previous = None
    heartbeat = time.monotonic()
    while not await disconnected():
        try:
            current = await asyncio.to_thread(revision, factory, company, site)
        except Exception as error:
            logging.getLogger(__name__).warning(
                "Door commit notification read failed (%s); retrying", type(error).__name__
            )
            yield ": database temporarily unavailable\n\n"
            await asyncio.sleep(max(interval, 1.0))
            continue
        if current != previous:
            previous = current
            yield f'data: {{"revision":"{current}"}}\n\n'
            heartbeat = time.monotonic()
        elif time.monotonic() - heartbeat >= 10:
            yield ": heartbeat\n\n"
            heartbeat = time.monotonic()
        await asyncio.sleep(interval)
