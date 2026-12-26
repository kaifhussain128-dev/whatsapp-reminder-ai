import logging
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from dateutil.relativedelta import relativedelta
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from sqlalchemy import func

from app.config import get_settings
from app.database import ProcessedMessage, Reminder, SessionLocal, User, utcnow_naive
from app.whatsapp import send_reminder_with_fallback

logger = logging.getLogger("scheduler")
settings = get_settings()

scheduler = AsyncIOScheduler(timezone=timezone.utc)


def compute_next_occurrence_utc_naive(current_utc_naive: datetime, recurrence: str, tz_name: str) -> datetime:
    """Advance recurring schedule in user's local timezone to respect DST and month lengths."""
    tz = ZoneInfo(tz_name)
    local_dt = current_utc_naive.replace(tzinfo=timezone.utc).astimezone(tz)

    if recurrence == "daily":
        next_local = local_dt + relativedelta(days=1)
    elif recurrence == "weekly":
        next_local = local_dt + relativedelta(weeks=1)
    elif recurrence == "monthly":
        next_local = local_dt + relativedelta(months=1)
    else:
        raise ValueError(f"Unsupported recurrence: {recurrence}")

    now_local = datetime.now(tz)
    while next_local <= now_local:
        if recurrence == "daily":
            next_local += relativedelta(days=1)
        elif recurrence == "weekly":
            next_local += relativedelta(weeks=1)
        elif recurrence == "monthly":
            next_local += relativedelta(months=1)

    return next_local.astimezone(timezone.utc).replace(tzinfo=None)


def format_local_time(utc_naive: datetime, tz_name: str) -> str:
    tz = ZoneInfo(tz_name)
    local_dt = utc_naive.replace(tzinfo=timezone.utc).astimezone(tz)
    return local_dt.strftime("%d %b %Y, %I:%M %p %Z")


async def process_due_reminders() -> None:
    now = utcnow_naive()
    claimed: list[tuple[int, str, str, datetime, str, str, datetime | None]] = []

    with SessionLocal() as db:
        # 1. Prune deduplication records older than 7 days to bound table size
        dedup_cutoff = now - timedelta(days=7)
        db.query(ProcessedMessage).filter(ProcessedMessage.received_at < dedup_cutoff).delete(
            synchronize_session=False
        )

        # 2. Recover reminders stuck in 'sending' for >5 minutes after a crash
        stale_cutoff = now - timedelta(minutes=5)
        stale_rows = (
            db.query(Reminder)
            .filter(Reminder.status == "sending", Reminder.updated_at < stale_cutoff)
            .all()
        )
        for row in stale_rows:
            row.status = "pending"
            row.updated_at = now
        if stale_rows:
            db.flush()

        # 3. Atomically claim due pending reminders
        due_expr = func.coalesce(Reminder.next_retry_at, Reminder.remind_at)
        due_query = (
            db.query(Reminder)
            .filter(Reminder.status == "pending", due_expr <= now)
            .order_by(due_expr.asc())
        )
        if db.bind is not None and db.bind.dialect.name != "sqlite":
            due_query = due_query.with_for_update(skip_locked=True)
        due_rows = due_query.limit(25).all()
        for row in due_rows:
            row.status = "sending"
            row.updated_at = now
            user = db.get(User, row.user_phone)
            tz_name = user.timezone if user else settings.DEFAULT_TIMEZONE
            last_inbound = user.last_inbound_at if user else None
            claimed.append(
                (row.id, row.user_phone, row.task, row.remind_at, row.recurrence, tz_name, last_inbound)
            )
        db.commit()

    # 4. Deliver outside the DB transaction so network latency never holds DB locks
    for rem_id, phone, task, remind_at, recurrence, tz_name, last_inbound in claimed:
        local_time_str = format_local_time(remind_at, tz_name)
        try:
            await send_reminder_with_fallback(
                to=phone,
                task=task,
                local_time_str=local_time_str,
                recurrence=recurrence,
                last_inbound_at=last_inbound,
            )
            with SessionLocal() as db:
                rem = db.get(Reminder, rem_id)
                if rem:
                    rem.status = "sent"
                    rem.next_retry_at = None
                    rem.last_error = None
                    rem.updated_at = utcnow_naive()
                    if rem.recurrence != "none":
                        next_utc = compute_next_occurrence_utc_naive(rem.remind_at, rem.recurrence, tz_name)
                        db.add(
                            Reminder(
                                user_phone=rem.user_phone,
                                task=rem.task,
                                remind_at=next_utc,
                                recurrence=rem.recurrence,
                                status="pending",
                            )
                        )
                    db.commit()
            logger.info("Delivered reminder #%s to %s", rem_id, phone)
        except Exception as exc:
            logger.error("Failed to deliver reminder #%s to %s: %s", rem_id, phone, exc)
            with SessionLocal() as db:
                rem = db.get(Reminder, rem_id)
                if rem:
                    rem.retry_count += 1
                    rem.last_error = str(exc)[:500]
                    rem.updated_at = utcnow_naive()
                    if rem.retry_count < 3:
                        rem.status = "pending"
                        rem.next_retry_at = utcnow_naive() + timedelta(minutes=2)
                    else:
                        rem.status = "failed"
                        rem.next_retry_at = None
                        if rem.recurrence != "none":
                            next_utc = compute_next_occurrence_utc_naive(rem.remind_at, rem.recurrence, tz_name)
                            db.add(
                                Reminder(
                                    user_phone=rem.user_phone,
                                    task=rem.task,
                                    remind_at=next_utc,
                                    recurrence=rem.recurrence,
                                    status="pending",
                                )
                            )
                    db.commit()


def start_scheduler() -> None:
    if not scheduler.running:
        scheduler.add_job(
            process_due_reminders,
            "interval",
            seconds=settings.SCHEDULER_INTERVAL_SECONDS,
            id="reminder_poller",
            replace_existing=True,
            max_instances=1,
            coalesce=True,
        )
        scheduler.start()
        logger.info("Scheduler started (interval=%ss)", settings.SCHEDULER_INTERVAL_SECONDS)


def stop_scheduler() -> None:
    if scheduler.running:
        scheduler.shutdown(wait=False)
