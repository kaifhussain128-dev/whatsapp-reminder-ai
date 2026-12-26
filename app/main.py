import hmac
import json
import logging
from contextlib import asynccontextmanager
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from app.ai_parser import ParsedCommand, close_client, iso_to_utc_naive, parse_audio_message, parse_user_message
from app.config import get_settings
from app.database import ProcessedMessage, Reminder, SessionLocal, User, init_db, utcnow_naive
from app.scheduler import format_local_time, scheduler, start_scheduler, stop_scheduler
from app.whatsapp import MediaTooLargeError, download_media, send_text_message, verify_webhook_signature

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("main")
settings = get_settings()

HELP_TEXT = (
    "*WhatsApp Reminder AI*\n"
    "Send a text message or voice note naturally:\n"
    "• _Remind me to pay electricity bill tomorrow at 10am_\n"
    "• _Call Mom in 30 minutes_\n"
    "• _Drink water every day at 9am_\n\n"
    "*Quick Commands:*\n"
    "• `list` — View upcoming reminders\n"
    "• `cancel <id>` — Cancel a reminder\n"
    "• `tz Asia/Kolkata` — Set your timezone"
)


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    start_scheduler()
    try:
        yield
    finally:
        stop_scheduler()
        close_client()


app = FastAPI(title="WhatsApp Reminder AI", version="1.1.0", lifespan=lifespan)


@app.get("/health")
def health_check():
    with SessionLocal() as db:
        db.execute(text("SELECT 1"))
    return {"status": "ok", "scheduler_running": scheduler.running}


@app.get("/webhook")
def verify_webhook(
    hub_mode: str | None = Query(default=None, alias="hub.mode"),
    hub_verify_token: str | None = Query(default=None, alias="hub.verify_token"),
    hub_challenge: str | None = Query(default=None, alias="hub.challenge"),
):
    if (
        hub_mode == "subscribe"
        and hub_verify_token is not None
        and hmac.compare_digest(
            hub_verify_token.encode("utf-8"),
            settings.WEBHOOK_VERIFY_TOKEN.encode("utf-8"),
        )
    ):
        return PlainTextResponse(content=hub_challenge or "", status_code=200)
    raise HTTPException(status_code=403, detail="Webhook verification failed")


def _touch_user(phone: str) -> str:
    """Create or update user's 24h inbound timestamp and return their active timezone."""
    with SessionLocal() as db:
        user = db.get(User, phone)
        if not user:
            user = User(phone=phone, timezone=settings.DEFAULT_TIMEZONE, last_inbound_at=utcnow_naive())
            db.add(user)
        else:
            user.last_inbound_at = utcnow_naive()
        db.commit()
        return user.timezone


async def _execute_parsed_command(phone: str, user_tz: str, parsed: ParsedCommand) -> None:
    if parsed.action == "help":
        await send_text_message(phone, HELP_TEXT)
        return

    if parsed.action == "set_timezone":
        tz_candidate = (parsed.timezone_name or "").strip()
        try:
            ZoneInfo(tz_candidate)
        except ZoneInfoNotFoundError:
            await send_text_message(
                phone,
                f"Invalid timezone `{tz_candidate}`. Use an IANA name like `Asia/Kolkata`, `UTC`, or `America/New_York`.",
            )
            return

        with SessionLocal() as db:
            user = db.get(User, phone)
            if not user:
                user = User(phone=phone, timezone=tz_candidate, last_inbound_at=utcnow_naive())
                db.add(user)
            else:
                user.timezone = tz_candidate
            db.commit()
        await send_text_message(phone, f"Timezone updated to *{tz_candidate}*.")
        return

    if parsed.action == "list":
        with SessionLocal() as db:
            rows = (
                db.query(Reminder)
                .filter(Reminder.user_phone == phone, Reminder.status == "pending")
                .order_by(Reminder.remind_at.asc())
                .limit(20)
                .all()
            )
        if not rows:
            await send_text_message(phone, "You have no upcoming reminders.")
            return

        lines = ["*Your Upcoming Reminders:*"]
        for r in rows:
            rec = f" ({r.recurrence})" if r.recurrence != "none" else ""
            lines.append(f"#{r.id} • {r.task}\n   {format_local_time(r.remind_at, user_tz)}{rec}")
        lines.append("\nReply `cancel <id>` to remove one.")
        await send_text_message(phone, "\n".join(lines))
        return

    if parsed.action == "cancel":
        if not parsed.reminder_id:
            await send_text_message(phone, "Specify a reminder ID, e.g. `cancel 3`. Send `list` to see IDs.")
            return
        with SessionLocal() as db:
            rem = (
                db.query(Reminder)
                .filter(
                    Reminder.id == parsed.reminder_id,
                    Reminder.user_phone == phone,
                    Reminder.status == "pending",
                )
                .first()
            )
            if not rem:
                await send_text_message(phone, f"No active reminder found with ID #{parsed.reminder_id}.")
                return
            rem.status = "cancelled"
            rem.updated_at = utcnow_naive()
            task_name = rem.task
            db.commit()
        await send_text_message(phone, f"Cancelled reminder #{parsed.reminder_id}: _{task_name}_.")
        return

    if parsed.action == "create" and parsed.task and parsed.remind_at_iso:
        try:
            remind_at_utc = iso_to_utc_naive(parsed.remind_at_iso, user_tz)
        except ValueError:
            await send_text_message(phone, "I couldn't parse that date/time. Please try again.")
            return

        if remind_at_utc <= utcnow_naive():
            await send_text_message(
                phone,
                "That time is already in the past. Please provide a future date or time.",
            )
            return

        with SessionLocal() as db:
            rem = Reminder(
                user_phone=phone,
                task=parsed.task.strip(),
                remind_at=remind_at_utc,
                recurrence=parsed.recurrence,
                status="pending",
            )
            db.add(rem)
            db.commit()
            db.refresh(rem)
            rem_id = rem.id

        heard_note = f"\nHeard: _{parsed.transcript.strip()}_" if parsed.transcript and parsed.transcript.strip() else ""
        rec_note = f"\nRepeats: *{parsed.recurrence}*" if parsed.recurrence != "none" else ""
        await send_text_message(
            phone,
            f"Reminder *#{rem_id}* set!{heard_note}\n"
            f"Task: {parsed.task.strip()}\n"
            f"When: {format_local_time(remind_at_utc, user_tz)}{rec_note}",
        )
        return

    fallback_reply = parsed.reply or "Sorry, I didn't catch that. Send `help` to see examples."
    await send_text_message(phone, fallback_reply)


async def handle_incoming_message(phone: str, msg_text: str) -> None:
    try:
        user_tz = _touch_user(phone)
        parsed = await parse_user_message(msg_text, user_tz)
        await _execute_parsed_command(phone, user_tz, parsed)
    except Exception as exc:
        logger.exception("Unhandled error processing text message from %s: %s", phone, exc)
        try:
            await send_text_message(phone, "Something went wrong while processing that request. Please try again.")
        except Exception:
            pass


async def handle_incoming_audio(phone: str, media_id: str) -> None:
    try:
        user_tz = _touch_user(phone)
        try:
            audio_bytes, mime_type = await download_media(media_id)
        except MediaTooLargeError:
            await send_text_message(
                phone,
                "That voice note is too large (max 10 MB). Please send a shorter voice note or type your reminder.",
            )
            return
        except Exception as exc:
            logger.error("Audio download failed for media %s: %s", media_id, exc)
            await send_text_message(
                phone,
                "I couldn't download your voice note. Please try sending it again or type your reminder.",
            )
            return

        parsed = await parse_audio_message(audio_bytes, mime_type, user_tz)
        await _execute_parsed_command(phone, user_tz, parsed)
    except Exception as exc:
        logger.exception("Unhandled error processing audio message from %s: %s", phone, exc)
        try:
            await send_text_message(phone, "Something went wrong while processing your voice note. Please try again.")
        except Exception:
            pass


@app.post("/webhook")
async def receive_webhook(request: Request, background_tasks: BackgroundTasks):
    raw_body = await request.body()
    signature = request.headers.get("X-Hub-Signature-256")
    if not verify_webhook_signature(raw_body, signature):
        raise HTTPException(status_code=403, detail="Invalid signature")

    try:
        payload = json.loads(raw_body)
    except (ValueError, UnicodeDecodeError):
        raise HTTPException(status_code=400, detail="Invalid JSON payload")

    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="JSON payload must be an object")

    if payload.get("object") != "whatsapp_business_account":
        return {"status": "ignored"}

    entries = payload.get("entry")
    if not isinstance(entries, list):
        return {"status": "ok"}

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        changes = entry.get("changes")
        if not isinstance(changes, list):
            continue
        for change in changes:
            if not isinstance(change, dict):
                continue
            value = change.get("value")
            if not isinstance(value, dict):
                continue
            messages = value.get("messages")
            if not isinstance(messages, list):
                continue
            for msg in messages:
                if not isinstance(msg, dict):
                    continue
                wamid = msg.get("id")
                sender = msg.get("from")
                msg_type = msg.get("type")

                if not wamid or not sender:
                    continue

                with SessionLocal() as db:
                    try:
                        db.add(ProcessedMessage(wamid=wamid))
                        db.commit()
                    except IntegrityError:
                        db.rollback()
                        logger.info("Duplicate webhook message ignored: %s", wamid)
                        continue

                if msg_type == "text":
                    text_obj = msg.get("text")
                    raw_body_text = text_obj.get("body", "") if isinstance(text_obj, dict) else ""
                    body = raw_body_text.strip() if isinstance(raw_body_text, str) else ""
                    if body:
                        background_tasks.add_task(handle_incoming_message, sender, body)
                elif msg_type == "audio":
                    audio_obj = msg.get("audio")
                    media_id = audio_obj.get("id") if isinstance(audio_obj, dict) else None
                    if isinstance(media_id, str) and media_id:
                        background_tasks.add_task(handle_incoming_audio, sender, media_id)
                elif msg_type in ("reaction", "ephemeral", "system"):
                    logger.debug("Ignoring non-actionable message type=%s id=%s", msg_type, wamid)
                else:
                    background_tasks.add_task(
                        send_text_message,
                        sender,
                        "Please send reminders as text or voice notes. Type `help` for examples.",
                    )

    return {"status": "ok"}
