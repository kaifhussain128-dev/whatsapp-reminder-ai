import asyncio
import hashlib
import hmac
import logging
import re
from datetime import datetime, timedelta
from urllib.parse import urlparse
import httpx

from app.config import get_settings
from app.database import utcnow_naive

logger = logging.getLogger("whatsapp")
settings = get_settings()

WINDOW_SAFETY_MARGIN = timedelta(hours=23, minutes=50)
MAX_AUDIO_BYTES = 10 * 1024 * 1024  # 10 MB safety cap
_MEDIA_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_TRUSTED_MEDIA_HOSTS = frozenset(
    {
        "lookaside.fbsbx.com",
        "fbcdn.net",
        "whatsapp.net",
        "facebook.com",
    }
)
_TRUSTED_MEDIA_SUFFIXES = (".fbcdn.net", ".whatsapp.net", ".facebook.com")


def _is_trusted_media_url(url: str) -> bool:
    """Allow only HTTPS URLs hosted on Meta's expected media domains."""
    parsed = urlparse(url)
    hostname = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not hostname:
        return False
    return hostname in _TRUSTED_MEDIA_HOSTS or hostname.endswith(_TRUSTED_MEDIA_SUFFIXES)


class WhatsAppAPIError(Exception):
    def __init__(self, status_code: int, message: str, meta_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.meta_code = meta_code


class MediaTooLargeError(Exception):
    pass


def verify_webhook_signature(raw_body: bytes, signature_header: str | None) -> bool:
    """Verify Meta X-Hub-Signature-256 HMAC header (fails closed by default)."""
    if not settings.WHATSAPP_APP_SECRET:
        if settings.ALLOW_UNSIGNED_WEBHOOKS:
            logger.warning("WHATSAPP_APP_SECRET not set and ALLOW_UNSIGNED_WEBHOOKS=True; skipping signature check.")
            return True
        logger.error("WHATSAPP_APP_SECRET is not configured; rejecting webhook (fail closed).")
        return False
    if not signature_header or not signature_header.startswith("sha256="):
        return False

    expected = hmac.new(
        settings.WHATSAPP_APP_SECRET.encode("utf-8"),
        raw_body,
        hashlib.sha256,
    ).hexdigest()
    received = signature_header.split("=", 1)[1]
    return hmac.compare_digest(expected.encode("utf-8"), received.encode("utf-8"))


def _extract_meta_error(resp: httpx.Response) -> tuple[int | None, str]:
    meta_code = None
    err_msg = resp.text
    try:
        err_obj = resp.json().get("error", {})
        meta_code = err_obj.get("code")
        err_msg = err_obj.get("message", resp.text)
    except Exception:
        pass
    return meta_code, err_msg


async def _post_graph(payload: dict) -> dict:
    url = f"https://graph.facebook.com/{settings.GRAPH_API_VERSION}/{settings.PHONE_NUMBER_ID}/messages"
    headers = {
        "Authorization": f"Bearer {settings.WHATSAPP_TOKEN}",
        "Content-Type": "application/json",
    }

    last_exc: Exception | None = None
    async with httpx.AsyncClient(timeout=15.0) as client:
        for attempt in range(3):
            try:
                resp = await client.post(url, json=payload, headers=headers)

                if resp.status_code < 300:
                    return resp.json()

                meta_code, err_msg = _extract_meta_error(resp)
                if meta_code == 190 or resp.status_code == 401:
                    logger.critical(
                        "WHATSAPP_TOKEN is expired or invalid (Meta error 190). "
                        "Replace immediately with a permanent System User token."
                    )
                    raise WhatsAppAPIError(resp.status_code, err_msg, meta_code)

                if resp.status_code in (429, 500, 502, 503, 504):
                    last_exc = WhatsAppAPIError(resp.status_code, err_msg, meta_code)
                    if attempt < 2:
                        await asyncio.sleep(1.5 * (attempt + 1))
                    continue

                raise WhatsAppAPIError(resp.status_code, err_msg, meta_code)
            except httpx.RequestError as exc:
                last_exc = exc
                if attempt < 2:
                    await asyncio.sleep(1.5 * (attempt + 1))

    raise WhatsAppAPIError(503, f"WhatsApp API request failed after retries: {last_exc}")


def normalize_audio_mime(raw_mime: str | None) -> str:
    """Strip codec suffixes like 'audio/ogg; codecs=opus' -> 'audio/ogg'.

    Defaults to 'audio/ogg' only when missing/blank so downstream validation
    can explicitly reject non-audio MIME types such as 'video/mp4'.
    """
    if not raw_mime or not raw_mime.strip():
        return "audio/ogg"
    return raw_mime.split(";", 1)[0].strip().lower()


def _parse_file_size(raw_size: object) -> int | None:
    if isinstance(raw_size, bool):
        return None
    if isinstance(raw_size, int):
        return raw_size
    if isinstance(raw_size, str):
        stripped = raw_size.strip()
        if stripped.isdigit():
            return int(stripped)
    return None


async def download_media(media_id: str, max_bytes: int = MAX_AUDIO_BYTES) -> tuple[bytes, str]:
    """Fetch media metadata from Meta Graph API and stream-download binary audio safely."""
    if not isinstance(media_id, str) or not _MEDIA_ID_RE.fullmatch(media_id):
        raise WhatsAppAPIError(400, "Invalid media ID.")

    meta_url = f"https://graph.facebook.com/{settings.GRAPH_API_VERSION}/{media_id}"
    headers = {"Authorization": f"Bearer {settings.WHATSAPP_TOKEN}"}

    async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
        meta_resp = await client.get(meta_url, headers=headers)
        if meta_resp.status_code >= 300:
            meta_code, err_msg = _extract_meta_error(meta_resp)
            if meta_code == 190 or meta_resp.status_code == 401:
                logger.critical("WHATSAPP_TOKEN expired during media lookup (Meta error 190).")
            raise WhatsAppAPIError(meta_resp.status_code, err_msg, meta_code)

        meta_data = meta_resp.json()
        download_url = meta_data.get("url", "")
        if not isinstance(download_url, str) or not _is_trusted_media_url(download_url):
            raise WhatsAppAPIError(502, "Meta returned an untrusted or invalid media download URL.")

        declared_size = _parse_file_size(meta_data.get("file_size"))
        if declared_size is not None and declared_size > max_bytes:
            raise MediaTooLargeError(f"Media size {declared_size} exceeds {max_bytes} bytes.")

        mime_type = normalize_audio_mime(meta_data.get("mime_type"))

        buf = bytearray()
        async with client.stream("GET", download_url, headers=headers) as stream_resp:
            if stream_resp.status_code >= 300:
                raise WhatsAppAPIError(stream_resp.status_code, "Failed to download WhatsApp media.")

            async for chunk in stream_resp.aiter_bytes(chunk_size=65536):
                buf.extend(chunk)
                if len(buf) > max_bytes:
                    raise MediaTooLargeError(f"Streamed media exceeded {max_bytes} bytes.")

    return bytes(buf), mime_type


async def send_text_message(to: str, body: str) -> dict:
    payload = {
        "messaging_product": "whatsapp",
        "recipient_type": "individual",
        "to": to,
        "type": "text",
        "text": {"preview_url": False, "body": body[:4096]},
    }
    return await _post_graph(payload)


async def send_reminder_template(to: str, task: str) -> dict:
    """Send pre-approved Utility template when outside the 24-hour user reply window."""
    clean_task = " ".join(task.split())[:900]
    payload = {
        "messaging_product": "whatsapp",
        "to": to,
        "type": "template",
        "template": {
            "name": settings.WHATSAPP_TEMPLATE_NAME,
            "language": {"code": settings.WHATSAPP_TEMPLATE_LANG},
            "components": [
                {
                    "type": "body",
                    "parameters": [{"type": "text", "text": clean_task}],
                }
            ],
        },
    }
    return await _post_graph(payload)


async def send_reminder_with_fallback(
    to: str,
    task: str,
    local_time_str: str,
    recurrence: str,
    last_inbound_at: datetime | None,
) -> None:
    """Use free-form text inside the 24h customer window; fall back to Utility template outside it."""
    in_window = (
        last_inbound_at is not None
        and (utcnow_naive() - last_inbound_at) < WINDOW_SAFETY_MARGIN
    )

    if in_window:
        suffix = f"\nRepeats: {recurrence}" if recurrence != "none" else ""
        msg = f"*Reminder*\n{task}\nScheduled: {local_time_str}{suffix}"
        try:
            await send_text_message(to, msg)
            return
        except WhatsAppAPIError as exc:
            if exc.meta_code != 131047:
                raise
            logger.info("24h window closed for %s (131047); falling back to Utility template.", to)

    await send_reminder_template(to, f"{task} ({local_time_str})")
