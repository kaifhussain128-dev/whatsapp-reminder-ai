from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pytest

from app.ai_parser import (
    GEMINI_TIMEOUT_MS,
    MAX_INLINE_AUDIO_BYTES,
    ParsedCommand,
    _call_gemini_audio_sync,
    _call_gemini_text_sync,
    _fast_path_command,
    _get_client,
    _normalize_audio_mime,
    _parse_interaction_output,
    close_client,
    iso_to_utc_naive,
    parse_audio_message,
    parse_user_message,
)
from app.config import Settings
from app.database import ProcessedMessage, Reminder, SessionLocal, User, utcnow_naive
from app.scheduler import process_due_reminders
from app.whatsapp import (
    MediaTooLargeError,
    WhatsAppAPIError,
    download_media,
    normalize_audio_mime,
    send_reminder_with_fallback,
    verify_webhook_signature,
)
from tests.conftest import sign_payload


def _webhook_text_event(wamid: str, sender: str, text: str) -> dict:
    return {
        "object": "whatsapp_business_account",
        "entry": [
            {
                "changes": [
                    {
                        "value": {
                            "messages": [
                                {
                                    "id": wamid,
                                    "from": sender,
                                    "type": "text",
                                    "text": {"body": text},
                                }
                            ]
                        }
                    }
                ]
            }
        ],
    }


def _webhook_audio_event(wamid: str, sender: str, media_id: str) -> dict:
    return {
        "object": "whatsapp_business_account",
        "entry": [
            {
                "changes": [
                    {
                        "value": {
                            "messages": [
                                {
                                    "id": wamid,
                                    "from": sender,
                                    "type": "audio",
                                    "audio": {"id": media_id, "mime_type": "audio/ogg; codecs=opus"},
                                }
                            ]
                        }
                    }
                ]
            }
        ],
    }


def test_health_and_webhook_verification(client):
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["scheduler_running"] is True

    ok = client.get(
        "/webhook",
        params={"hub.mode": "subscribe", "hub.verify_token": "verify-me-123", "hub.challenge": "998877"},
    )
    assert ok.status_code == 200
    assert ok.text == "998877"

    bad = client.get(
        "/webhook",
        params={"hub.mode": "subscribe", "hub.verify_token": "wrong-token", "hub.challenge": "998877"},
    )
    assert bad.status_code == 403


def test_webhook_rejects_invalid_hmac_signature(client):
    payload = _webhook_text_event("wamid.sig.1", "919999999999", "help")
    resp = client.post("/webhook", json=payload, headers={"X-Hub-Signature-256": "sha256=deadbeef"})
    assert resp.status_code == 403


def test_webhook_deduplicates_wamid(client, monkeypatch):
    mock_send = AsyncMock(return_value={"messages": [{"id": "out.1"}]})
    monkeypatch.setattr("app.main.send_text_message", mock_send)

    payload = _webhook_text_event("wamid.dup.1", "919999999999", "help")
    raw, headers = sign_payload(payload)

    r1 = client.post("/webhook", content=raw, headers=headers)
    r2 = client.post("/webhook", content=raw, headers=headers)

    assert r1.status_code == 200
    assert r2.status_code == 200
    assert mock_send.await_count == 1


def test_text_create_list_cancel_and_timezone_flow(client, monkeypatch):
    sent_messages: list[tuple[str, str]] = []

    async def fake_send(to: str, body: str):
        sent_messages.append((to, body))
        return {}

    future_iso = (datetime.now(timezone.utc) + timedelta(hours=3)).isoformat()
    mock_parse = AsyncMock(
        return_value=ParsedCommand(
            action="create",
            task="Submit lab report",
            remind_at_iso=future_iso,
            recurrence="none",
        )
    )
    monkeypatch.setattr("app.main.send_text_message", fake_send)
    monkeypatch.setattr("app.main.parse_user_message", mock_parse)

    # 1. Create reminder
    raw, headers = sign_payload(_webhook_text_event("wamid.1", "919876543210", "Remind me to submit lab report"))
    assert client.post("/webhook", content=raw, headers=headers).status_code == 200
    assert "Reminder *#1* set!" in sent_messages[-1][1]

    # 2. List reminders (restore real fast-path parser)
    from app.ai_parser import parse_user_message as real_parser

    monkeypatch.setattr("app.main.parse_user_message", real_parser)
    raw, headers = sign_payload(_webhook_text_event("wamid.2", "919876543210", "list"))
    assert client.post("/webhook", content=raw, headers=headers).status_code == 200
    assert "#1 • Submit lab report" in sent_messages[-1][1]

    # 3. Cancel reminder
    raw, headers = sign_payload(_webhook_text_event("wamid.3", "919876543210", "cancel 1"))
    assert client.post("/webhook", content=raw, headers=headers).status_code == 200
    assert "Cancelled reminder #1" in sent_messages[-1][1]

    # 4. Reject invalid timezone & accept valid timezone
    raw, headers = sign_payload(_webhook_text_event("wamid.4", "919876543210", "tz Mars/Olympus"))
    assert client.post("/webhook", content=raw, headers=headers).status_code == 200
    assert "Invalid timezone" in sent_messages[-1][1]

    raw, headers = sign_payload(_webhook_text_event("wamid.5", "919876543210", "tz UTC"))
    assert client.post("/webhook", content=raw, headers=headers).status_code == 200
    assert "Timezone updated to *UTC*" in sent_messages[-1][1]


def test_voice_note_creates_reminder(client, monkeypatch):
    sent_messages: list[tuple[str, str]] = []

    async def fake_send(to: str, body: str):
        sent_messages.append((to, body))
        return {}

    future_iso = (datetime.now(timezone.utc) + timedelta(hours=2)).isoformat()
    monkeypatch.setattr("app.main.send_text_message", fake_send)
    monkeypatch.setattr("app.main.download_media", AsyncMock(return_value=(b"OggS-fake-audio", "audio/ogg")))
    monkeypatch.setattr(
        "app.main.parse_audio_message",
        AsyncMock(
            return_value=ParsedCommand(
                action="create",
                transcript="Remind me to call mentor in two hours",
                task="Call mentor",
                remind_at_iso=future_iso,
                recurrence="none",
            )
        ),
    )

    raw, headers = sign_payload(_webhook_audio_event("wamid.audio.1", "919111111111", "media-999"))
    resp = client.post("/webhook", content=raw, headers=headers)
    assert resp.status_code == 200
    assert "Task: Call mentor" in sent_messages[-1][1]
    assert "Heard: _Remind me to call mentor in two hours_" in sent_messages[-1][1]


def test_voice_note_too_large_sends_graceful_reply(client, monkeypatch):
    sent_messages: list[tuple[str, str]] = []

    async def fake_send(to: str, body: str):
        sent_messages.append((to, body))
        return {}

    monkeypatch.setattr("app.main.send_text_message", fake_send)
    monkeypatch.setattr("app.main.download_media", AsyncMock(side_effect=MediaTooLargeError("too big")))

    raw, headers = sign_payload(_webhook_audio_event("wamid.audio.2", "919111111111", "media-big"))
    assert client.post("/webhook", content=raw, headers=headers).status_code == 200
    assert "too large" in sent_messages[-1][1].lower()


@pytest.mark.asyncio
async def test_24h_window_and_template_fallback(monkeypatch):
    mock_text = AsyncMock(return_value={})
    mock_tpl = AsyncMock(return_value={})
    monkeypatch.setattr("app.whatsapp.send_text_message", mock_text)
    monkeypatch.setattr("app.whatsapp.send_reminder_template", mock_tpl)

    # Inside 24h window -> free-form text
    await send_reminder_with_fallback(
        to="919000000001",
        task="Drink water",
        local_time_str="26 Dec 2026, 05:00 PM IST",
        recurrence="none",
        last_inbound_at=utcnow_naive() - timedelta(hours=1),
    )
    assert mock_text.await_count == 1
    assert mock_tpl.await_count == 0

    # Outside 24h window -> Utility template directly
    await send_reminder_with_fallback(
        to="919000000001",
        task="Pay rent",
        local_time_str="28 Dec 2026, 09:00 AM IST",
        recurrence="monthly",
        last_inbound_at=utcnow_naive() - timedelta(hours=25),
    )
    assert mock_tpl.await_count == 1

    # Inside window locally, but Meta rejects with 131047 -> fallback to Utility template
    monkeypatch.setattr(
        "app.whatsapp.send_text_message",
        AsyncMock(side_effect=WhatsAppAPIError(400, "Re-engagement message", meta_code=131047)),
    )
    await send_reminder_with_fallback(
        to="919000000001",
        task="Doctor visit",
        local_time_str="27 Dec 2026, 10:00 AM IST",
        recurrence="none",
        last_inbound_at=utcnow_naive() - timedelta(hours=2),
    )
    assert mock_tpl.await_count == 2


@pytest.mark.asyncio
async def test_scheduler_delivery_recurrence_crash_recovery_and_pruning(monkeypatch):
    mock_deliver = AsyncMock(return_value=None)
    monkeypatch.setattr("app.scheduler.send_reminder_with_fallback", mock_deliver)

    now = utcnow_naive()
    with SessionLocal() as db:
        db.add(User(phone="919222222222", timezone="Asia/Kolkata", last_inbound_at=now))
        # Due recurring reminder
        db.add(
            Reminder(
                user_phone="919222222222",
                task="Daily standup",
                remind_at=now - timedelta(minutes=1),
                recurrence="daily",
                status="pending",
            )
        )
        # Stale 'sending' lock simulating a crashed worker 10 minutes ago
        db.add(
            Reminder(
                user_phone="919222222222",
                task="Recovered task",
                remind_at=now - timedelta(minutes=10),
                recurrence="none",
                status="sending",
                updated_at=now - timedelta(minutes=10),
            )
        )
        # Old dedup entry >7 days ago
        db.add(ProcessedMessage(wamid="wamid.old", received_at=now - timedelta(days=8)))
        db.commit()

    await process_due_reminders()

    assert mock_deliver.await_count == 2
    with SessionLocal() as db:
        reminders = db.query(Reminder).order_by(Reminder.id.asc()).all()
        assert reminders[0].status == "sent"
        assert reminders[1].status == "sent"
        # Third row spawned automatically for tomorrow's daily recurrence
        assert len(reminders) == 3
        assert reminders[2].status == "pending"
        assert reminders[2].task == "Daily standup"
        assert reminders[2].remind_at > now
        # Old dedup row pruned
        assert db.get(ProcessedMessage, "wamid.old") is None


def test_utilities_mime_and_database_url_normalization():
    assert normalize_audio_mime("audio/ogg; codecs=opus") == "audio/ogg"
    assert normalize_audio_mime("audio/mp4") == "audio/mp4"
    assert normalize_audio_mime(None) == "audio/ogg"

    s = Settings(
        WHATSAPP_TOKEN="t",
        PHONE_NUMBER_ID="p",
        WEBHOOK_VERIFY_TOKEN="v",
        GEMINI_API_KEY="g",
        DATABASE_URL="postgres://user:pass@host:5432/db",
    )
    assert s.DATABASE_URL == "postgresql://user:pass@host:5432/db"
    assert s.GEMINI_MODEL == "gemini-3.5-flash-lite"


def test_webhook_rejects_invalid_and_non_object_json(client):
    import hashlib
    import hmac

    bad_raw = b"{not-valid-json"
    sig = hmac.new(b"super-secret-app-key", bad_raw, hashlib.sha256).hexdigest()
    resp = client.post(
        "/webhook",
        content=bad_raw,
        headers={"Content-Type": "application/json", "X-Hub-Signature-256": f"sha256={sig}"},
    )
    assert resp.status_code == 400

    list_raw = b"[1, 2, 3]"
    sig_list = hmac.new(b"super-secret-app-key", list_raw, hashlib.sha256).hexdigest()
    resp_list = client.post(
        "/webhook",
        content=list_raw,
        headers={"Content-Type": "application/json", "X-Hub-Signature-256": f"sha256={sig_list}"},
    )
    assert resp_list.status_code == 400


def test_past_reminder_is_rejected(client, monkeypatch):
    sent_messages: list[tuple[str, str]] = []

    async def fake_send(to: str, body: str):
        sent_messages.append((to, body))
        return {}

    past_iso = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
    monkeypatch.setattr("app.main.send_text_message", fake_send)
    monkeypatch.setattr(
        "app.main.parse_user_message",
        AsyncMock(
            return_value=ParsedCommand(
                action="create",
                task="Expired task",
                remind_at_iso=past_iso,
                recurrence="none",
            )
        ),
    )

    raw, headers = sign_payload(_webhook_text_event("wamid.past.1", "919333333333", "Remind me an hour ago"))
    assert client.post("/webhook", content=raw, headers=headers).status_code == 200
    assert "already in the past" in sent_messages[-1][1].lower()


def test_fast_path_commands_and_iso_parsing():
    assert _fast_path_command("HELP").action == "help"
    assert _fast_path_command("/help").action == "help"
    assert _fast_path_command("hi!").action == "help"
    assert _fast_path_command("hey").action == "help"
    assert _fast_path_command("my reminders").action == "list"
    assert _fast_path_command("/list").action == "list"
    assert _fast_path_command("show my reminders?").action == "list"
    assert _fast_path_command("upcoming reminders").action == "list"
    cancelled = _fast_path_command("delete #42")
    assert cancelled is not None and cancelled.action == "cancel" and cancelled.reminder_id == 42
    cancelled_word = _fast_path_command("/cancel reminder #7")
    assert cancelled_word is not None and cancelled_word.action == "cancel" and cancelled_word.reminder_id == 7
    cancelled_spaces = _fast_path_command("cancel   12")
    assert cancelled_spaces is not None and cancelled_spaces.action == "cancel" and cancelled_spaces.reminder_id == 12
    tz_cmd = _fast_path_command("set timezone America/New_York")
    assert tz_cmd is not None and tz_cmd.action == "set_timezone" and tz_cmd.timezone_name == "America/New_York"
    tz_slash = _fast_path_command("/tz Asia/Kolkata")
    assert tz_slash is not None and tz_slash.action == "set_timezone" and tz_slash.timezone_name == "Asia/Kolkata"
    assert _fast_path_command("remind me to buy milk tomorrow at 8am") is None
    assert _fast_path_command("hi remind me to call mom at 5pm") is None
    assert _fast_path_command("   ") is None

    assert iso_to_utc_naive(" 2026-12-27T09:00:00+05:30 ", "UTC") == datetime(2026, 12, 27, 3, 30)
    assert iso_to_utc_naive("2026-12-27T09:00:00Z", "Asia/Kolkata") == datetime(2026, 12, 27, 9, 0)
    assert iso_to_utc_naive("2026-12-27T09:00:00", "Asia/Kolkata") == datetime(2026, 12, 27, 3, 30)
    assert iso_to_utc_naive("2026-12-27", "Asia/Kolkata") == datetime(2026, 12, 27, 3, 30)


def test_interactions_api_text_and_audio_contract(monkeypatch):
    import base64

    captured_calls: list[dict] = []

    class FakeInteraction:
        status = "completed"
        output_text = (
            '{"action":"create","task":"Buy groceries",'
            '"remind_at_iso":"2026-12-28T10:00:00+05:30","recurrence":"none"}'
        )

    class FakeInteractions:
        def create(self, **kwargs):
            captured_calls.append(kwargs)
            return FakeInteraction()

    class FakeClient:
        interactions = FakeInteractions()

    monkeypatch.setattr("app.ai_parser._get_client", lambda: FakeClient())

    txt_cmd = _call_gemini_text_sync("buy groceries tomorrow at 10am", "Asia/Kolkata")
    aud_cmd = _call_gemini_audio_sync(b"OggS-audio", "audio/ogg; codecs=opus", "Asia/Kolkata")

    assert txt_cmd.action == "create" and txt_cmd.task == "Buy groceries"
    assert aud_cmd.action == "create" and aud_cmd.task == "Buy groceries"
    assert len(captured_calls) == 2

    expected_schema = ParsedCommand.model_json_schema()
    assert expected_schema.get("additionalProperties") is False

    for call_kwargs in captured_calls:
        assert call_kwargs["model"] == "gemini-3.5-flash-lite"
        assert call_kwargs["store"] is False
        assert "Asia/Kolkata" in call_kwargs["system_instruction"]
        assert call_kwargs["response_format"] == {
            "type": "text",
            "mime_type": "application/json",
            "schema": expected_schema,
        }
        assert "temperature" not in call_kwargs
        assert "top_p" not in call_kwargs
        assert "top_k" not in call_kwargs
        assert "response_mime_type" not in call_kwargs
        assert "generation_config" not in call_kwargs

    # Verify text input shape
    assert captured_calls[0]["input"] == "buy groceries tomorrow at 10am"

    # Verify inline base64 audio payload shape
    audio_input = captured_calls[1]["input"]
    assert isinstance(audio_input, list) and len(audio_input) == 2
    assert audio_input[0] == {
        "type": "audio",
        "data": base64.b64encode(b"OggS-audio").decode("utf-8"),
        "mime_type": "audio/ogg",
    }
    assert audio_input[1]["type"] == "text"


@pytest.mark.asyncio
async def test_interactions_api_edge_cases_and_fallbacks(monkeypatch):
    # Blank text input short-circuits without calling Gemini
    blank_res = await parse_user_message("   ", "Asia/Kolkata")
    assert blank_res.action == "unknown"

    # Empty audio short-circuits without calling Gemini
    empty_res = await parse_audio_message(b"", "audio/ogg", "Asia/Kolkata")
    assert empty_res.action == "unknown"
    assert "empty" in (empty_res.reply or "").lower()

    # Oversized audio short-circuits without calling Gemini
    big_res = await parse_audio_message(b"x" * (MAX_INLINE_AUDIO_BYTES + 1), "audio/ogg", "Asia/Kolkata")
    assert big_res.action == "unknown"
    assert "too large" in (big_res.reply or "").lower()

    # Audio MIME normalization & unsupported format rejection
    assert normalize_audio_mime("video/mp4") == "video/mp4"
    assert normalize_audio_mime("   ") == "audio/ogg"
    assert _normalize_audio_mime("audio/ogg; codecs=opus") == "audio/ogg"
    assert _normalize_audio_mime("audio/mp4") == "audio/m4a"
    assert _normalize_audio_mime("audio/x-m4a") == "audio/m4a"
    for unsupported in ("audio/amr", "audio/alaw", "audio/mulaw", "audio/l16", "video/mp4"):
        assert _normalize_audio_mime(unsupported) is None
    assert _normalize_audio_mime(None) == "audio/ogg"

    amr_res = await parse_audio_message(b"#!AMR\nfake", "audio/amr", "Asia/Kolkata")
    assert amr_res.action == "unknown"
    assert "isn't supported" in (amr_res.reply or "").lower()

    vid_res = await parse_audio_message(b"fake-video", "video/mp4", "Asia/Kolkata")
    assert vid_res.action == "unknown"
    assert "isn't supported" in (vid_res.reply or "").lower()

    from pydantic import ValidationError

    # Whitespace-only fields normalized to None; non-positive reminder_id cleared; extra fields rejected
    parsed_ws = ParsedCommand(action="unknown", task="   ", reply="  ")
    assert parsed_ws.task is None and parsed_ws.reply is None
    assert ParsedCommand(action="cancel", reminder_id=0).reminder_id is None
    assert ParsedCommand(action="cancel", reminder_id=-5).reminder_id is None
    assert ParsedCommand(action="cancel", reminder_id=3).reminder_id == 3
    with pytest.raises(ValidationError):
        ParsedCommand.model_validate_json('{"action":"help","unexpected":123}')

    # Client timeout configured via http_options and close_client resets cleanly
    close_client()
    real_client = _get_client()
    assert real_client.interactions.sdk_configuration.timeout_ms == GEMINI_TIMEOUT_MS
    close_client()
    import app.ai_parser as ai_parser_mod

    assert ai_parser_mod._client is None

    # Allowlist status rejects non-completed states; empty/None output_text & invalid JSON fall back gracefully
    for bad_status in ("failed", "cancelled", "incomplete", "budget_exceeded", "in_progress", "requires_action", None):
        with pytest.raises(ValueError):
            _parse_interaction_output(
                type("I", (), {"status": bad_status, "output_text": '{"action":"help"}'})()
            )

    bad_responses = [
        type("I", (), {"status": "completed", "output_text": None})(),
        type("I", (), {"status": "completed", "output_text": "   "})(),
        type("I", (), {"status": "completed", "output_text": "{not-json"})(),
        type("I", (), {"status": "budget_exceeded", "output_text": '{"action":"help"}'})(),
        type("I", (), {"status": "in_progress", "output_text": '{"action":"help"}'})(),
        type("I", (), {"status": "requires_action", "output_text": '{"action":"help"}'})(),
        type("I", (), {"status": "completed", "output_text": '{"action":"help","extra_key":true}'})(),
    ]
    for bad in bad_responses:
        class FakeInteractions:
            def create(self, **kwargs):
                return bad

        class FakeClient:
            interactions = FakeInteractions()

        monkeypatch.setattr("app.ai_parser._get_client", lambda: FakeClient())
        txt_fb = await parse_user_message("remind me tomorrow", "Asia/Kolkata")
        aud_fb = await parse_audio_message(b"OggS", "audio/ogg", "Asia/Kolkata")
        assert txt_fb.action == "unknown" and txt_fb.reply
        assert aud_fb.action == "unknown" and aud_fb.reply


@pytest.mark.asyncio
async def test_scheduler_retry_preserves_recurring_schedule_and_spawns_on_permanent_failure(monkeypatch):
    monkeypatch.setattr(
        "app.scheduler.send_reminder_with_fallback",
        AsyncMock(side_effect=RuntimeError("transient network error")),
    )

    now = utcnow_naive()
    original_remind_at = now - timedelta(minutes=1)
    with SessionLocal() as db:
        db.add(User(phone="919444444444", timezone="Asia/Kolkata", last_inbound_at=now))
        db.add(
            Reminder(
                user_phone="919444444444",
                task="Evening pill",
                remind_at=original_remind_at,
                recurrence="daily",
                status="pending",
                retry_count=0,
            )
        )
        db.commit()

    # Attempt 1 fails -> stays pending, next_retry_at set ~2 min ahead, remind_at unchanged
    await process_due_reminders()
    with SessionLocal() as db:
        rem = db.query(Reminder).one()
        assert rem.status == "pending"
        assert rem.retry_count == 1
        assert rem.remind_at == original_remind_at
        assert rem.next_retry_at is not None and rem.next_retry_at > now

        # Force due again for final failure check (retry_count = 2 -> 3)
        rem.retry_count = 2
        rem.next_retry_at = now - timedelta(seconds=5)
        db.commit()

    # Attempt 3 fails permanently -> marked failed, next daily occurrence still created
    await process_due_reminders()
    with SessionLocal() as db:
        rows = db.query(Reminder).order_by(Reminder.id.asc()).all()
        assert len(rows) == 2
        assert rows[0].status == "failed"
        assert rows[0].retry_count == 3
        assert rows[0].next_retry_at is None
        assert rows[1].status == "pending"
        assert rows[1].task == "Evening pill"
        assert rows[1].remind_at > now


def test_verify_webhook_signature_helper(client, monkeypatch):
    import hashlib
    import hmac

    body = b'{"hello":"world"}'
    valid_sig = "sha256=" + hmac.new(b"super-secret-app-key", body, hashlib.sha256).hexdigest()
    assert verify_webhook_signature(body, valid_sig) is True
    assert verify_webhook_signature(body, None) is False
    assert verify_webhook_signature(body, "sha256=bad") is False
    # Non-ASCII signature header must return False, never raise TypeError (HTTP 500)
    assert verify_webhook_signature(body, "sha256=café") is False

    # Fail closed when WHATSAPP_APP_SECRET is empty unless ALLOW_UNSIGNED_WEBHOOKS=True
    monkeypatch.setattr("app.whatsapp.settings.WHATSAPP_APP_SECRET", "")
    monkeypatch.setattr("app.whatsapp.settings.ALLOW_UNSIGNED_WEBHOOKS", False)
    assert verify_webhook_signature(body, None) is False
    monkeypatch.setattr("app.whatsapp.settings.ALLOW_UNSIGNED_WEBHOOKS", True)
    assert verify_webhook_signature(body, None) is True

    # Non-ASCII hub.verify_token returns 403 cleanly, never HTTP 500
    bad_token = client.get(
        "/webhook",
        params={"hub.mode": "subscribe", "hub.verify_token": "café-token", "hub.challenge": "123"},
    )
    assert bad_token.status_code == 403


def test_interactions_wire_contract_with_mock_transport(monkeypatch):
    import base64
    import json

    import httpx
    from google import genai

    recorded: list[tuple[str, str, dict, dict | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        recorded.append(
            (
                request.method,
                str(request.url),
                json.loads(request.content.decode("utf-8")),
                request.extensions.get("timeout"),
            )
        )
        return httpx.Response(
            200,
            json={
                "id": "int-wire-1",
                "status": "completed",
                "steps": [
                    {
                        "type": "model_output",
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(
                                    {
                                        "action": "create",
                                        "task": "Call doctor",
                                        "remind_at_iso": "2026-12-28T10:00:00+05:30",
                                        "recurrence": "none",
                                    }
                                ),
                            }
                        ],
                    }
                ],
            },
        )

    real_client = genai.Client(
        api_key="wire-test-key",
        http_options={
            "timeout": GEMINI_TIMEOUT_MS,
            "httpx_client": httpx.Client(transport=httpx.MockTransport(handler)),
        },
    )
    try:
        monkeypatch.setattr("app.ai_parser._get_client", lambda: real_client)

        txt_res = _call_gemini_text_sync("call doctor tomorrow at 10am", "Asia/Kolkata")
        aud_res = _call_gemini_audio_sync(b"OggS-wire", "audio/ogg; codecs=opus", "Asia/Kolkata")

        assert txt_res.action == "create" and txt_res.task == "Call doctor"
        assert aud_res.action == "create" and aud_res.task == "Call doctor"
        assert len(recorded) == 2

        for method, url, payload, timeout in recorded:
            assert method == "POST"
            assert url.endswith("/v1/interactions")
            assert payload["model"] == "gemini-3.5-flash-lite"
            assert payload["store"] is False
            assert payload["response_format"]["type"] == "text"
            assert payload["response_format"]["mime_type"] == "application/json"
            assert payload["response_format"]["schema"] == ParsedCommand.model_json_schema()
            assert timeout is not None and timeout["read"] == 30.0

        audio_wire_input = recorded[1][2]["input"]
        assert isinstance(audio_wire_input, list) and audio_wire_input[0]["type"] == "user_input"
        content_blocks = audio_wire_input[0]["content"]
        assert content_blocks[0]["type"] == "audio"
        assert content_blocks[0]["data"] == base64.b64encode(b"OggS-wire").decode("utf-8")
        assert content_blocks[0]["mime_type"] == "audio/ogg"
    finally:
        real_client.close()


@pytest.mark.asyncio
async def test_download_media_security_and_limits(monkeypatch):
    import httpx

    # Invalid media_id / path traversal rejected before network call
    with pytest.raises(WhatsAppAPIError) as exc_id:
        await download_media("../me/messages")
    assert exc_id.value.status_code == 400

    real_async_client = httpx.AsyncClient

    class _FakeAsyncClient:
        def __init__(self, handler, **kwargs):
            self._inner = real_async_client(transport=httpx.MockTransport(handler))

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            await self._inner.aclose()

        async def get(self, url, **kwargs):
            return await self._inner.get(url, **kwargs)

        def stream(self, method, url, **kwargs):
            return self._inner.stream(method, url, **kwargs)

    # Disallowed download host rejected
    def bad_host_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"url": "https://evil.example.com/audio.ogg", "mime_type": "audio/ogg"},
        )

    monkeypatch.setattr(
        "app.whatsapp.httpx.AsyncClient",
        lambda **kw: _FakeAsyncClient(bad_host_handler, **kw),
    )
    with pytest.raises(WhatsAppAPIError) as exc_host:
        await download_media("media-123")
    assert exc_host.value.status_code == 502

    # String file_size over cap rejected
    def oversized_meta_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "url": "https://lookaside.fbsbx.com/whatsapp_business/attachments/?mid=1",
                "mime_type": "audio/ogg",
                "file_size": "500",
            },
        )

    monkeypatch.setattr(
        "app.whatsapp.httpx.AsyncClient",
        lambda **kw: _FakeAsyncClient(oversized_meta_handler, **kw),
    )
    with pytest.raises(MediaTooLargeError):
        await download_media("media-big", max_bytes=100)

    # Streaming byte cap enforced even when file_size omitted
    def streaming_big_handler(req: httpx.Request) -> httpx.Response:
        if "graph.facebook.com" in str(req.url):
            return httpx.Response(
                200,
                json={
                    "url": "https://mmg.whatsapp.net/v/t62.1234/voice.ogg",
                    "mime_type": "audio/ogg; codecs=opus",
                },
            )
        return httpx.Response(200, content=b"A" * 200)

    monkeypatch.setattr(
        "app.whatsapp.httpx.AsyncClient",
        lambda **kw: _FakeAsyncClient(streaming_big_handler, **kw),
    )
    with pytest.raises(MediaTooLargeError):
        await download_media("media-stream", max_bytes=100)

    # Meta error 190 raised cleanly
    def expired_token_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={"error": {"code": 190, "message": "Session has expired"}},
        )

    monkeypatch.setattr(
        "app.whatsapp.httpx.AsyncClient",
        lambda **kw: _FakeAsyncClient(expired_token_handler, **kw),
    )
    with pytest.raises(WhatsAppAPIError) as exc_190:
        await download_media("media-190")
    assert exc_190.value.meta_code == 190


def test_malformed_webhook_shapes_and_silent_reactions(client, monkeypatch):
    mock_send = AsyncMock(return_value={})
    monkeypatch.setattr("app.main.send_text_message", mock_send)

    # Malformed shapes return 200 without crashing
    for bad_payload in (
        {"object": "whatsapp_business_account", "entry": None},
        {"object": "whatsapp_business_account", "entry": [{"changes": "not-a-list"}]},
        {
            "object": "whatsapp_business_account",
            "entry": [
                {
                    "changes": [
                        {
                            "value": {
                                "messages": [
                                    {"id": "wamid.mal.1", "from": "919111111111", "type": "audio", "audio": None},
                                    {"id": "wamid.mal.2", "from": "919111111111", "type": "text", "text": None},
                                ]
                            }
                        }
                    ]
                }
            ],
        },
    ):
        raw, headers = sign_payload(bad_payload)
        assert client.post("/webhook", content=raw, headers=headers).status_code == 200

    # Non-actionable message types are silently ignored (no help reply)
    for silent_idx, silent_type in enumerate(("reaction", "ephemeral", "system")):
        payload = {
            "object": "whatsapp_business_account",
            "entry": [
                {
                    "changes": [
                        {
                            "value": {
                                "messages": [
                                    {
                                        "id": f"wamid.silent.{silent_idx}",
                                        "from": "919111111111",
                                        "type": silent_type,
                                    }
                                ]
                            }
                        }
                    ]
                }
            ],
        }
        raw, headers = sign_payload(payload)
        assert client.post("/webhook", content=raw, headers=headers).status_code == 200

    assert mock_send.await_count == 0
