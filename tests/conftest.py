import hashlib
import hmac
import json
import os
import tempfile

# Configure isolated test environment BEFORE importing app modules
_TEST_DB = os.path.join(tempfile.gettempdir(), "whatsapp_reminder_ai_test.db")
os.environ["WHATSAPP_TOKEN"] = "test-permanent-token"
os.environ["PHONE_NUMBER_ID"] = "100000000000001"
os.environ["WHATSAPP_APP_SECRET"] = "super-secret-app-key"
os.environ["WEBHOOK_VERIFY_TOKEN"] = "verify-me-123"
os.environ["GEMINI_API_KEY"] = "test-gemini-key"
os.environ["DATABASE_URL"] = f"sqlite:///{_TEST_DB}"
os.environ["DEFAULT_TIMEZONE"] = "Asia/Kolkata"
os.environ["SCHEDULER_INTERVAL_SECONDS"] = "3600"

import pytest
from fastapi.testclient import TestClient

from app.database import Base, engine, init_db
from app.main import app


@pytest.fixture(autouse=True)
def reset_database():
    Base.metadata.drop_all(bind=engine)
    init_db()
    yield


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def sign_payload(payload: dict) -> tuple[bytes, dict]:
    raw = json.dumps(payload).encode("utf-8")
    sig = hmac.new(b"super-secret-app-key", raw, hashlib.sha256).hexdigest()
    return raw, {"Content-Type": "application/json", "X-Hub-Signature-256": f"sha256={sig}"}
