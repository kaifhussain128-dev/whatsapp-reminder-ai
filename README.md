# WhatsApp Reminder AI (Production Ready)

Production FastAPI + APScheduler + Gemini + WhatsApp Cloud API (`v27.0`) reminder assistant with text and voice-note support, 24-hour Utility template fallback, HMAC webhook verification, atomic crash-safe delivery, and automated `pytest` tests.

## Quick Start (Windows PowerShell)

```powershell
.\setup_and_test.ps1
```

## Run Locally

1. Copy `.env.example` to `.env` and fill in your credentials.
2. Run:
   ```powershell
   uvicorn app.main:app --reload --port 8000
   ```
3. Check `http://localhost:8000/health`.

## Production Deployment Checklist

1. **Permanent Meta System User Token:**
   - Meta Business Suite -> Business Settings -> Users -> System Users -> Add (Admin).
   - Assign **Full control** of your Meta App plus both **WhatsApp Account** and **Messaging Account**.
   - Generate a **Never-expiring** token with `whatsapp_business_messaging`, `whatsapp_business_management`, and `business_management`.
2. **Utility Template (`reminder_alert`):**
   - WhatsApp Manager -> Message Templates -> Create Utility template `reminder_alert` (`en_US`) with body: `Reminder: {{1}}`.
3. **Deploy to Render:**
   - Push this folder to GitHub (never commit `.env`).
   - In Render, click **New -> Blueprint**, connect the repo, and fill in the secret env vars prompted by `render.yaml`.
4. **Connect Webhook & Switch to Live:**
   - Confirm `https://<your-app>.onrender.com/health` returns `{"status":"ok","scheduler_running":true}`.
   - In Meta App Dashboard -> WhatsApp -> Configuration, set Callback URL to `https://<your-app>.onrender.com/webhook`, enter `WEBHOOK_VERIFY_TOKEN`, verify, and subscribe to `messages`.
   - Attach a dedicated production phone number, add a Privacy Policy URL in App Settings -> Basic, and toggle the app to **Live**.
