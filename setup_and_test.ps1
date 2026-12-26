$ErrorActionPreference = "Stop"

Write-Host "==> 1. Creating Python virtual environment (.venv)..." -ForegroundColor Cyan
python -m venv .venv
& ".\.venv\Scripts\Activate.ps1"

Write-Host "==> 2. Installing dependencies + pytest suite..." -ForegroundColor Cyan
python -m pip install --upgrade pip
pip install -r requirements-dev.txt

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "==> Created .env from .env.example (fill in your permanent Meta & Gemini keys before running locally)." -ForegroundColor Yellow
}

Write-Host "==> 3. Running automated pytest test suite..." -ForegroundColor Cyan
pytest -v

Write-Host ""
Write-Host "ALL TESTS PASSED! Next steps to go live on Render:" -ForegroundColor Green
Write-Host "  1. git init && git add . && git commit -m 'Production WhatsApp Reminder AI'"
Write-Host "  2. Push to a new GitHub repo"
Write-Host "  3. Render Dashboard -> New -> Blueprint -> select your GitHub repo"
Write-Host "  4. Paste WHATSAPP_TOKEN (permanent System User token), PHONE_NUMBER_ID, WHATSAPP_APP_SECRET, WEBHOOK_VERIFY_TOKEN, GEMINI_API_KEY"
Write-Host "  5. Meta App Dashboard -> WhatsApp -> Configuration -> set Webhook URL to https://<your-app>.onrender.com/webhook"
