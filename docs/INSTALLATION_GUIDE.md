# NEXUS Installation Guide

## 1. Windows 10/11 Native Installation (Authoritative Local Environment)

### Prerequisites
- Python `3.12.10` (`python --version`)
- Node.js `v24.16.0` / npm `11.16.0` (`node -v`, `npm -v`)
- Tesseract OCR `v5.4.0.20240606` (`C:\Program Files\Tesseract-OCR\tesseract.exe`, `eng` + `osd`)

### Setup Steps
```powershell
cd C:\Projects\NEXUS

# 1. Create or activate isolated virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Install locked Python dependencies (CPU-only PyTorch)
.\.venv\Scripts\python.exe -m pip install --no-cache-dir `
  -c requirements/constraints.txt `
  -r requirements/core.txt -r requirements/dev.txt -r requirements/document.txt `
  -r requirements/embedding.txt -r requirements/generation.txt -r requirements/vision.txt `
  -r requirements/structured.txt -r requirements/audio.txt

# 3. Verify dependencies & environment headroom
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe scripts/check_environment.py

# 4. Download & SHA-256 verify pinned local AI models explicitly
.\.venv\Scripts\python.exe scripts/download_embedding_model.py
.\.venv\Scripts\python.exe scripts/verify_embedding_model.py
.\.venv\Scripts\python.exe scripts/download_visual_model.py
.\.venv\Scripts\python.exe scripts/verify_visual_model.py
.\.venv\Scripts\python.exe scripts/download_audio_model.py
.\.venv\Scripts\python.exe scripts/verify_audio_model.py
.\.venv\Scripts\python.exe scripts/verify_tesseract.py

# 5. Apply SQLite Alembic migrations through 0019_security_hardening_schema
.\.venv\Scripts\python.exe -m alembic upgrade head

# 6. Install and build NEXUS Frontend
Push-Location frontend
npm install --no-audit --no-fund
npm run typecheck
npm run build
Pop-Location
```

## 2. Containerized Installation (Docker Compose)

```powershell
# Build backend & frontend images (uses pinned CPU requirements + Vite static bundle)
docker compose build

# Start persistent stack bound strictly to 127.0.0.1:8000 (API) & 127.0.0.1:8080 (UI)
docker compose up -d
```

See [DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md) and [CONFIGURATION_GUIDE.md](CONFIGURATION_GUIDE.md) for production environment variables.
