# Text to 3D

Generate 3D models from text descriptions using AI.

**Architecture:**
- **Backend**: FastAPI + Microsoft Trellis 2 (runs on GPU server)
- **Frontend**: Next.js React app (can be hosted anywhere)
- **Storage**: Google Cloud Storage for 3D model artifacts
- **Email**: SendGrid for completion notifications

**Workflow:**
1. User submits text prompt + email on frontend
2. Backend generates image (Replicate) → 3D model (Trellis 2)
3. Files uploaded to GCS, email sent with viewer link
4. User clicks link to view interactive 3D model in browser

---

## Quick Start (Windows)

### Prerequisites

- **Docker Desktop** with WSL 2 backend
- **Node.js 18+** (for frontend)
- **NVIDIA GPU with 24GB+ VRAM** (RTX 3090, RTX 4090, L4, A100)
- **Google Cloud account** with a GCS bucket
- **API Keys:**
  - [Replicate API token](https://replicate.com/account/api-tokens)
  - [HuggingFace token](https://huggingface.co/settings/tokens) (optional)
  - [SendGrid API key](https://app.sendgrid.com/settings/api_keys) (optional)

### 1. Configure Environment

Create/update `.env` in the project root:

```bash
# Required
REPLICATE_API_TOKEN=r8_your_token_here
GCS_BUCKET=your-bucket-name
GOOGLE_CLOUD_PROJECT=your-project-id

# Optional
HF_TOKEN=hf_your_token_here
SENDGRID_API_KEY=SG.your_key_here
SENDGRID_FROM_EMAIL=noreply@yourdomain.com
FRONTEND_URL=http://localhost:3000
```

### 2. Build and Run Backend

```cmd
REM Build Docker image (~45-60 min first time)
docker build -t text-to-3d-api .

REM Authenticate with Google Cloud (one-time)
gcloud auth application-default login

REM Run with GPU
docker run -d --gpus all -p 8080:8080 ^
  -v "%APPDATA%/gcloud:/root/.config/gcloud:ro" ^
  --env-file .env ^
  text-to-3d-api
```

### 3. Run Frontend

```cmd
cd frontend
npm install
npm run dev
```

### 4. Open the App

- **Frontend**: http://localhost:3000
- **API Docs**: http://localhost:8080/docs
- **ReDoc**: http://localhost:8080/redoc

---

## API Documentation

The backend provides auto-generated documentation:

| Endpoint | Description |
|----------|-------------|
| `GET /docs` | Swagger UI - interactive API explorer |
| `GET /redoc` | ReDoc - clean API reference |
| `GET /health` | Health check with GPU/model status |

### Key Endpoints

**Submit a job:**
```bash
curl -X POST http://localhost:8080/api/v1/jobs \
  -H "Content-Type: application/json" \
  -d '{"prompt": "a ceramic coffee mug", "email": "you@email.com"}'
```

**Check job status:**
```bash
curl http://localhost:8080/api/v1/jobs/{job_id}
```

**Get 3D model file:**
```bash
curl http://localhost:8080/api/v1/jobs/{job_id}/files/model.glb
```

---

## SendGrid Setup

To enable email notifications:

1. **Create account**: https://signup.sendgrid.com/ (free tier: 100 emails/day)

2. **Verify sender**: Settings → Sender Authentication → Verify a Single Sender
   - Use your Gmail address as the sender

3. **Create API key**: Settings → API Keys → Create API Key
   - Select "Restricted Access" → Enable "Mail Send"
   - Copy the key (starts with `SG.`)

4. **Update `.env`:**
   ```bash
   SENDGRID_API_KEY=SG.xxxxx
   SENDGRID_FROM_EMAIL=your-verified@email.com
   ```

Without SendGrid configured, emails are logged to console instead.

---

## Project Structure

```
├── backend/
│   ├── app/
│   │   ├── main.py           # FastAPI app entry point
│   │   ├── config.py         # Environment configuration
│   │   ├── models.py         # Pydantic request/response models
│   │   ├── routes/
│   │   │   ├── jobs.py       # Job endpoints
│   │   │   └── health.py     # Health check
│   │   ├── services/
│   │   │   ├── pipeline.py   # Orchestrates generation
│   │   │   ├── image_generation.py
│   │   │   ├── reconstruction.py
│   │   │   ├── mesh_conversion.py
│   │   │   ├── storage.py    # GCS integration
│   │   │   ├── email.py      # SendGrid integration
│   │   │   └── cleanup.py    # Auto-cleanup old jobs
│   │   └── db/
│   │       └── memory_store.py  # In-memory job storage
├── frontend/
│   ├── src/
│   │   ├── app/
│   │   │   ├── page.tsx      # Home - submission form
│   │   │   └── view/[jobId]/ # 3D model viewer
│   │   ├── components/
│   │   │   ├── SubmitForm.tsx
│   │   │   └── ModelViewer.tsx
│   │   └── lib/
│   │       ├── api.ts        # API client
│   │       └── types.ts
├── Dockerfile                # Backend Docker build
├── docker-compose.yml        # Full stack deployment
├── .env                      # Environment variables
└── README.md
```

---

## Development

### Backend Only

```cmd
cd backend
pip install -r requirements.txt
uvicorn backend.app.main:app --reload --port 8080
```

### Frontend Only

```cmd
cd frontend
npm install
npm run dev
```

### Full Stack with Docker Compose

```cmd
docker-compose up --build
```

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| "Failed to fetch" from frontend | Check CORS - API must allow frontend origin |
| "No GPU detected" | Run with `--gpus all` flag |
| 3D viewer shows flat image | Check GLB file loads via proxy endpoint |
| SendGrid "Forbidden" | Verify sender email address in SendGrid |
| GCS "Permission denied" | Check service account has Storage Object Admin |
| Build fails at flash-attn | Safe to ignore - fallback attention used |

---

## Cloud Deployment

See [claude.md](claude.md) for detailed Google Cloud deployment instructions.

---

## Technical Notes

### GPU Requirements

- **Minimum**: 24GB VRAM (RTX 3090, NVIDIA L4)
- **Recommended**: 40GB+ VRAM (A100) for higher resolution

### Job Cleanup

Jobs and GCS artifacts are automatically cleaned up after 48 hours. Cleanup runs lazily on each new job submission.

### Session Isolation

Each job gets a unique UUID. Multiple users can submit jobs concurrently without interference.

---

## License

This project uses:
- [Microsoft TRELLIS.2](https://github.com/microsoft/TRELLIS.2) - MIT License
- [Replicate](https://replicate.com) for image generation
- [Google model-viewer](https://modelviewer.dev) for 3D rendering
