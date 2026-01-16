# Text to 3D

Generate 3D-printable models from text descriptions using AI.

**Live Demo**: https://text-to-3d-vercel.vercel.app

## Architecture

- **Frontend**: Next.js on Vercel
- **Backend**: FastAPI on Google Compute Engine (lightweight - no GPU needed)
- **AI Services**: Replicate API (Nano Banana for images, Trellis 2 for 3D)
- **Storage**: Google Cloud Storage
- **Email**: SendGrid

**Workflow:**
1. User submits text prompt + optional reference image + email
2. Backend calls Replicate APIs: image generation → 3D reconstruction
3. Files uploaded to GCS, email sent with viewer link
4. User views interactive 3D model in browser

---

## Local Development

### Prerequisites

- **Python 3.11+**
- **Node.js 18+**
- **API Keys:**
  - [Replicate API token](https://replicate.com/account/api-tokens)
  - [SendGrid API key](https://app.sendgrid.com/settings/api_keys)
- **Google Cloud:**
  - GCS bucket
  - Service account with Storage Object Admin role

### Environment Setup

Create `.env` in the project root:

```bash
# Required
REPLICATE_API_TOKEN=r8_your_token_here
GCS_BUCKET=your-bucket-name
GOOGLE_CLOUD_PROJECT=your-project-id

# Email (SendGrid)
SENDGRID_API_KEY=SG.your_key_here
EMAIL_FROM=your-verified@email.com

# Frontend URL (for email links)
FRONTEND_URL=http://localhost:3000
```

For local development, also set up GCS credentials:
```bash
# Option 1: Use gcloud CLI auth
gcloud auth application-default login

# Option 2: Use service account key
set GOOGLE_APPLICATION_CREDENTIALS=path/to/service-account.json
```

### Run Backend Locally

```bash
# Install dependencies
pip install -r backend/requirements.txt

# Run server (from project root)
python -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8080

# Or with auto-reload for development
python -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8080 --reload
```

Backend will be available at http://localhost:8080

### Run Frontend Locally

```bash
cd frontend

# Install dependencies
npm install

# Run dev server
npm run dev
```

Frontend will be available at http://localhost:3000

### Test the API

```bash
# Health check
curl http://localhost:8080/health

# Submit a job
curl -X POST http://localhost:8080/api/v1/jobs \
  -H "Content-Type: application/json" \
  -d '{"prompt": "a ceramic coffee mug", "email": "you@email.com"}'

# Check job status
curl http://localhost:8080/api/v1/jobs/{job_id}
```

---

## Deployment

### Deploy Frontend to Vercel

```bash
cd frontend

# Install Vercel CLI
npm install -g vercel

# Deploy to production
vercel --prod
```

Set environment variable in Vercel dashboard:
- `NEXT_PUBLIC_API_URL` = (leave empty - uses rewrites)

The frontend uses Next.js rewrites to proxy API requests to the backend, avoiding CORS issues.

### Deploy Backend to Google Compute Engine

#### 1. Create VM (if not exists)

```bash
# Set variables
set PROJECT_ID=your-project-id
set ZONE=us-central1-a

# Create small VM (no GPU needed - uses Replicate API)
gcloud compute instances create text-to-3d-api ^
  --project=%PROJECT_ID% ^
  --zone=%ZONE% ^
  --machine-type=e2-small ^
  --boot-disk-size=20GB ^
  --image-family=ubuntu-2204-lts ^
  --image-project=ubuntu-os-cloud ^
  --tags=http-server

# Allow port 8080
gcloud compute firewall-rules create allow-text-to-3d ^
  --project=%PROJECT_ID% ^
  --allow=tcp:8080 ^
  --target-tags=http-server
```

#### 2. Set Up VM

```bash
# SSH into VM
gcloud compute ssh text-to-3d-api --project=%PROJECT_ID% --zone=%ZONE%

# Install Docker
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker $USER
exit

# Re-connect
gcloud compute ssh text-to-3d-api --project=%PROJECT_ID% --zone=%ZONE%
```

#### 3. Deploy Backend

From your local machine:

```bash
# Create directory on VM
gcloud compute ssh text-to-3d-api --command="mkdir -p ~/text-to-3d"

# Copy files
gcloud compute scp --recurse backend Dockerfile .env service-account.json ^
  text-to-3d-api:~/text-to-3d/ ^
  --project=%PROJECT_ID% --zone=%ZONE%

# SSH and build/run
gcloud compute ssh text-to-3d-api --project=%PROJECT_ID% --zone=%ZONE%

cd ~/text-to-3d

# Build Docker image
docker build -t text-to-3d-api .

# Run container
docker run -d -p 8080:8080 \
  -v ~/text-to-3d/service-account.json:/app/service-account.json:ro \
  -e GOOGLE_APPLICATION_CREDENTIALS=/app/service-account.json \
  --env-file .env \
  --restart unless-stopped \
  --name text-to-3d \
  text-to-3d-api
```

#### 4. Update Frontend Rewrites

Update `frontend/next.config.js` with your VM's external IP:

```javascript
async rewrites() {
  return [
    {
      source: '/api/:path*',
      destination: 'http://YOUR_VM_IP:8080/api/:path*',
    },
    {
      source: '/health',
      destination: 'http://YOUR_VM_IP:8080/health',
    },
  ];
},
```

Then redeploy frontend: `vercel --prod`

---

## SendGrid Setup

1. **Create account**: https://signup.sendgrid.com/
2. **Verify sender**: Settings → Sender Authentication → Verify a Single Sender
3. **Create API key**: Settings → API Keys → Create with "Mail Send" permission
4. **Update `.env`**:
   ```bash
   SENDGRID_API_KEY=SG.xxxxx
   EMAIL_FROM=your-verified@email.com
   ```

Without SendGrid configured, completion notifications are logged to console.

---

## Project Structure

```
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI entry point
│   │   ├── config.py            # Environment config
│   │   ├── models.py            # Pydantic models
│   │   ├── routes/
│   │   │   ├── jobs.py          # Job CRUD endpoints
│   │   │   └── health.py        # Health check
│   │   ├── services/
│   │   │   ├── pipeline.py      # Orchestrates generation
│   │   │   ├── image_generation.py  # Replicate Nano Banana
│   │   │   ├── reconstruction.py    # Replicate Trellis 2
│   │   │   ├── storage.py       # GCS integration
│   │   │   ├── email.py         # SendGrid integration
│   │   │   └── cleanup.py       # Auto-cleanup (48h TTL)
│   │   └── db/
│   │       └── memory_store.py  # In-memory job storage
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── app/
│   │   │   ├── page.tsx         # Home - submission form
│   │   │   └── view/[jobId]/    # 3D model viewer
│   │   ├── components/
│   │   │   ├── SubmitForm.tsx   # Form with image upload
│   │   │   └── ModelViewer.tsx  # Three.js viewer
│   │   └── lib/
│   │       ├── api.ts           # API client
│   │       └── types.ts         # TypeScript types
│   ├── next.config.js           # Includes API rewrites
│   └── package.json
├── Dockerfile                   # Backend container
├── .env                         # Environment variables
├── CLAUDE.md                    # Cloud deployment guide
└── README.md
```

---

## API Reference

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/api/v1/jobs` | POST | Create job |
| `/api/v1/jobs/{id}` | GET | Get job status |
| `/api/v1/jobs/{id}` | DELETE | Delete job |
| `/api/v1/jobs/{id}/files/{file}` | GET | Download file |

### Create Job Request

```json
{
  "prompt": "a ceramic coffee mug with geometric patterns",
  "email": "user@example.com",
  "reference_image": "base64-encoded-image (optional)"
}
```

### Job Response

```json
{
  "job_id": "uuid",
  "status": "queued|processing|completed|failed",
  "prompt": "...",
  "progress": {
    "stage": "image_generation|reconstruction|uploading|sending_email",
    "percent": 50,
    "message": "Generating 3D model..."
  },
  "files": {
    "glb": "https://storage.googleapis.com/.../model.glb",
    "thumbnail": "https://storage.googleapis.com/.../thumbnail.png"
  }
}
```

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| "Failed to fetch" | Check backend is running, CORS configured |
| SendGrid 403 "Forbidden" | Verify sender email in SendGrid dashboard |
| GCS "Permission denied" | Check service account has Storage Object Admin |
| Jobs stuck at 35% | Trellis 2 cold start on Replicate (wait 5-10 min) |
| Mixed content error | Use Vercel rewrites instead of direct API calls |

---

## Technical Notes

- **No GPU required**: All AI runs on Replicate's infrastructure
- **Job cleanup**: Jobs auto-delete after 48 hours
- **Concurrent requests**: Each job runs in its own thread
- **Cold starts**: First Trellis 2 call may take 5-10 minutes

---

## License

- [Microsoft TRELLIS.2](https://github.com/microsoft/TRELLIS.2) - MIT License
- [Replicate](https://replicate.com) - Image & 3D generation APIs
- [Google model-viewer](https://modelviewer.dev) - 3D rendering
