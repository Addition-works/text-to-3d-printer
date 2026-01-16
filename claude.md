# Text to 3D - Cloud Deployment Guide

## Current Production Setup

| Component | Service | URL/Details |
|-----------|---------|-------------|
| Frontend | Vercel | https://text-to-3d-vercel.vercel.app |
| Backend | GCE VM (e2-small) | 34.56.163.101:8080 |
| Storage | GCS | persona-factory-artifacts |
| Email | SendGrid | experiments@addition.works |
| AI | Replicate | Nano Banana + Trellis 2 |

## Architecture

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│     Vercel      │────▶│   GCE Backend   │────▶│   Replicate     │
│   (Frontend)    │     │   (FastAPI)     │     │  (AI Services)  │
└─────────────────┘     └────────┬────────┘     └─────────────────┘
                                 │
                    ┌────────────┴────────────┐
                    ▼                         ▼
            ┌─────────────┐           ┌─────────────┐
            │     GCS     │           │  SendGrid   │
            │  (Storage)  │           │   (Email)   │
            └─────────────┘           └─────────────┘
```

**Key Points:**
- **No GPU needed** - all AI runs on Replicate's infrastructure
- Frontend proxies API calls through Vercel rewrites (avoids CORS/mixed content)
- Lightweight e2-small VM (~$15/month) is sufficient

---

## Environment Variables

### Backend (.env on VM)

```bash
# Replicate API
REPLICATE_API_TOKEN=r8_xxxxx

# Google Cloud Storage
GOOGLE_CLOUD_PROJECT=text-to-3d-printer
GCS_BUCKET=persona-factory-artifacts

# SendGrid Email
SENDGRID_API_KEY=SG.xxxxx
EMAIL_FROM=experiments@addition.works

# Frontend URL (for email links)
FRONTEND_URL=https://text-to-3d-vercel.vercel.app
```

### Frontend (next.config.js rewrites)

```javascript
async rewrites() {
  return [
    {
      source: '/api/:path*',
      destination: 'http://34.56.163.101:8080/api/:path*',
    },
    {
      source: '/health',
      destination: 'http://34.56.163.101:8080/health',
    },
  ];
},
```

---

## Quick Deployment Commands

### Redeploy Frontend

```bash
cd frontend
vercel --prod
```

### Redeploy Backend

```cmd
set PROJECT_ID=text-to-3d-printer
set ZONE=us-central1-a

REM Stop current container
gcloud compute ssh text-to-3d-api --project=%PROJECT_ID% --zone=%ZONE% ^
  --command="docker stop text-to-3d; docker rm text-to-3d"

REM Copy updated files
gcloud compute scp --recurse backend Dockerfile .env ^
  text-to-3d-api:~/text-to-3d/ ^
  --project=%PROJECT_ID% --zone=%ZONE%

REM Rebuild and run
gcloud compute ssh text-to-3d-api --project=%PROJECT_ID% --zone=%ZONE% ^
  --command="cd ~/text-to-3d && docker build -t text-to-3d-api . && docker run -d -p 8080:8080 -v ~/text-to-3d/service-account.json:/app/service-account.json:ro -e GOOGLE_APPLICATION_CREDENTIALS=/app/service-account.json --env-file .env --restart unless-stopped --name text-to-3d text-to-3d-api"
```

### Check Backend Logs

```cmd
gcloud compute ssh text-to-3d-api --project=text-to-3d-printer --zone=us-central1-a ^
  --command="docker logs -f text-to-3d"
```

### Check Health

```bash
curl http://34.56.163.101:8080/health
```

---

## Initial Setup (One-Time)

### 1. Create GCS Bucket

```cmd
gcloud storage buckets create gs://your-bucket-name ^
  --project=text-to-3d-printer ^
  --location=us-central1 ^
  --uniform-bucket-level-access
```

### 2. Create Service Account

```cmd
REM Create service account
gcloud iam service-accounts create text-to-3d-api ^
  --project=text-to-3d-printer ^
  --display-name="Text to 3D API"

REM Grant Storage Object Admin
gcloud projects add-iam-policy-binding text-to-3d-printer ^
  --member="serviceAccount:text-to-3d-api@text-to-3d-printer.iam.gserviceaccount.com" ^
  --role="roles/storage.objectAdmin"

REM Download key
gcloud iam service-accounts keys create service-account.json ^
  --iam-account=text-to-3d-api@text-to-3d-printer.iam.gserviceaccount.com
```

### 3. Create VM

```cmd
set PROJECT_ID=text-to-3d-printer
set ZONE=us-central1-a

REM Create small VM (no GPU needed)
gcloud compute instances create text-to-3d-api ^
  --project=%PROJECT_ID% ^
  --zone=%ZONE% ^
  --machine-type=e2-small ^
  --boot-disk-size=20GB ^
  --image-family=ubuntu-2204-lts ^
  --image-project=ubuntu-os-cloud ^
  --tags=http-server

REM Allow port 8080
gcloud compute firewall-rules create allow-text-to-3d ^
  --project=%PROJECT_ID% ^
  --allow=tcp:8080 ^
  --target-tags=http-server
```

### 4. Install Docker on VM

```bash
# SSH to VM
gcloud compute ssh text-to-3d-api --project=text-to-3d-printer --zone=us-central1-a

# Install Docker
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker $USER
exit

# Reconnect for docker group
gcloud compute ssh text-to-3d-api --project=text-to-3d-printer --zone=us-central1-a
```

---

## SendGrid Setup

1. Create account at https://signup.sendgrid.com/
2. Settings → Sender Authentication → Verify a Single Sender
   - Verify `experiments@addition.works`
3. Settings → API Keys → Create with "Mail Send" permission
4. Add to `.env`:
   ```
   SENDGRID_API_KEY=SG.xxxxx
   EMAIL_FROM=experiments@addition.works
   ```

**Important**: The EMAIL_FROM must exactly match a verified sender identity.

---

## VM Management

### Start/Stop VM

```cmd
REM Stop (saves money)
gcloud compute instances stop text-to-3d-api ^
  --project=text-to-3d-printer --zone=us-central1-a

REM Start
gcloud compute instances start text-to-3d-api ^
  --project=text-to-3d-printer --zone=us-central1-a
```

### SSH Access

```cmd
gcloud compute ssh text-to-3d-api ^
  --project=text-to-3d-printer --zone=us-central1-a
```

### Get External IP

```cmd
gcloud compute instances describe text-to-3d-api ^
  --project=text-to-3d-printer --zone=us-central1-a ^
  --format="get(networkInterfaces[0].accessConfigs[0].natIP)"
```

---

## Cost Estimates

| Resource | Cost |
|----------|------|
| e2-small VM | ~$15/month |
| 20GB SSD disk | ~$2/month |
| GCS storage | ~$0.02/GB/month |
| Replicate API | Pay per use (~$0.01-0.05 per job) |
| SendGrid | Free tier: 100 emails/day |

**Tip**: Stop the VM when not in use - you only pay for disk storage.

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| "Failed to fetch" | Check VM is running, firewall allows 8080 |
| SendGrid 403 | EMAIL_FROM must match verified sender exactly |
| GCS permission denied | Service account needs Storage Object Admin |
| Container won't start | Check `docker logs text-to-3d` |
| Jobs stuck at 35% | Trellis 2 cold start on Replicate (wait 5-10 min) |
| Mixed content error | Frontend must use rewrites, not direct HTTP |

### Container Commands

```bash
# View logs
docker logs -f text-to-3d

# Restart
docker restart text-to-3d

# Stop and remove
docker stop text-to-3d && docker rm text-to-3d
```

---

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/api/v1/jobs` | POST | Create job |
| `/api/v1/jobs/{id}` | GET | Get job status |
| `/api/v1/jobs/{id}` | DELETE | Delete job |
| `/api/v1/jobs/{id}/files/{file}` | GET | Download file |

### Test Job Submission

```bash
curl -X POST http://34.56.163.101:8080/api/v1/jobs \
  -H "Content-Type: application/json" \
  -d '{"prompt": "small red ball", "email": "test@example.com"}'
```

---

## Features

- **Optional reference image**: Users can upload an image for style inspiration
- **Email notifications**: SendGrid sends completion/failure emails
- **48-hour cleanup**: Jobs and GCS files auto-delete after 48 hours
- **Concurrent processing**: Each job runs in its own thread
- **No GPU required**: All AI processing happens on Replicate
