# Cloud Deployment Guide

Deploy Text to 3D on Google Cloud with:
- **Backend**: Google Compute Engine (GPU VM)
- **Frontend**: Vercel (or any static host)
- **Storage**: Google Cloud Storage
- **Email**: SendGrid

---

## Prerequisites

- Google Cloud account with billing enabled
- `gcloud` CLI installed and authenticated
- SendGrid account (free tier works)
- Vercel account (optional, for frontend hosting)

---

## Part 1: Google Cloud Setup

### 1.1 Create GCS Bucket

```cmd
REM Set your project
set PROJECT_ID=your-project-id

REM Create bucket (choose a unique name)
gcloud storage buckets create gs://your-bucket-name ^
  --project=%PROJECT_ID% ^
  --location=us-central1 ^
  --uniform-bucket-level-access
```

### 1.2 Create Service Account

```cmd
REM Create service account
gcloud iam service-accounts create text-to-3d-api ^
  --project=%PROJECT_ID% ^
  --display-name="Text to 3D API"

REM Grant Storage Object Admin permission
gcloud projects add-iam-policy-binding %PROJECT_ID% ^
  --member="serviceAccount:text-to-3d-api@%PROJECT_ID%.iam.gserviceaccount.com" ^
  --role="roles/storage.objectAdmin"

REM Download key (save this securely!)
gcloud iam service-accounts keys create service-account.json ^
  --iam-account=text-to-3d-api@%PROJECT_ID%.iam.gserviceaccount.com
```

---

## Part 2: Create GPU VM

### 2.1 Request GPU Quota (if needed)

1. Go to: https://console.cloud.google.com/iam-admin/quotas
2. Filter for: `GPUs (all regions)` or `NVIDIA L4 GPUs`
3. Request increase to at least 1

### 2.2 Create the VM

```cmd
set PROJECT_ID=your-project-id
set ZONE=us-central1-c

gcloud compute instances create text-to-3d-gpu ^
  --project=%PROJECT_ID% ^
  --zone=%ZONE% ^
  --machine-type=g2-standard-8 ^
  --accelerator=type=nvidia-l4,count=1 ^
  --boot-disk-size=200GB ^
  --boot-disk-type=pd-ssd ^
  --image-family=ubuntu-2204-lts ^
  --image-project=ubuntu-os-cloud ^
  --maintenance-policy=TERMINATE ^
  --tags=http-server
```

**Alternative GPU options:**
- `nvidia-l4` (24GB) - Best cost/performance, requires `g2-standard-8`
- `nvidia-tesla-a100` (40GB) - Higher performance, requires `a2-highgpu-1g`

### 2.3 Open Firewall

```cmd
REM Allow port 8080 for API
gcloud compute firewall-rules create allow-text-to-3d ^
  --project=%PROJECT_ID% ^
  --allow=tcp:8080 ^
  --target-tags=http-server ^
  --description="Text to 3D API"
```

---

## Part 3: VM Setup

### 3.1 SSH into VM

```cmd
gcloud compute ssh text-to-3d-gpu --project=%PROJECT_ID% --zone=%ZONE%
```

### 3.2 Install Docker and NVIDIA Runtime

```bash
# Install Docker
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker $USER

# Install NVIDIA Container Toolkit
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
  sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

# Logout and back in for docker group
exit
```

### 3.3 Verify GPU Access

```bash
gcloud compute ssh text-to-3d-gpu --project=%PROJECT_ID% --zone=%ZONE%

# Test GPU
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

---

## Part 4: Deploy Backend

### 4.1 Copy Files to VM

From your **local Windows machine**:

```cmd
REM Copy project files (excluding node_modules)
gcloud compute scp --recurse ^
  backend ^
  Dockerfile ^
  docker-compose.yml ^
  text-to-3d-gpu:~/text-to-3d ^
  --project=%PROJECT_ID% ^
  --zone=%ZONE%

REM Copy service account key
gcloud compute scp service-account.json ^
  text-to-3d-gpu:~/text-to-3d/ ^
  --project=%PROJECT_ID% ^
  --zone=%ZONE%
```

### 4.2 Create .env on VM

```bash
gcloud compute ssh text-to-3d-gpu --project=%PROJECT_ID% --zone=%ZONE%
cd ~/text-to-3d

cat > .env << 'EOF'
# API Keys
REPLICATE_API_TOKEN=r8_your_token_here
HF_TOKEN=hf_your_token_here

# Google Cloud
GOOGLE_CLOUD_PROJECT=your-project-id
GCS_BUCKET=your-bucket-name
GOOGLE_APPLICATION_CREDENTIALS=/app/service-account.json

# SendGrid
SENDGRID_API_KEY=SG.your_key_here
SENDGRID_FROM_EMAIL=your-verified@email.com

# Frontend (update after Vercel deployment)
FRONTEND_URL=https://your-app.vercel.app
EOF
```

### 4.3 Build and Run

```bash
# Build (~45-60 min first time)
docker build -t text-to-3d-api .

# Run
docker run -d --gpus all -p 8080:8080 \
  -v ~/text-to-3d/service-account.json:/app/service-account.json:ro \
  --env-file .env \
  --restart unless-stopped \
  --name text-to-3d \
  text-to-3d-api
```

### 4.4 Verify Backend

```bash
# Check logs
docker logs -f text-to-3d

# Test health endpoint
curl http://localhost:8080/health
```

### 4.5 Get External IP

```cmd
gcloud compute instances describe text-to-3d-gpu ^
  --project=%PROJECT_ID% ^
  --zone=%ZONE% ^
  --format="get(networkInterfaces[0].accessConfigs[0].natIP)"
```

API will be at: `http://EXTERNAL_IP:8080`

---

## Part 5: Deploy Frontend to Vercel

### 5.1 Update Frontend Config

Create `frontend/.env.production`:

```bash
NEXT_PUBLIC_API_URL=http://YOUR_VM_EXTERNAL_IP:8080
```

### 5.2 Deploy to Vercel

```cmd
cd frontend
npm install -g vercel
vercel
```

Follow the prompts. When asked about environment variables, add:
- `NEXT_PUBLIC_API_URL` = `http://YOUR_VM_EXTERNAL_IP:8080`

### 5.3 Update Backend CORS

After getting your Vercel URL (e.g., `https://text-to-3d.vercel.app`):

1. SSH to VM
2. Update `.env`:
   ```bash
   FRONTEND_URL=https://text-to-3d.vercel.app
   ```
3. Restart container:
   ```bash
   docker restart text-to-3d
   ```

Also update `backend/app/config.py` to add your Vercel domain to CORS_ORIGINS.

---

## Part 6: Production Considerations

### 6.1 Use HTTPS (Recommended)

For production, put the API behind a reverse proxy with SSL:

1. Get a domain and point it to your VM's IP
2. Install nginx and certbot
3. Configure nginx as reverse proxy to port 8080

```bash
sudo apt install nginx certbot python3-certbot-nginx

# Configure nginx
sudo nano /etc/nginx/sites-available/text-to-3d
```

```nginx
server {
    server_name api.yourdomain.com;

    location / {
        proxy_pass http://localhost:8080;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection 'upgrade';
        proxy_set_header Host $host;
        proxy_cache_bypass $http_upgrade;
        proxy_read_timeout 300s;
    }
}
```

```bash
sudo ln -s /etc/nginx/sites-available/text-to-3d /etc/nginx/sites-enabled/
sudo certbot --nginx -d api.yourdomain.com
sudo systemctl restart nginx
```

### 6.2 Reserve Static IP

```cmd
gcloud compute addresses create text-to-3d-ip ^
  --project=%PROJECT_ID% ^
  --region=us-central1

gcloud compute instances delete-access-config text-to-3d-gpu ^
  --project=%PROJECT_ID% ^
  --zone=%ZONE% ^
  --access-config-name="external-nat"

gcloud compute instances add-access-config text-to-3d-gpu ^
  --project=%PROJECT_ID% ^
  --zone=%ZONE% ^
  --address=text-to-3d-ip
```

### 6.3 Auto-Start on Boot

The Docker run command includes `--restart unless-stopped`, so the container will auto-start when the VM boots.

---

## Cost Management

### Stop VM When Not in Use

```cmd
gcloud compute instances stop text-to-3d-gpu ^
  --project=%PROJECT_ID% ^
  --zone=%ZONE%
```

### Start VM

```cmd
gcloud compute instances start text-to-3d-gpu ^
  --project=%PROJECT_ID% ^
  --zone=%ZONE%
```

### Estimated Costs (us-central1)

| Resource | Cost |
|----------|------|
| g2-standard-8 + L4 GPU | ~$0.80/hour |
| 200GB SSD boot disk | ~$34/month |
| GCS storage | ~$0.02/GB/month |
| Network egress | ~$0.12/GB |

**Tip:** Stop the VM when not in use. You only pay for disk storage when stopped.

---

## Updating the Deployment

### Update Backend Code

```cmd
REM From local machine
gcloud compute scp --recurse backend ^
  text-to-3d-gpu:~/text-to-3d ^
  --project=%PROJECT_ID% ^
  --zone=%ZONE%

REM SSH and rebuild
gcloud compute ssh text-to-3d-gpu --project=%PROJECT_ID% --zone=%ZONE%
cd ~/text-to-3d
docker build -t text-to-3d-api .
docker stop text-to-3d && docker rm text-to-3d
docker run -d --gpus all -p 8080:8080 \
  -v ~/text-to-3d/service-account.json:/app/service-account.json:ro \
  --env-file .env \
  --restart unless-stopped \
  --name text-to-3d \
  text-to-3d-api
```

### Update Frontend

```cmd
cd frontend
vercel --prod
```

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| "No NVIDIA GPU found" | Check VM has GPU attached, NVIDIA drivers installed |
| "Connection refused" on port 8080 | Check firewall rule, container running |
| CORS errors from frontend | Add Vercel URL to CORS_ORIGINS in config.py |
| GCS permission denied | Check service account has Storage Object Admin role |
| SendGrid 403 error | Verify sender email in SendGrid dashboard |
| Container crashes on start | Check `docker logs text-to-3d` for errors |
| GPU quota exceeded | Request quota increase in Cloud Console |

### View Container Logs

```bash
docker logs -f text-to-3d
```

### Check GPU Usage

```bash
nvidia-smi
```

### Restart Container

```bash
docker restart text-to-3d
```
