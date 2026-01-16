"""
Configuration settings for the Text-to-3D API.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from project root (2 levels up from this file)
env_path = Path(__file__).resolve().parent.parent.parent / ".env"
load_dotenv(env_path)

# Replicate / Image Generation
REPLICATE_MODEL = "google/nano-banana"
IMAGE_SIZE = 1024

# Default system prompt for 3D-friendly image generation
DEFAULT_SYSTEM_PROMPT = (
    "Product photography style, angled view, isolated object, "
    "plain white background, studio lighting, high detail, sharp focus, drop shadow, "
    "single object, professional product shot, clean edges, suitable for 3D reconstruction. "
    "No thin surfaces. Simple colors and textures (i.e. no color gradients or complex geometry/topology). "
    "Very 3d-printer friendly."
)

# Google Cloud Storage
GCS_BUCKET = os.environ.get("GCS_BUCKET", "text-to-3d-artifacts")

# SendGrid
SENDGRID_API_KEY = os.environ.get("SENDGRID_API_KEY", "")
EMAIL_FROM = os.environ.get("EMAIL_FROM", "noreply@your-domain.com")

# Frontend URL (for email links)
FRONTEND_URL = os.environ.get("FRONTEND_URL", "http://localhost:3000")

# CORS origins
CORS_ORIGINS = [
    "http://localhost:3000",
    "http://localhost:3001",
    "http://localhost:3002",
    "http://localhost:3003",
]
# Add frontend URL from env if set
_frontend_url = os.environ.get("FRONTEND_URL", "")
if _frontend_url and _frontend_url not in CORS_ORIGINS:
    CORS_ORIGINS.append(_frontend_url)
