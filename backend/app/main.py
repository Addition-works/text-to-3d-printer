"""
Text-to-3D API - FastAPI Application

A REST API for generating 3D models from text descriptions using AI.

Pipeline:
1. POST /api/v1/jobs - Submit text prompt + email
2. Background processing: Image generation -> 3D reconstruction -> format conversion
3. Files uploaded to GCS, email sent to user
4. GET /api/v1/jobs/{id} - Check status and get file URLs
"""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.config import CORS_ORIGINS
from backend.app.routes import health, jobs


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler for startup/shutdown events."""
    # Startup
    print("\n" + "=" * 60)
    print("Text-to-3D API Starting...")
    print("=" * 60)

    # Check GPU availability
    try:
        import torch
        if torch.cuda.is_available():
            print(f"GPU available: {torch.cuda.get_device_name(0)}")
            print(f"  CUDA version: {torch.version.cuda}")
            print(f"  GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        else:
            print("WARNING: No GPU detected by PyTorch")
    except ImportError:
        print("WARNING: PyTorch not available")

    # Check Trellis 2 availability
    try:
        from backend.app.services.reconstruction import TRELLIS_AVAILABLE
        print(f"Trellis 2: {'Available' if TRELLIS_AVAILABLE else 'Not available'}")
    except ImportError as e:
        print(f"Trellis 2: Not available ({e})")

    # Check Redis connectivity
    try:
        from backend.app.db.redis_store import is_redis_connected
        redis_status = "Connected" if is_redis_connected() else "Not connected"
        print(f"Redis: {redis_status}")
    except Exception as e:
        print(f"Redis: Error ({e})")

    # Check required environment variables
    if not os.environ.get("REPLICATE_API_TOKEN"):
        print("WARNING: REPLICATE_API_TOKEN not set - image generation will fail")
    if not os.environ.get("SENDGRID_API_KEY"):
        print("WARNING: SENDGRID_API_KEY not set - email notifications disabled")
    if not os.environ.get("GCS_BUCKET"):
        print("WARNING: GCS_BUCKET not set - using default bucket name")

    print("=" * 60)
    print("API Ready!")
    print("=" * 60 + "\n")

    yield

    # Shutdown
    print("\nText-to-3D API Shutting down...")


# Create FastAPI application
app = FastAPI(
    title="Text-to-3D API",
    description="""
Generate 3D models from text descriptions using AI.

## Overview

This API allows you to submit text prompts describing 3D objects. The backend uses:
- **Replicate** for AI image generation
- **Microsoft Trellis 2** for 3D reconstruction
- **Google Cloud Storage** for artifact storage
- **SendGrid** for email notifications

## Workflow

1. **Submit a job** via `POST /api/v1/jobs` with a text prompt and email
2. **Close the browser** - processing happens in the background
3. **Receive an email** when your 3D model is ready
4. **View the model** via the link in the email, or query `GET /api/v1/jobs/{job_id}`

## File Formats

Generated models are available in:
- **GLB** - Standard 3D format for web viewing
- **3MF** - For 3D printing applications
""",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)

# Include routers
app.include_router(health.router)
app.include_router(jobs.router)


@app.get("/")
async def root():
    """Root endpoint with API info."""
    return {
        "name": "Text-to-3D API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
    }


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 8080))
    uvicorn.run(
        "backend.app.main:app",
        host="0.0.0.0",
        port=port,
        reload=False,
    )
