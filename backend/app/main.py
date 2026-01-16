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
    print("Mode: Replicate-hosted (no local GPU)")

    # Check required environment variables
    if os.environ.get("REPLICATE_API_TOKEN"):
        print("Replicate API: Configured")
    else:
        print("WARNING: REPLICATE_API_TOKEN not set - generation will fail")

    if os.environ.get("GCS_BUCKET"):
        print(f"GCS Bucket: {os.environ.get('GCS_BUCKET')}")
    else:
        print("WARNING: GCS_BUCKET not set - using default bucket name")

    if os.environ.get("SENDGRID_API_KEY"):
        print("SendGrid: Configured")
    else:
        print("INFO: SENDGRID_API_KEY not set - emails logged to console")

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

This API allows you to submit text prompts describing 3D objects. All heavy compute
runs on Replicate's cloud infrastructure - no GPU required on the server.

**Services used:**
- **Replicate** - Nano Banana (image generation) + Trellis 2 (3D reconstruction)
- **Google Cloud Storage** - artifact storage
- **SendGrid** - email notifications

## Workflow

1. **Submit a job** via `POST /api/v1/jobs` with a text prompt and email
2. **Close the browser** - processing happens in the background
3. **Receive an email** when your 3D model is ready
4. **View the model** via the link in the email, or query `GET /api/v1/jobs/{job_id}`

## Output

Generated models are in **GLB** format - the standard for web-based 3D viewing.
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
