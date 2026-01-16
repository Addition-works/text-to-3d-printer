"""
Health check endpoints.
"""

import os
from fastapi import APIRouter

from backend.app.db.memory_store import get_job_count

router = APIRouter(tags=["health"])


@router.get("/health")
async def health_check():
    """
    Health check endpoint for load balancer and monitoring.
    """
    # Check if Replicate API is configured
    replicate_configured = bool(os.environ.get("REPLICATE_API_TOKEN"))

    return {
        "status": "healthy",
        "replicate_configured": replicate_configured,
        "active_jobs": get_job_count()
    }


@router.get("/ready")
async def readiness_check():
    """
    Readiness probe.

    Returns 200 if the service is ready to accept requests.
    """
    return {"ready": True}


@router.get("/live")
async def liveness_check():
    """
    Liveness probe.

    Returns 200 if the service is alive.
    """
    return {"alive": True}
