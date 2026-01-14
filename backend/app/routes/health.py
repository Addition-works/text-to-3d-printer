"""
Health check endpoints.
"""

from fastapi import APIRouter

from backend.app.db.memory_store import get_job_count

router = APIRouter(tags=["health"])


@router.get("/health")
async def health_check():
    """
    Health check endpoint for load balancer and monitoring.

    Returns status of GPU and model.
    """
    # Check GPU availability
    gpu_available = False
    try:
        import torch
        gpu_available = torch.cuda.is_available()
    except ImportError:
        pass

    # Check if Trellis model is loaded (uses lazy import)
    model_loaded = False
    try:
        from backend.app.services.reconstruction import is_model_loaded, is_trellis_available
        # model_loaded tells us if the pipeline is actually loaded
        # is_trellis_available tells us if Trellis modules were successfully imported
        model_loaded = is_model_loaded()
    except Exception:
        pass

    return {
        "status": "healthy",
        "gpu_available": gpu_available,
        "model_loaded": model_loaded,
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
