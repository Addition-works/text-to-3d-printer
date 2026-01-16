"""
Job management endpoints.
"""

import uuid
import threading
from datetime import datetime

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from backend.app.models import (
    JobCreate,
    JobCreateResponse,
    JobResponse,
    JobStatus,
    JobProgress,
    JobFiles,
)
from backend.app.db import memory_store
from backend.app.services.pipeline import process_job
from backend.app.services.cleanup import run_cleanup_if_needed

router = APIRouter(prefix="/api/v1/jobs", tags=["jobs"])


@router.post("", response_model=JobCreateResponse, status_code=202)
async def create_job(job_request: JobCreate):
    """
    Submit a new 3D model generation job.

    The job will be processed in the background. You will receive an email
    notification when the job is complete.

    Returns a job ID that can be used to check status.
    """
    # Trigger lazy cleanup of old jobs (runs in background, non-blocking)
    run_cleanup_if_needed()

    # Generate unique job ID
    job_id = str(uuid.uuid4())

    # Create job record
    job = memory_store.create_job(
        job_id=job_id,
        prompt=job_request.prompt,
        email=job_request.email,
        system_prompt=job_request.system_prompt
    )

    # Process in a dedicated background thread (not FastAPI's threadpool)
    # This ensures long-running Replicate calls don't block other requests
    thread = threading.Thread(
        target=process_job,
        kwargs={
            "job_id": job_id,
            "prompt": job_request.prompt,
            "email_address": job_request.email,
            "system_prompt": job_request.system_prompt,
            "reference_image": job_request.reference_image,
        },
        daemon=True,
        name=f"job-{job_id[:8]}"
    )
    thread.start()

    return JobCreateResponse(
        job_id=job_id,
        status=JobStatus.QUEUED,
        created_at=datetime.fromisoformat(job["created_at"]),
        message="Job queued. You will receive an email when processing is complete."
    )


@router.get("/{job_id}", response_model=JobResponse)
async def get_job(job_id: str):
    """
    Get the status of a job.

    Returns job details including status, progress, and file URLs when complete.
    """
    job = memory_store.get_job(job_id)

    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    # Parse progress if present
    progress = None
    if job.get("progress"):
        progress = JobProgress(
            stage=job["progress"]["stage"],
            percent=job["progress"]["percent"],
            message=job["progress"].get("message")
        )

    # Parse files if present
    files = None
    if job.get("files"):
        files = JobFiles(**job["files"])

    return JobResponse(
        job_id=job["job_id"],
        status=JobStatus(job["status"]),
        prompt=job["prompt"],
        progress=progress,
        created_at=datetime.fromisoformat(job["created_at"]),
        completed_at=datetime.fromisoformat(job["completed_at"]) if job.get("completed_at") else None,
        files=files,
        error=job.get("error")
    )


@router.delete("/{job_id}", status_code=204)
async def delete_job(job_id: str):
    """
    Delete a job and its associated files.

    Note: This will also delete files from cloud storage.
    """
    job = memory_store.get_job(job_id)

    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    # Delete from memory
    memory_store.delete_job(job_id)

    # Delete files from GCS
    try:
        from backend.app.services.storage import get_storage
        gcs = get_storage()
        gcs.delete_job_files(job_id)
    except Exception as e:
        print(f"Warning: Failed to delete GCS files for job {job_id}: {e}")

    return None


@router.get("/{job_id}/files/{filename}")
async def get_job_file(job_id: str, filename: str):
    """
    Proxy endpoint to serve job files (GLB, 3MF, etc.).

    This avoids CORS issues with direct GCS access.
    """
    # Validate filename
    allowed_files = ["model.glb", "model.3mf", "model_printable.3mf", "thumbnail.png"]
    if filename not in allowed_files:
        raise HTTPException(status_code=404, detail="File not found")

    # Check job exists
    job = memory_store.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    # Download from GCS
    try:
        from backend.app.services.storage import get_storage
        gcs = get_storage()
        blob_path = f"jobs/{job_id}/{filename}"
        content = gcs.download_file(blob_path)

        # Determine content type
        content_types = {
            "model.glb": "model/gltf-binary",
            "model.3mf": "application/vnd.ms-package.3dmanufacturing-3dmodel+xml",
            "model_printable.3mf": "application/vnd.ms-package.3dmanufacturing-3dmodel+xml",
            "thumbnail.png": "image/png",
        }
        content_type = content_types.get(filename, "application/octet-stream")

        return Response(
            content=content,
            media_type=content_type,
            headers={
                "Cache-Control": "public, max-age=3600",
            }
        )
    except Exception as e:
        print(f"Error downloading file {filename} for job {job_id}: {e}")
        raise HTTPException(status_code=404, detail="File not found")
