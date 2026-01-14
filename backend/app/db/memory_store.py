"""
In-memory job status storage.

Simple thread-safe storage for job tracking. Jobs are isolated by unique job_id.
Since we're running on a single GCE instance (not auto-scaling), in-memory
storage is sufficient and simpler than Redis.

Note: Jobs are lost if the server restarts, but on GCE this is rare.
"""

import threading
from datetime import datetime
from typing import Optional

from backend.app.models import JobStatus, JobStage

# Thread-safe storage
_jobs: dict[str, dict] = {}
_lock = threading.Lock()

# Job TTL: 48 hours
JOB_TTL_SECONDS = 86400 * 2  # 48 hours


def create_job(job_id: str, prompt: str, email: str, system_prompt: Optional[str] = None) -> dict:
    """
    Create a new job record.

    Args:
        job_id: Unique job identifier
        prompt: User's text prompt
        email: User's email address
        system_prompt: Optional custom system prompt

    Returns:
        Job dict
    """
    job = {
        "job_id": job_id,
        "prompt": prompt,
        "email": email,
        "system_prompt": system_prompt,
        "status": JobStatus.QUEUED.value,
        "progress": None,
        "files": None,
        "error": None,
        "created_at": datetime.utcnow().isoformat(),
        "completed_at": None,
    }

    with _lock:
        _jobs[job_id] = job

    return job


def get_job(job_id: str) -> Optional[dict]:
    """
    Get a job by ID.

    Args:
        job_id: Job identifier

    Returns:
        Job dict or None if not found
    """
    with _lock:
        job = _jobs.get(job_id)
        return job.copy() if job else None


def update_job_status(
    job_id: str,
    status: JobStatus,
    stage: Optional[JobStage] = None,
    percent: Optional[int] = None,
    message: Optional[str] = None,
    files: Optional[dict] = None,
    error: Optional[str] = None
) -> Optional[dict]:
    """
    Update job status.

    Args:
        job_id: Job identifier
        status: New job status
        stage: Current processing stage (for progress)
        percent: Progress percentage (0-100)
        message: Progress message
        files: Dict of file URLs (when completed)
        error: Error message (when failed)

    Returns:
        Updated job dict or None if job not found
    """
    with _lock:
        job = _jobs.get(job_id)
        if not job:
            return None

        job["status"] = status.value

        # Update progress if provided
        if stage is not None or percent is not None:
            current_progress = job.get("progress") or {}
            job["progress"] = {
                "stage": stage.value if stage else current_progress.get("stage"),
                "percent": percent if percent is not None else current_progress.get("percent", 0),
                "message": message,
            }

        # Update files if provided
        if files is not None:
            job["files"] = files

        # Update error if provided
        if error is not None:
            job["error"] = error

        # Set completed_at for terminal states
        if status in (JobStatus.COMPLETED, JobStatus.FAILED):
            job["completed_at"] = datetime.utcnow().isoformat()

        return job.copy()


def delete_job(job_id: str) -> bool:
    """
    Delete a job.

    Args:
        job_id: Job identifier

    Returns:
        True if deleted, False if not found
    """
    with _lock:
        if job_id in _jobs:
            del _jobs[job_id]
            return True
        return False


def list_jobs(limit: int = 100) -> list[dict]:
    """
    List recent jobs (for debugging).

    Args:
        limit: Maximum number of jobs to return

    Returns:
        List of job dicts, sorted by created_at descending
    """
    with _lock:
        jobs = [job.copy() for job in _jobs.values()]

    # Sort by created_at descending
    jobs.sort(key=lambda j: j.get("created_at", ""), reverse=True)

    return jobs[:limit]


def cleanup_old_jobs(max_age_seconds: int = JOB_TTL_SECONDS) -> list[str]:
    """
    Remove jobs older than max_age_seconds.

    Args:
        max_age_seconds: Maximum age in seconds

    Returns:
        List of job_ids that were removed (for GCS cleanup)
    """
    now = datetime.utcnow()
    removed_ids = []

    with _lock:
        to_remove = []
        for job_id, job in _jobs.items():
            created_at = datetime.fromisoformat(job["created_at"])
            age = (now - created_at).total_seconds()
            if age > max_age_seconds:
                to_remove.append(job_id)

        for job_id in to_remove:
            del _jobs[job_id]
            removed_ids.append(job_id)

    return removed_ids


def get_job_count() -> int:
    """Get the total number of jobs in memory."""
    with _lock:
        return len(_jobs)
