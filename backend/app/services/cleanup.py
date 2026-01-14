"""
Cleanup service for removing old jobs and their GCS artifacts.

This runs lazily on each new job creation request - no cron job needed.
"""

import threading
from datetime import datetime
from typing import Optional

from backend.app.db import memory_store

# Track last cleanup time to avoid running too frequently
_last_cleanup: Optional[datetime] = None
_cleanup_lock = threading.Lock()

# Minimum interval between cleanups (1 hour)
CLEANUP_INTERVAL_SECONDS = 3600


def run_cleanup_if_needed() -> dict:
    """
    Run cleanup if enough time has passed since last cleanup.

    This is called on each new job creation. It's non-blocking and
    won't slow down the request.

    Returns:
        Dict with cleanup results, or empty dict if skipped
    """
    global _last_cleanup

    now = datetime.utcnow()

    with _cleanup_lock:
        # Check if we should run cleanup
        if _last_cleanup is not None:
            elapsed = (now - _last_cleanup).total_seconds()
            if elapsed < CLEANUP_INTERVAL_SECONDS:
                return {}  # Skip - too soon

        _last_cleanup = now

    # Run cleanup in background thread to not block the request
    thread = threading.Thread(target=_do_cleanup, daemon=True)
    thread.start()

    return {"cleanup_started": True}


def _do_cleanup():
    """
    Perform the actual cleanup of old jobs and GCS files.

    Runs in a background thread.
    """
    try:
        # Get old job IDs and remove from memory
        removed_job_ids = memory_store.cleanup_old_jobs()

        if not removed_job_ids:
            return

        print(f"[Cleanup] Removing {len(removed_job_ids)} expired jobs...")

        # Delete GCS files for each removed job
        try:
            from backend.app.services.storage import get_storage
            gcs = get_storage()

            for job_id in removed_job_ids:
                try:
                    deleted = gcs.delete_job_files(job_id)
                    if deleted > 0:
                        print(f"[Cleanup] Deleted {deleted} files for job {job_id}")
                except Exception as e:
                    print(f"[Cleanup] Failed to delete GCS files for {job_id}: {e}")

        except Exception as e:
            print(f"[Cleanup] GCS cleanup failed: {e}")

        print(f"[Cleanup] Done. Removed {len(removed_job_ids)} jobs.")

    except Exception as e:
        print(f"[Cleanup] Error during cleanup: {e}")


def force_cleanup() -> dict:
    """
    Force an immediate cleanup (for admin/debugging).

    Returns:
        Dict with cleanup results
    """
    removed_job_ids = memory_store.cleanup_old_jobs()

    gcs_deleted = 0
    if removed_job_ids:
        try:
            from backend.app.services.storage import get_storage
            gcs = get_storage()

            for job_id in removed_job_ids:
                try:
                    gcs_deleted += gcs.delete_job_files(job_id)
                except Exception:
                    pass
        except Exception:
            pass

    return {
        "jobs_removed": len(removed_job_ids),
        "gcs_files_deleted": gcs_deleted,
        "job_ids": removed_job_ids
    }
