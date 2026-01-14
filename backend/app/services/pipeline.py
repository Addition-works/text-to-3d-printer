"""
Pipeline orchestration service.

Coordinates the full generation pipeline:
1. Image generation (Replicate/Nano Banana)
2. 3D reconstruction (Trellis 2)
3. Mesh conversion (3MF)
4. Upload to GCS
5. Send email notification
"""

import os
import tempfile
import traceback
from typing import Optional

from backend.app.config import DEFAULT_SYSTEM_PROMPT
from backend.app.db import memory_store
from backend.app.models import JobStatus, JobStage
# Note: reconstruction is imported lazily inside process_job() to defer Trellis loading
from backend.app.services import image_generation, mesh_conversion, storage, email


def process_job(
    job_id: str,
    prompt: str,
    email_address: str,
    system_prompt: Optional[str] = None
):
    """
    Process a complete text-to-3D generation job.

    This function is designed to run as a background task.
    It updates job status in Redis at each stage.

    Args:
        job_id: Unique job identifier
        prompt: User's text prompt
        email_address: Email for notification
        system_prompt: Optional custom style prompt
    """
    effective_system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT

    # Create a temporary directory for this job
    work_dir = tempfile.mkdtemp(prefix=f"job_{job_id}_")

    try:
        # Stage 1: Image Generation (0-20%)
        memory_store.update_job_status(
            job_id,
            JobStatus.PROCESSING,
            stage=JobStage.IMAGE_GENERATION,
            percent=0,
            message="Generating image from prompt..."
        )

        print(f"[{job_id}] Stage 1: Generating image...")
        image = image_generation.generate_single_image(
            prompt=prompt,
            system_prompt=effective_system_prompt
        )

        memory_store.update_job_status(
            job_id,
            JobStatus.PROCESSING,
            stage=JobStage.IMAGE_GENERATION,
            percent=20,
            message="Image generated successfully"
        )

        # Stage 2: 3D Reconstruction (20-70%)
        memory_store.update_job_status(
            job_id,
            JobStatus.PROCESSING,
            stage=JobStage.RECONSTRUCTION,
            percent=20,
            message="Starting 3D reconstruction..."
        )

        print(f"[{job_id}] Stage 2: 3D reconstruction...")

        # Import reconstruction lazily to defer Trellis loading until needed
        from backend.app.services import reconstruction

        def on_reconstruction_progress(percent: int, message: str):
            # Map reconstruction progress (0-100) to job progress (20-70)
            mapped_percent = 20 + int(percent * 0.5)
            memory_store.update_job_status(
                job_id,
                JobStatus.PROCESSING,
                stage=JobStage.RECONSTRUCTION,
                percent=mapped_percent,
                message=message
            )

        output_paths = reconstruction.reconstruct_3d(
            image=image,
            output_dir=work_dir,
            on_progress=on_reconstruction_progress
        )

        glb_path = output_paths.get("glb")
        thumbnail_path = output_paths.get("thumbnail")

        if not glb_path:
            raise RuntimeError("3D reconstruction did not produce GLB output")

        # Stage 3: Mesh Conversion (70-85%)
        memory_store.update_job_status(
            job_id,
            JobStatus.PROCESSING,
            stage=JobStage.CONVERSION,
            percent=70,
            message="Converting to 3MF format..."
        )

        print(f"[{job_id}] Stage 3: Converting to 3MF...")

        # Convert to standard 3MF
        threemf_path = mesh_conversion.convert_to_3mf(glb_path)

        memory_store.update_job_status(
            job_id,
            JobStatus.PROCESSING,
            stage=JobStage.CONVERSION,
            percent=78,
            message="Creating print-ready 3MF..."
        )

        # Convert to print-ready 3MF with repairs
        threemf_printable_path = mesh_conversion.convert_to_3mf_printable(glb_path)

        memory_store.update_job_status(
            job_id,
            JobStatus.PROCESSING,
            stage=JobStage.CONVERSION,
            percent=85,
            message="Mesh conversion complete"
        )

        # Stage 4: Upload to GCS (85-95%)
        memory_store.update_job_status(
            job_id,
            JobStatus.PROCESSING,
            stage=JobStage.UPLOADING,
            percent=85,
            message="Uploading files to cloud storage..."
        )

        print(f"[{job_id}] Stage 4: Uploading to GCS...")

        gcs = storage.get_storage()
        files = {}

        # Upload GLB
        files["glb"] = gcs.upload_file(
            glb_path,
            f"jobs/{job_id}/model.glb"
        )

        # Upload 3MF
        files["threemf"] = gcs.upload_file(
            threemf_path,
            f"jobs/{job_id}/model.3mf"
        )

        # Upload print-ready 3MF
        files["threemf_printable"] = gcs.upload_file(
            threemf_printable_path,
            f"jobs/{job_id}/model_printable.3mf"
        )

        # Upload thumbnail
        if thumbnail_path and os.path.exists(thumbnail_path):
            files["thumbnail"] = gcs.upload_file(
                thumbnail_path,
                f"jobs/{job_id}/thumbnail.png"
            )

        memory_store.update_job_status(
            job_id,
            JobStatus.PROCESSING,
            stage=JobStage.UPLOADING,
            percent=95,
            message="Files uploaded successfully"
        )

        # Stage 5: Send Email (95-100%)
        memory_store.update_job_status(
            job_id,
            JobStatus.PROCESSING,
            stage=JobStage.SENDING_EMAIL,
            percent=95,
            message="Sending notification email..."
        )

        print(f"[{job_id}] Stage 5: Sending email to {email_address}...")

        email.send_completion_email(
            to_email=email_address,
            job_id=job_id,
            prompt=prompt,
            thumbnail_url=files.get("thumbnail")
        )

        # Mark as completed
        memory_store.update_job_status(
            job_id,
            JobStatus.COMPLETED,
            stage=JobStage.SENDING_EMAIL,
            percent=100,
            message="Generation complete!",
            files=files
        )

        print(f"[{job_id}] Job completed successfully!")

    except Exception as e:
        error_message = str(e)
        print(f"[{job_id}] Job failed: {error_message}")
        traceback.print_exc()

        # Update job status to failed
        memory_store.update_job_status(
            job_id,
            JobStatus.FAILED,
            error=error_message
        )

        # Send failure email
        try:
            email.send_failure_email(
                to_email=email_address,
                job_id=job_id,
                prompt=prompt,
                error_message=error_message
            )
        except Exception as email_error:
            print(f"[{job_id}] Failed to send failure email: {email_error}")

    finally:
        # Clean up temporary files
        try:
            import shutil
            shutil.rmtree(work_dir, ignore_errors=True)
        except Exception:
            pass
