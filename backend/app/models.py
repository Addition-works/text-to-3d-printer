"""
Pydantic models for API request/response schemas.
"""

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, EmailStr, Field


class JobStatus(str, Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class JobStage(str, Enum):
    IMAGE_GENERATION = "image_generation"
    RECONSTRUCTION = "reconstruction"
    CONVERSION = "conversion"
    UPLOADING = "uploading"
    SENDING_EMAIL = "sending_email"


class JobCreate(BaseModel):
    """Request body for creating a new generation job."""
    prompt: str = Field(..., min_length=3, max_length=500, description="Description of the object to generate")
    email: EmailStr = Field(..., description="Email address for notification when complete")
    system_prompt: Optional[str] = Field(None, description="Optional custom style prompt")
    reference_image: Optional[str] = Field(None, description="Optional base64-encoded reference image for style context")


class JobProgress(BaseModel):
    """Progress information for a job."""
    stage: JobStage
    percent: int = Field(ge=0, le=100)
    message: Optional[str] = None


class JobFiles(BaseModel):
    """URLs to generated files."""
    glb: Optional[str] = None
    threemf: Optional[str] = None
    threemf_printable: Optional[str] = None
    thumbnail: Optional[str] = None


class JobResponse(BaseModel):
    """Response model for job status."""
    job_id: str
    status: JobStatus
    prompt: str
    progress: Optional[JobProgress] = None
    created_at: datetime
    completed_at: Optional[datetime] = None
    files: Optional[JobFiles] = None
    error: Optional[str] = None


class JobCreateResponse(BaseModel):
    """Response after creating a job."""
    job_id: str
    status: JobStatus
    created_at: datetime
    message: str = "Job queued. You will receive an email when processing is complete."


class HealthResponse(BaseModel):
    """Health check response."""
    model_config = {"protected_namespaces": ()}  # Allow model_ prefix

    status: str
    gpu_available: bool
    model_loaded: bool
    active_jobs: int
