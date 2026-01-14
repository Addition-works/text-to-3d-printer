"""
Google Cloud Storage service for artifact management.
"""

import os
from datetime import timedelta
from typing import Optional

from google.cloud import storage
from google.cloud.exceptions import NotFound

from backend.app.config import GCS_BUCKET


class GCSStorage:
    """Google Cloud Storage wrapper for uploading and accessing 3D model artifacts."""

    def __init__(self, bucket_name: Optional[str] = None):
        """
        Initialize GCS client.

        Args:
            bucket_name: GCS bucket name. Defaults to config value.
        """
        self.client = storage.Client()
        self.bucket_name = bucket_name or GCS_BUCKET
        self.bucket = self.client.bucket(self.bucket_name)

    def upload_file(self, local_path: str, remote_path: str, content_type: Optional[str] = None) -> str:
        """
        Upload a file to GCS.

        Args:
            local_path: Path to local file
            remote_path: Destination path in bucket (e.g., "jobs/{job_id}/model.glb")
            content_type: Optional MIME type

        Returns:
            Public URL to the uploaded file
        """
        blob = self.bucket.blob(remote_path)

        # Set content type based on extension if not provided
        if content_type is None:
            ext = os.path.splitext(local_path)[1].lower()
            content_types = {
                '.glb': 'model/gltf-binary',
                '.gltf': 'model/gltf+json',
                '.3mf': 'application/vnd.ms-package.3dmanufacturing-3dmodel+xml',
                '.stl': 'model/stl',
                '.png': 'image/png',
                '.jpg': 'image/jpeg',
                '.jpeg': 'image/jpeg',
            }
            content_type = content_types.get(ext, 'application/octet-stream')

        blob.upload_from_filename(local_path, content_type=content_type)

        # Return the public URL
        return f"https://storage.googleapis.com/{self.bucket_name}/{remote_path}"

    def get_signed_url(self, remote_path: str, expiration_hours: int = 24) -> str:
        """
        Generate a signed URL for private file access.

        Args:
            remote_path: Path in bucket
            expiration_hours: How long the URL is valid

        Returns:
            Signed URL string
        """
        blob = self.bucket.blob(remote_path)
        return blob.generate_signed_url(
            expiration=timedelta(hours=expiration_hours),
            method="GET"
        )

    def file_exists(self, remote_path: str) -> bool:
        """Check if a file exists in the bucket."""
        blob = self.bucket.blob(remote_path)
        return blob.exists()

    def download_file(self, remote_path: str) -> bytes:
        """
        Download a file from the bucket.

        Args:
            remote_path: Path in bucket

        Returns:
            File contents as bytes
        """
        blob = self.bucket.blob(remote_path)
        return blob.download_as_bytes()

    def delete_file(self, remote_path: str) -> bool:
        """
        Delete a file from the bucket.

        Returns:
            True if deleted, False if not found
        """
        blob = self.bucket.blob(remote_path)
        try:
            blob.delete()
            return True
        except NotFound:
            return False

    def delete_job_files(self, job_id: str) -> int:
        """
        Delete all files for a job.

        Returns:
            Number of files deleted
        """
        prefix = f"jobs/{job_id}/"
        blobs = self.bucket.list_blobs(prefix=prefix)
        count = 0
        for blob in blobs:
            blob.delete()
            count += 1
        return count


# Singleton instance
_storage_instance: Optional[GCSStorage] = None


def get_storage() -> GCSStorage:
    """Get the singleton GCS storage instance."""
    global _storage_instance
    if _storage_instance is None:
        _storage_instance = GCSStorage()
    return _storage_instance
