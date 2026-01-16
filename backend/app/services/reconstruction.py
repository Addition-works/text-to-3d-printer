"""
3D Reconstruction service using Replicate's hosted Trellis 2.

Uses the fishwowater/trellis2 model on Replicate - no local GPU required.
"""

import os
import tempfile
import requests
from typing import Callable, Optional

import replicate


# Replicate model version
TRELLIS2_MODEL = "fishwowater/trellis2:52e1ad6852599ea10ce8e257635a3c11485cba51c181ea5173e34d9b2955b226"


def is_trellis_available() -> bool:
    """Check if Trellis 2 is available (via Replicate API)."""
    return bool(os.environ.get("REPLICATE_API_TOKEN"))


def is_model_loaded() -> bool:
    """For compatibility - Replicate models are always 'loaded'."""
    return is_trellis_available()


def reconstruct_3d(
    image_url: str,
    output_dir: Optional[str] = None,
    seed: int = 42,
    on_progress: Optional[Callable[[int, str], None]] = None
) -> dict:
    """
    Use Replicate's Trellis 2 to reconstruct a 3D model from an image URL.

    Args:
        image_url: URL to the input image (must be publicly accessible)
        output_dir: Directory to save output files (creates temp dir if None)
        seed: Random seed for reproducibility
        on_progress: Optional callback for progress updates (percent, message)

    Returns:
        dict with paths to output files: {"glb": path, "thumbnail": path}
    """
    if not is_trellis_available():
        raise RuntimeError("REPLICATE_API_TOKEN not set")

    # Create output directory
    if output_dir is None:
        output_dir = tempfile.mkdtemp(prefix="trellis2_")
    else:
        os.makedirs(output_dir, exist_ok=True)

    # Progress callback helper
    def report_progress(percent: int, message: str):
        if on_progress:
            on_progress(percent, message)
        print(f"  [{percent}%] {message}")

    report_progress(10, "Sending image to Replicate Trellis 2...")

    try:
        # Run Trellis 2 on Replicate
        output = replicate.run(
            TRELLIS2_MODEL,
            input={
                "image": image_url,
                "seed": seed,
                "pipeline_type": "1024_cascade",  # Good balance of quality/speed
                "generate_model": True,
                "generate_video": False,  # Skip video to speed up
                "texture_size": 2048,
                "sparse_structure_steps": 12,
                "shape_slat_steps": 12,
                "tex_slat_steps": 12,
            }
        )

        report_progress(70, "Trellis 2 reconstruction complete")

    except Exception as e:
        print(f"Replicate Trellis 2 failed: {e}")
        raise RuntimeError(f"3D reconstruction failed: {e}")

    output_paths = {}

    # Download the GLB file
    glb_url = output.get("model_file")
    if glb_url:
        report_progress(80, "Downloading GLB model...")
        glb_path = os.path.join(output_dir, "model.glb")
        _download_file(glb_url, glb_path)
        output_paths["glb"] = glb_path
        report_progress(90, f"Saved GLB: {glb_path}")
    else:
        raise RuntimeError("Trellis 2 did not return a GLB model")

    # Download the preprocessed image as thumbnail
    thumbnail_url = output.get("no_background_image")
    if thumbnail_url:
        thumbnail_path = os.path.join(output_dir, "thumbnail.png")
        _download_file(thumbnail_url, thumbnail_path)
        output_paths["thumbnail"] = thumbnail_path
    else:
        # Use original image URL as fallback - download it
        thumbnail_path = os.path.join(output_dir, "thumbnail.png")
        _download_file(image_url, thumbnail_path)
        output_paths["thumbnail"] = thumbnail_path

    report_progress(100, "3D reconstruction complete")
    return output_paths


def _download_file(url: str, path: str) -> None:
    """Download a file from URL to local path."""
    response = requests.get(url, stream=True)
    response.raise_for_status()
    with open(path, 'wb') as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
