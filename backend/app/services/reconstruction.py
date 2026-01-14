"""
3D Reconstruction service using Trellis 2.
Extracted from app.py lines 51-331.

NOTE: Trellis imports are deferred to runtime to allow the API to start
without GPU/CUDA dependencies. The Trellis modules are only loaded when
reconstruct_3d() is actually called.
"""

import os
import tempfile
from typing import Callable, Optional, TYPE_CHECKING

from PIL import Image

from backend.app.config import TRELLIS_MODEL_PATH

# Set environment variables for Trellis 2
os.environ.setdefault('OPENCV_IO_ENABLE_OPENEXR', '1')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

# Lazy-loaded modules
_trellis_pipeline = None
_torch = None
_o_voxel = None
_trellis_loaded = False


def _ensure_trellis_loaded():
    """Lazy-load Trellis 2 modules when first needed."""
    global _trellis_loaded, _torch, _o_voxel

    if _trellis_loaded:
        return True

    try:
        import torch
        from trellis2.pipelines import Trellis2ImageTo3DPipeline
        import o_voxel

        _torch = torch
        _o_voxel = o_voxel
        _trellis_loaded = True
        print("Trellis 2 modules loaded successfully")
        return True
    except ImportError as e:
        print(f"Failed to import Trellis 2: {e}")
        return False


def is_trellis_available() -> bool:
    """Check if Trellis 2 can be loaded (without actually loading it)."""
    # Only return True if we've successfully loaded it before
    return _trellis_loaded


def get_trellis_pipeline():
    """Lazy-load Trellis 2 pipeline."""
    global _trellis_pipeline

    # Ensure Trellis modules are loaded first
    if not _ensure_trellis_loaded():
        return None

    if _trellis_pipeline is None:
        # Import here after ensuring modules are loaded
        from trellis2.pipelines import Trellis2ImageTo3DPipeline

        print("Loading Trellis 2 model (this may take a moment)...")

        # Set HF token for authentication (needed for gated models like DINOv3)
        hf_token = os.environ.get("HF_TOKEN")
        if hf_token:
            print("Using HF_TOKEN for authentication")
            try:
                from huggingface_hub import login
                login(token=hf_token, add_to_git_credential=False)
            except Exception as e:
                print(f"Warning: Could not login to HuggingFace: {e}")

        try:
            # Load from local path if available, otherwise from HuggingFace
            if os.path.exists(TRELLIS_MODEL_PATH) and os.path.isdir(TRELLIS_MODEL_PATH):
                print(f"Loading from local path: {TRELLIS_MODEL_PATH}")
                _trellis_pipeline = Trellis2ImageTo3DPipeline.from_pretrained(TRELLIS_MODEL_PATH)
            else:
                print("Loading from HuggingFace: microsoft/TRELLIS.2-4B")
                _trellis_pipeline = Trellis2ImageTo3DPipeline.from_pretrained('microsoft/TRELLIS.2-4B')
            _trellis_pipeline.cuda()
            print("Trellis 2 model loaded successfully")
        except Exception as e:
            print(f"Failed to load Trellis 2 model: {e}")
            return None
    return _trellis_pipeline


def is_model_loaded() -> bool:
    """Check if the Trellis 2 model is loaded."""
    return _trellis_pipeline is not None


def reconstruct_3d(
    image: Image.Image,
    output_dir: Optional[str] = None,
    seed: int = 42,
    on_progress: Optional[Callable[[int, str], None]] = None
) -> dict:
    """
    Use Trellis 2 to reconstruct a 3D model from an image.

    Trellis 2 handles background removal internally via rembg during preprocessing.
    It generates a full 3D mesh with PBR materials (base color, roughness, metallic, opacity).

    Args:
        image: Input PIL Image
        output_dir: Directory to save output files (creates temp dir if None)
        seed: Random seed for reproducibility
        on_progress: Optional callback for progress updates (percent, message)

    Returns:
        dict with paths to output files: {"glb": path, "thumbnail": path}
    """
    # Lazy-load Trellis modules
    if not _ensure_trellis_loaded():
        raise RuntimeError(
            "Trellis 2 is not available. "
            "Make sure you're running in the Docker container with GPU support."
        )

    pipeline = get_trellis_pipeline()
    if pipeline is None:
        raise RuntimeError("Failed to load Trellis 2 model")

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

    report_progress(5, "Preprocessing image...")

    # Debug directory
    debug_dir = "/tmp/trellis_debug"
    os.makedirs(debug_dir, exist_ok=True)

    # Save input for debugging
    image.save(f"{debug_dir}/input_image.png")

    # Preprocess image for Trellis 2
    processed_image = pipeline.preprocess_image(image)
    processed_image.save(f"{debug_dir}/preprocessed_image.png")

    # Also save as thumbnail
    thumbnail_path = os.path.join(output_dir, "thumbnail.png")
    # Create a smaller thumbnail (512x512)
    thumbnail = processed_image.copy()
    thumbnail.thumbnail((512, 512), Image.Resampling.LANCZOS)
    thumbnail.save(thumbnail_path)

    report_progress(10, "Running Trellis 2 reconstruction...")

    # Run the pipeline with default parameters optimized for quality
    _torch.manual_seed(seed)

    try:
        # Run Trellis 2 inference with return_latent=True
        outputs, latents = pipeline.run(
            processed_image,
            seed=seed,
            return_latent=True,
        )

        mesh = outputs[0]
        shape_slat, tex_slat, res = latents

        report_progress(50, f"Reconstruction complete (resolution: {res})")

        # Simplify mesh to respect nvdiffrast limits
        mesh.simplify(16777216)

    except Exception as e:
        print(f"Trellis 2 inference failed: {e}")
        import traceback
        traceback.print_exc()
        raise RuntimeError(f"3D reconstruction failed: {e}")

    output_paths = {"thumbnail": thumbnail_path}

    # Export to GLB (with full PBR materials and colors)
    report_progress(60, "Exporting GLB with PBR materials...")

    try:
        glb_path = os.path.join(output_dir, "model.glb")

        # Decode latents to get the mesh with proper attributes for GLB export
        glb_mesh = pipeline.decode_latent(shape_slat, tex_slat, res)[0]

        # Use o_voxel for high-quality GLB export with PBR materials
        glb = _o_voxel.postprocess.to_glb(
            vertices=glb_mesh.vertices,
            faces=glb_mesh.faces,
            attr_volume=glb_mesh.attrs,
            coords=glb_mesh.coords,
            attr_layout=pipeline.pbr_attr_layout,
            grid_size=res,
            aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
            texture_size=2048,
            decimation_target=500000,
            remesh=True,
            remesh_band=1,
            remesh_project=0,
            use_tqdm=True,
        )

        # Export with PNG textures
        glb.export(glb_path, extension_webp=False)
        output_paths["glb"] = glb_path
        report_progress(80, f"Saved GLB: {glb_path}")

        # Clean up GPU memory
        _torch.cuda.empty_cache()

    except Exception as e:
        print(f"  Warning: GLB export with o_voxel failed: {e}")
        import traceback
        traceback.print_exc()
        raise RuntimeError(f"GLB export failed: {e}")

    return output_paths
