"""
Image generation service using Replicate / Nano Banana.
Extracted from app.py lines 110-203.
"""

import base64
from io import BytesIO

import replicate
import requests
from PIL import Image

from backend.app.config import DEFAULT_SYSTEM_PROMPT, IMAGE_SIZE, REPLICATE_MODEL


def upload_image_to_temp_url(image: Image.Image) -> str:
    """
    Convert a PIL Image to a data URI for use with Replicate.
    Nano Banana accepts base64 data URIs directly.
    """
    buffered = BytesIO()
    image.save(buffered, format="PNG")
    img_base64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{img_base64}"


def generate_single_image(
    prompt: str,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> Image.Image:
    """
    Generate a single image from a text prompt using Nano Banana.

    This is a simplified version that generates only 1 image (no selection step).

    Args:
        prompt: The user's text prompt
        system_prompt: Additional context/style instructions

    Returns:
        PIL Image

    Raises:
        RuntimeError: If image generation fails
    """
    # Combine user prompt with system prompt for nano-banana
    full_prompt = f"{prompt}. {system_prompt}"

    print(f"Generating image with prompt: {prompt[:50]}...")

    try:
        # Build input dict for nano-banana
        input_dict = {
            "prompt": full_prompt,
            "output_format": "png",
        }

        output = replicate.run(
            REPLICATE_MODEL,
            input=input_dict
        )

        print(f"  Output type: {type(output)}")

        # nano-banana returns a single URI string (not a list)
        # But also handle FileOutput objects from replicate library
        if output:
            # Get the URL from the output
            if hasattr(output, 'url'):
                # FileOutput object
                image_url = output.url
            elif hasattr(output, 'read'):
                # File-like object - read directly
                img = Image.open(output).convert("RGB")
                return img
            elif isinstance(output, str):
                # Direct URL string
                image_url = output
            else:
                raise RuntimeError(f"Unexpected output format: {type(output)}")

            response = requests.get(image_url)
            response.raise_for_status()
            img = Image.open(BytesIO(response.content)).convert("RGB")
            print("  Image generated successfully")
            return img
        else:
            raise RuntimeError("No output from image generation")

    except Exception as e:
        print(f"  Error generating image: {e}")
        raise RuntimeError(f"Image generation failed: {e}")
