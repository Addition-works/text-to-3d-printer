"""
Image generation service using Replicate / Nano Banana.
"""

import base64
from io import BytesIO
from typing import Optional, Tuple

import replicate
import requests
from PIL import Image

from backend.app.config import DEFAULT_SYSTEM_PROMPT, IMAGE_SIZE, REPLICATE_MODEL


def generate_single_image(
    prompt: str,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    reference_image_base64: Optional[str] = None,
) -> Tuple[Image.Image, str]:
    """
    Generate a single image from a text prompt using Nano Banana.

    Args:
        prompt: The user's text prompt
        system_prompt: Additional context/style instructions
        reference_image_base64: Optional base64-encoded reference image for style context

    Returns:
        Tuple of (PIL Image, image_url)
        - image_url is needed for passing to Trellis 2 on Replicate

    Raises:
        RuntimeError: If image generation fails
    """
    # Combine user prompt with system prompt for nano-banana
    # If reference image provided, add context to the prompt
    if reference_image_base64:
        full_prompt = f"{prompt}. Use the included reference image as additional context for style and design. {system_prompt}"
    else:
        full_prompt = f"{prompt}. {system_prompt}"

    print(f"Generating image with prompt: {prompt[:50]}...")
    if reference_image_base64:
        print(f"  Reference image provided (base64 length: {len(reference_image_base64)})")

    try:
        # Build input dict for nano-banana
        input_dict = {
            "prompt": full_prompt,
            "output_format": "png",
        }

        # Add reference image if provided (as data URI for Replicate)
        # Nano Banana uses "image_input" parameter as an array of image URIs
        if reference_image_base64:
            # Ensure it has the data URI prefix
            if not reference_image_base64.startswith("data:"):
                # Assume it's a PNG/JPEG and add the prefix
                image_uri = f"data:image/png;base64,{reference_image_base64}"
            else:
                image_uri = reference_image_base64
            # image_input takes an array of images
            input_dict["image_input"] = [image_uri]
            print(f"  Added reference image to image_input array")

        output = replicate.run(
            REPLICATE_MODEL,
            input=input_dict
        )

        print(f"  Output type: {type(output)}")

        # nano-banana returns a single URI string (not a list)
        # But also handle FileOutput objects from replicate library
        image_url = None

        if output:
            # Get the URL from the output
            if hasattr(output, 'url'):
                # FileOutput object
                image_url = output.url
            elif hasattr(output, 'read'):
                # File-like object - this is trickier, we need to upload it somewhere
                # For now, read it and we'll handle URL separately
                img = Image.open(output).convert("RGB")
                # We don't have a URL in this case - will need to upload to GCS
                return img, None
            elif isinstance(output, str):
                # Direct URL string
                image_url = output
            else:
                raise RuntimeError(f"Unexpected output format: {type(output)}")

            response = requests.get(image_url)
            response.raise_for_status()
            img = Image.open(BytesIO(response.content)).convert("RGB")
            print(f"  Image generated successfully: {image_url}")
            return img, image_url
        else:
            raise RuntimeError("No output from image generation")

    except Exception as e:
        print(f"  Error generating image: {e}")
        raise RuntimeError(f"Image generation failed: {e}")
