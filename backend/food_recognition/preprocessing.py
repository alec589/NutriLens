"""Image loading helper shared by the CNN classifiers."""

import io
from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image, ImageOps

ImageInput = Union[str, Path, bytes, io.BytesIO, Image.Image, np.ndarray]


def load_pil_image(image_input: ImageInput) -> Image.Image:
    """Load an RGB PIL Image from path, raw bytes, file-like stream, PIL Image, or ndarray."""
    if isinstance(image_input, Image.Image):
        img = ImageOps.exif_transpose(image_input)
        return img.convert("RGB")
    if isinstance(image_input, (str, Path)):
        path = Path(image_input)
        if not path.exists():
            raise FileNotFoundError(f"Image file not found: {path}")
        with Image.open(path) as im:
            return ImageOps.exif_transpose(im).convert("RGB")
    if isinstance(image_input, bytes):
        with Image.open(io.BytesIO(image_input)) as im:
            return ImageOps.exif_transpose(im).convert("RGB")
    if isinstance(image_input, io.BytesIO):
        image_input.seek(0)
        with Image.open(image_input) as im:
            return ImageOps.exif_transpose(im).convert("RGB")
    if isinstance(image_input, np.ndarray):
        arr = image_input
        if arr.dtype != np.uint8:
            arr = np.clip(arr * 255.0 if arr.max() <= 1.0 else arr, 0, 255).astype(np.uint8)
        return Image.fromarray(arr).convert("RGB")
    raise TypeError(f"Unsupported image_input type: {type(image_input)!r}")
