import gc
import os

import torch
from diffusers import StableDiffusionPipeline

SIZE = 448   # SD 1.5 works up to 512; 448 is ~25% faster and needs less memory
STEPS = 25


def _device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():  # Apple Silicon
        return "mps"
    return "cpu"


def total_memory_gb() -> float:
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3


def keep_model_loaded() -> bool:
    """Keep the model in memory between requests only on machines with plenty of RAM.

    On an 8 GB machine a resident model (~6 GB) pushes the system into swap and every
    request, even other apps, becomes very slow. Override with NUTRILENS_KEEP_IMAGE_MODEL=1/0.
    """
    override = os.environ.get("NUTRILENS_KEEP_IMAGE_MODEL")
    if override is not None:
        return override == "1"
    return total_memory_gb() >= 16


def load_image_model():
    device = _device()
    # float32 needs >8 GB on Apple GPUs and runs out of memory; half precision fits.
    dtype = torch.float16 if device in ("cuda", "mps") else torch.float32
    image_model = StableDiffusionPipeline.from_pretrained(
        "stable-diffusion-v1-5/stable-diffusion-v1-5",
        torch_dtype=dtype,
    ).to(device)
    image_model.enable_attention_slicing()  # lower peak memory, small speed cost
    image_model.enable_vae_slicing()
    return image_model


def release_memory() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def generate_meal_image(image_prompt, image_model):
    # Stable Diffusion reads at most 77 tokens; the pipeline truncates longer prompts.
    result = image_model(image_prompt, height=SIZE, width=SIZE, num_inference_steps=STEPS)
    return result.images[0]
