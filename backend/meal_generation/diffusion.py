import gc
import os

import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline

STEPS = 20   # DPM++ reaches the quality of the default 50-step scheduler in ~20 steps

#choose a device when we need run the model
def _device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():  # Apple Silicon
        return "mps"
    return "cpu"

# calculate total system RAM.
def total_memory_gb() -> float:
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3

# whether to keep the image model loaded
# NUTRILENS_KEEP_IMAGE_MODEL is 1（ keep the model）/ 0  release it
#if the memeory< 16, release model(the model ~6 GB)
def keep_model_loaded() -> bool:
    override = os.environ.get("NUTRILENS_KEEP_IMAGE_MODEL")
    if override is not None:
        return override == "1"
    return total_memory_gb() >= 16

#choose the model ID from Hugging Face，load model
#improve the speed of image generation and lower memory
def load_image_model():
    device = _device()
    dtype = torch.float16 if device in ("cuda", "mps") else torch.float32
    image_model = StableDiffusionPipeline.from_pretrained(
        "stable-diffusion-v1-5/stable-diffusion-v1-5", torch_dtype=dtype,).to(device)
    image_model.scheduler = DPMSolverMultistepScheduler.from_config(image_model.scheduler.config)
    image_model.enable_attention_slicing()
    image_model.vae.enable_slicing()
    return image_model

#garbage collection and clear unused GPU memory caches
def release_memory() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

#generate image with specified denoising steps
def generate_meal_image(image_prompt, image_model):
    result = image_model(image_prompt, num_inference_steps=STEPS)
    return result.images[0]
