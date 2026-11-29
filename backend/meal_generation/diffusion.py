import torch
from diffusers import StableDiffusionPipeline


def _device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():  # Apple Silicon
        return "mps"
    return "cpu"


def load_image_model():
    device = _device()
    # float32 needs >8 GB on Apple GPUs and runs out of memory; half precision fits.
    dtype = torch.float16 if device in ("cuda", "mps") else torch.float32
    image_model = StableDiffusionPipeline.from_pretrained(
        "stable-diffusion-v1-5/stable-diffusion-v1-5",
        torch_dtype=dtype,
    ).to(device)
    image_model.enable_attention_slicing()  # lower peak memory, small speed cost
    return image_model


def generate_meal_image(image_prompt, image_model):
    # Stable Diffusion reads at most 77 tokens; the pipeline truncates longer prompts.
    result = image_model(image_prompt, num_inference_steps=30)
    return result.images[0]
