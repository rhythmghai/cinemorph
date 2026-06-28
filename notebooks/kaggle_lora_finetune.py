# %% [markdown]
# ## CineMorph — LoRA Fine-tuning on Kaggle GPU
# Fine-tunes SD 1.5 on LAION-Aesthetics cinematic subset using LoRA.
# Output: adapter weights to download and use locally via CineMorphDiffusion(lora_path=...)

# %% [markdown]
# ## 1. Install dependencies

# %%
import subprocess, sys

def pip(*args):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *args])

pip(
    "diffusers==0.26.3",
    "accelerate",
    "transformers",
    "peft",                 # LoRA implementation
    "datasets",
    "bitsandbytes",         # 8-bit Adam optimiser
    "loguru",
    "Pillow",
)

# %% [markdown]
# ## 2. Verify GPU

# %%
import torch
print(f"CUDA : {torch.cuda.is_available()}")
print(f"GPU  : {torch.cuda.get_device_name(0)}")
print(f"VRAM : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# %% [markdown]
# ## 3. Download cinematic training images
# Using LAION-Aesthetics via HuggingFace datasets (streaming = no full download)

# %%
from datasets import load_dataset
from pathlib import Path
from PIL import Image
import os

TRAIN_DIR = Path("/kaggle/working/train_images")
TRAIN_DIR.mkdir(exist_ok=True)

MAX_IMAGES = 2000   # enough for LoRA (overfits fast, we want ~500-2000)

print(f"Streaming LAION-Aesthetics, saving {MAX_IMAGES} images...")

dataset = load_dataset(
    "bhargavsdesai/laion_improved_aesthetics_6plus_with_images",
    split="train",
    streaming=True,
)

saved = 0
captions = []

for item in dataset:
    if saved >= MAX_IMAGES:
        break
    try:
        img = item["image"]
        if img is None:
            continue
        if isinstance(img, dict):      # some datasets encode as dict
            continue

        # Filter for cinematic aspect ratio (~16:9 or ~4:3)
        w, h = img.size
        ratio = w / h
        if not (1.2 < ratio < 2.0):
            continue

        img = img.resize((512, 512)).convert("RGB")
        path = TRAIN_DIR / f"img_{saved:04d}.jpg"
        img.save(path)
        captions.append(item.get("TEXT", "a cinematic scene, photorealistic, 8k"))
        saved += 1

        if saved % 200 == 0:
            print(f"  Saved {saved}/{MAX_IMAGES}")
    except Exception:
        continue

print(f"Total training images: {saved}")

# Save captions
with open(TRAIN_DIR / "captions.txt", "w") as f:
    f.write("\n".join(captions))

# %% [markdown]
# ## 4. Create metadata.jsonl for diffusers training script

# %%
import json

metadata_path = TRAIN_DIR / "metadata.jsonl"
image_files = sorted(TRAIN_DIR.glob("*.jpg"))

with open(metadata_path, "w") as f:
    for i, (img_path, caption) in enumerate(zip(image_files, captions)):
        f.write(json.dumps({
            "file_name": img_path.name,
            "text": caption,
        }) + "\n")

print(f"Metadata written: {len(image_files)} records")

# %% [markdown]
# ## 5. LoRA training with diffusers train_text_to_image_lora.py

# %%
# Download the official diffusers LoRA training script
import urllib.request
script_url = (
    "https://raw.githubusercontent.com/huggingface/diffusers/main/examples/"
    "text_to_image/train_text_to_image_lora.py"
)
urllib.request.urlretrieve(script_url, "/kaggle/working/train_lora.py")
print("Training script downloaded")

# %%
OUTPUT_LORA = "/kaggle/working/lora_output"

train_cmd = [
    sys.executable, "/kaggle/working/train_lora.py",
    "--pretrained_model_name_or_path", "runwayml/stable-diffusion-v1-5",
    "--train_data_dir", str(TRAIN_DIR),
    "--caption_column", "text",
    "--output_dir", OUTPUT_LORA,
    "--resolution", "512",
    "--train_batch_size", "4",
    "--gradient_accumulation_steps", "4",
    "--num_train_epochs", "3",
    "--learning_rate", "1e-4",
    "--lr_scheduler", "cosine",
    "--lr_warmup_steps", "100",
    "--rank", "8",                   # LoRA rank (4-16, higher = more params)
    "--mixed_precision", "fp16",
    "--seed", "42",
    "--checkpointing_steps", "500",
    "--validation_epochs", "1",
    "--validation_prompt", "a cinematic still, detective in the rain, noir style, dramatic lighting",
    "--report_to", "none",
]

print("Starting LoRA training...")
print("Estimated time: ~30-45 min on T4")
subprocess.check_call(train_cmd)
print("Training complete!")

# %% [markdown]
# ## 6. Test the fine-tuned LoRA

# %%
from diffusers import StableDiffusionPipeline, DDIMScheduler
import torch

scheduler = DDIMScheduler.from_pretrained(
    "runwayml/stable-diffusion-v1-5", subfolder="scheduler"
)
pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    scheduler=scheduler,
    torch_dtype=torch.float16,
    safety_checker=None,
).to("cuda")

pipe.load_lora_weights(OUTPUT_LORA)

test_prompts = [
    "a noir detective in the rain, dramatic shadows, cinematic, 35mm film",
    "a samurai at sunset, golden hour, wide establishing shot, 8k",
    "close-up of a woman's eyes reflecting city lights, photorealistic",
]

for i, prompt in enumerate(test_prompts):
    img = pipe(
        prompt,
        negative_prompt="blurry, low quality, distorted",
        num_inference_steps=25,
        guidance_scale=7.5,
        generator=torch.Generator("cuda").manual_seed(42),
    ).images[0]
    img.save(f"/kaggle/working/lora_test_{i}.png")
    print(f"Test {i} saved")

# %% [markdown]
# ## 7. Zip LoRA weights for download

# %%
import shutil
shutil.make_archive("/kaggle/working/lora_output", "zip", OUTPUT_LORA)
size_mb = Path("/kaggle/working/lora_output.zip").stat().st_size / 1e6
print(f"LoRA weights saved: /kaggle/working/lora_output.zip ({size_mb:.1f} MB)")
print("\nNext steps:")
print("  1. Download lora_output.zip from the output panel")
print("  2. Extract to ~/cinemorph/data/lora/")
print("  3. In CineMorphDiffusion: lora_path='data/lora/lora_output'")
