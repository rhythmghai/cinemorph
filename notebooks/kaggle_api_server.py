# %% [markdown]
# # CineMorph — GPU Generation API Server
# Runs a Flask API on Kaggle that accepts panel prompts and returns generated images.
# Your Mac UI calls this endpoint instead of running SD locally.

# %% [markdown]
# ## 1. Setup

# %%
import subprocess, sys, os
from pathlib import Path

def pip(*args):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *args])

pip(
    "diffusers==0.27.2",
    "transformers==4.38.2",
    "accelerate==0.27.2",
    "huggingface_hub==0.21.4",
    "flask",
    "flask-cors",
    "pyngrok",       # exposes localhost to public URL
    "loguru",
    "Pillow",
)
print("✓ Dependencies installed")

# %%
# Find project
project_root = None
for root, dirs, files in os.walk("/kaggle/input"):
    if "config.py" in files and "diffusion" in dirs:
        project_root = root
        break
if project_root is None:
    for root, dirs, files in os.walk("/kaggle/input"):
        if "config.py" in files:
            project_root = root
            break

assert project_root, "Project not found"
sys.path.insert(0, project_root)
print(f"Project: {project_root}")

# %%
import torch
print(f"CUDA: {torch.cuda.is_available()} | GPU: {torch.cuda.get_device_name(0)}")

# %% [markdown]
# ## 2. Load SD pipeline once (stays in memory for all requests)

# %%
from diffusers import StableDiffusionPipeline, DDIMScheduler
import torch

MODEL_ID = "runwayml/stable-diffusion-v1-5"
LORA_OUTPUT = Path("/kaggle/working/lora_output")

scheduler = DDIMScheduler.from_pretrained(
    MODEL_ID, subfolder="scheduler",
    clip_sample=False, set_alpha_to_one=False,
)

pipe = StableDiffusionPipeline.from_pretrained(
    MODEL_ID,
    scheduler=scheduler,
    torch_dtype=torch.float16,
    safety_checker=None,
    requires_safety_checker=False,
).to("cuda")

pipe.enable_attention_slicing()
pipe.enable_vae_slicing()
pipe.set_progress_bar_config(disable=True)

# Load LoRA if available
if LORA_OUTPUT.exists():
    try:
        pipe.load_lora_weights(str(LORA_OUTPUT))
        pipe.fuse_lora(lora_scale=0.8)
        print("✓ LoRA weights loaded")
    except Exception as e:
        print(f"LoRA load failed (continuing without): {e}")

print("✓ SD pipeline ready")

# %% [markdown]
# ## 3. Generation function

# %%
import base64
import io
from PIL import Image

def generate_panel(
    prompt: str,
    negative_prompt: str,
    num_steps: int = 25,
    guidance_scale: float = 7.5,
    width: int = 512,
    height: int = 512,
    seed: int = 42,
) -> str:
    """Generate one panel image, return as base64 PNG string."""
    generator = torch.Generator("cuda").manual_seed(seed)
    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=num_steps,
        guidance_scale=guidance_scale,
        width=width,
        height=height,
        generator=generator,
    )
    image = result.images[0]

    # Encode to base64
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def make_grid(images_b64: list[str], cols: int = 3) -> str:
    """Combine base64 panel images into a grid, return as base64."""
    images = [Image.open(io.BytesIO(base64.b64decode(b))) for b in images_b64]
    w, h = images[0].size
    rows = (len(images) + cols - 1) // cols
    padding = 8
    grid_w = cols * w + (cols + 1) * padding
    grid_h = rows * h + (rows + 1) * padding
    grid = Image.new("RGB", (grid_w, grid_h), (15, 15, 18))
    for i, img in enumerate(images):
        row, col = divmod(i, cols)
        grid.paste(img, (padding + col * (w + padding), padding + row * (h + padding)))
    buf = io.BytesIO()
    grid.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")

# Quick test
test_b64 = generate_panel(
    "a cinematic still, detective in the rain, noir style",
    "blurry, low quality",
)
print(f"✓ Test generation successful ({len(test_b64)//1024}KB)")

# %% [markdown]
# ## 4. Flask API server

# %%
from flask import Flask, request, jsonify
from flask_cors import CORS
import threading
import time

app = Flask(__name__)
CORS(app)   # allow requests from your Mac

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": MODEL_ID, "lora": LORA_OUTPUT.exists()})

@app.route("/generate", methods=["POST"])
def generate():
    """
    POST /generate
    Body: {
        "panels": [
            {
                "panel_index": 0,
                "prompt": "wide establishing shot, ...",
                "negative_prompt": "blurry, ...",
                "shot_type": "WIDE",
                "seed": 42
            },
            ...
        ],
        "guidance_scale": 7.5,
        "num_steps": 25
    }

    Returns: {
        "panels": [
            {"panel_index": 0, "image_b64": "...", "shot_type": "WIDE"},
            ...
        ],
        "grid_b64": "...",
        "session_id": "...",
        "elapsed_s": 21.3
    }
    """
    try:
        data = request.get_json()
        panels_data = data.get("panels", [])
        guidance_scale = data.get("guidance_scale", 7.5)
        num_steps = data.get("num_steps", 25)
        session_id = data.get("session_id", f"session_{int(time.time())}")

        if not panels_data:
            return jsonify({"error": "No panels provided"}), 400

        print(f"\n[{session_id}] Generating {len(panels_data)} panels...")
        t0 = time.time()

        results = []
        images_b64 = []

        for p in sorted(panels_data, key=lambda x: x["panel_index"]):
            idx = p["panel_index"]
            print(f"  Panel {idx} [{p.get('shot_type', '?')}]...")

            img_b64 = generate_panel(
                prompt=p["prompt"],
                negative_prompt=p.get("negative_prompt", "blurry, low quality"),
                num_steps=num_steps,
                guidance_scale=guidance_scale,
                seed=p.get("seed", 42 + idx),
            )
            results.append({
                "panel_index": idx,
                "image_b64": img_b64,
                "shot_type": p.get("shot_type", "MEDIUM"),
            })
            images_b64.append(img_b64)
            print(f"  Panel {idx} done ({len(img_b64)//1024}KB)")

        grid_b64 = make_grid(images_b64)
        elapsed = round(time.time() - t0, 1)

        print(f"[{session_id}] Done in {elapsed}s")
        return jsonify({
            "panels": results,
            "grid_b64": grid_b64,
            "session_id": session_id,
            "elapsed_s": elapsed,
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

# Start Flask in background thread
def run_flask():
    app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)

flask_thread = threading.Thread(target=run_flask, daemon=True)
flask_thread.start()
print("✓ Flask server running on port 5000")

# %% [markdown]
# ## 5. Expose via ngrok (gives your Mac a public URL)

# %%
from pyngrok import ngrok

# Get your free ngrok token from https://dashboard.ngrok.com/get-started/your-authtoken
# Paste it here:
NGROK_TOKEN = ""   # ← PASTE YOUR NGROK TOKEN HERE

if NGROK_TOKEN:
    ngrok.set_auth_token(NGROK_TOKEN)
    public_url = ngrok.connect(5000)
    api_url = str(public_url).replace("NgrokTunnel: ", "").split(" ")[0].strip('"')
    print(f"\n{'='*60}")
    print(f"✓ PUBLIC API URL: {api_url}")
    print(f"{'='*60}")
    print(f"\nCopy this URL into your Mac's .env file:")
    print(f"  CINEMORPH_API_URL={api_url}")
    print(f"\nHealth check: {api_url}/health")
    print(f"Generate endpoint: {api_url}/generate  (POST)")
else:
    print("⚠ No ngrok token provided.")
    print("Get a free token at: https://dashboard.ngrok.com/get-started/your-authtoken")
    print("Paste it in NGROK_TOKEN above and re-run this cell.")

# %% [markdown]
# ## 6. Keep alive (run this — notebook must stay open)

# %%
print("Server is running. Keep this notebook open.")
print("Your Mac UI will call the API URL above for all generation requests.")
print("\nTest with:")
print(f'  curl {api_url}/health')
print("\nPress Stop to shut down the server.")

# Keep the kernel alive
import time
while True:
    time.sleep(60)
    print(f"[{time.strftime('%H:%M:%S')}] Server alive...")
