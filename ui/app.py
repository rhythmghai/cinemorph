"""
CineMorph Gradio UI
====================
Run: python ui/app.py

Set CINEMORPH_API_URL to use Kaggle GPU for generation:
  export CINEMORPH_API_URL=https://xxxx.ngrok-free.app
  python ui/app.py
"""

from __future__ import annotations
import os, sys, time, threading
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import gradio as gr
from loguru import logger
from PIL import Image

from agents.state import CineMorphState, PipelineStage
from agents.scene_decomposer_agent import scene_decomposer_agent
from agents.style_agent import style_agent
from agents.continuity_checker_agent import continuity_checker_agent
from ui.generation_client import generate, check_api_health, is_api_mode

# ── Constants ─────────────────────────────────────────────────────────────────
LORA_PATH   = str(Path("data/lora")) if Path("data/lora").exists() else None
OUTPUTS_DIR = Path("data/outputs")
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

STYLES = ["cinematic","noir","fantasy","anime","watercolor","impressionism","sci-fi","western"]

EXAMPLES = [
    ["A detective steps out of his car into a rain-soaked alley.\nHe pulls his coat tight, scanning the shadows for movement.\nA flicker of light catches his eye from a broken window above.\nHe reaches for his gun, heart pounding in the silence.", "noir"],
    ["A young warrior stands at the edge of an ancient forest at dawn.\nShe draws her sword as shadows move between the trees.\nA dragon emerges from the mist, its scales shimmering gold.\nTheir eyes meet — a silent agreement before the battle begins.", "fantasy"],
    ["The last starship drops out of warp above a dying planet.\nCaptain Reyes stares at the burning surface through the viewport.\nHer crew looks to her — ten thousand people still on the ground.\nShe grips the armrest and gives the order to descend.", "sci-fi"],
]

CSS = """
:root {
    --bg: #0d0d0f; --surface: #16161a; --border: #2a2a32;
    --amber: #f5a623; --amber-dim: #7a5212;
    --text: #e8e6e0; --muted: #6b6b78;
    --green: #4caf7d; --red: #e05c5c;
}
body, .gradio-container { background: var(--bg) !important; color: var(--text) !important; }
#header { background: linear-gradient(135deg,#0d0d0f,#1a1020); border-bottom: 1px solid var(--amber-dim); padding: 20px 28px; }
#title { font-size: 1.9rem; font-weight: 700; color: var(--amber) !important; margin: 0; letter-spacing: -0.02em; }
#subtitle { color: var(--muted); font-size: 0.78rem; letter-spacing: 0.12em; text-transform: uppercase; margin: 3px 0 0; }
#api-badge { display:inline-block; padding:3px 10px; border-radius:12px; font-size:0.72rem; font-weight:600; letter-spacing:0.05em; text-transform:uppercase; }
.api-on  { background:#0d2a1a; color:var(--green); }
.api-off { background:#2a1f00; color:var(--amber); }
.label { font-size:0.68rem; font-weight:600; letter-spacing:0.14em; text-transform:uppercase; color:var(--muted); margin-bottom:5px; }
.gradio-container textarea, .gradio-container input, .gradio-container select {
    background: var(--surface) !important; border: 1px solid var(--border) !important;
    color: var(--text) !important; border-radius: 6px !important;
}
#log-box textarea { background:#0a0a0c !important; color:#7ee787 !important; font-family:'JetBrains Mono',monospace !important; font-size:0.76rem !important; }
button.primary { background: var(--amber) !important; color:#000 !important; font-weight:600 !important; border:none !important; border-radius:6px !important; }
button.secondary { background:transparent !important; color:var(--amber) !important; border:1px solid var(--amber) !important; border-radius:6px !important; }
hr { border:none; border-top:1px solid var(--border); margin:14px 0; }
"""

# ── Agent runner ──────────────────────────────────────────────────────────────
class Runner:
    def __init__(self):
        self.logs: list[str] = []
        self._lock = threading.Lock()

    def log(self, msg):
        with self._lock:
            self.logs.append(msg)

    def get_logs(self) -> str:
        with self._lock:
            return "\n".join(self.logs[-40:])

    def run_pre_generation(self, story: str, style: str) -> CineMorphState:
        self.logs = []
        self.log("▶ Scene Decomposer Agent")
        state = CineMorphState(
            story=story, style_hint=style,
            session_id=f"s{int(time.time())}",
            lora_path=LORA_PATH, use_lora=LORA_PATH is not None,
        )
        state = scene_decomposer_agent(state)
        self.log(f"  ✓ {state.n_panels} panels")
        for p in state.panels:
            self.log(f"    [{p['shot_type']}] {p['subject']}")
        self.log("▶ Style Agent")
        state.panel_references = {}
        state = style_agent(state)
        self.log(f"  ✓ Style: {state.style_decision['primary_style']}")
        self.log(f"  {state.style_decision['rationale'][:70]}...")
        return state

runner = Runner()

# ── Helpers ───────────────────────────────────────────────────────────────────
def fmt_panel_table(panels):
    if not panels: return "_No panels yet_"
    rows = ["| # | Shot | Subject | Mood |", "|---|------|---------|------|"]
    for p in panels:
        rows.append(f"| {p['panel_index']} | {p['shot_type']} | {p['subject'][:28]} | {p['mood'][:28]} |")
    return "\n".join(rows)

def fmt_continuity(report):
    if not report: return "_Generate storyboard to see continuity analysis_"
    status = "✅ PASS" if report["overall_pass"] else "⚠️  ISSUES"
    lines = [f"**{status}** — avg similarity: {report['avg_similarity']:.3f}", "", report["recommendation"], ""]
    for s in report.get("scores", []):
        flag = " ⚠" if s["flagged"] else ""
        lines.append(f"Panel {s['panel_a']}↔{s['panel_b']}: {s['similarity']:.3f}{flag}")
    return "\n".join(lines)

def api_badge():
    mode = is_api_mode()
    cls  = "api-on" if mode else "api-off"
    txt  = f"GPU API ✓ ({os.environ.get('CINEMORPH_API_URL','')[:30]}...)" if mode else "Local Mode (slow)"
    return f'<span id="api-badge" class="{cls}">{txt}</span>'

# ── Build UI ──────────────────────────────────────────────────────────────────
def build():
    with gr.Blocks(css=CSS, title="CineMorph", theme=gr.themes.Base()) as demo:

        gr.HTML(f"""
        <div id="header">
            <h1 id="title">🎬 CineMorph</h1>
            <p id="subtitle">Story → CLIP RAG → LangGraph → Diffusion → Storyboard &nbsp;{api_badge()}</p>
        </div>""")

        state_store = gr.State(value=None)

        with gr.Row(equal_height=False):

            # ── LEFT: Input ───────────────────────────────────────────────────
            with gr.Column(scale=4, min_width=340):

                gr.HTML('<p class="label">Story</p>')
                story_box = gr.Textbox(
                    lines=6, show_label=False,
                    placeholder="Write your story. Each sentence → one storyboard panel.",
                )

                with gr.Row():
                    style_dd = gr.Dropdown(STYLES, value="cinematic", label="Style", scale=2)
                    lora_cb  = gr.Checkbox(label="LoRA", value=LORA_PATH is not None, scale=1)

                gr.HTML('<p class="label" style="margin-top:10px">Quick examples</p>')
                with gr.Row():
                    for label, story, style in [("🕵 Noir","","noir"),("🐉 Fantasy","","fantasy"),("🚀 Sci-Fi","","sci-fi")]:
                        _story = EXAMPLES[["🕵 Noir","🐉 Fantasy","🚀 Sci-Fi"].index(label)][0]
                        _style = EXAMPLES[["🕵 Noir","🐉 Fantasy","🚀 Sci-Fi"].index(label)][1]
                        b = gr.Button(label, size="sm", elem_classes=["secondary"])
                        b.click(fn=lambda s=_story, st=_style: (s, st), outputs=[story_box, style_dd])

                analyse_btn = gr.Button("✦ Analyse Story", elem_classes=["primary"], size="lg")

                gr.HTML("<hr>")
                gr.HTML('<p class="label">Panel Review</p>')
                panel_table = gr.Markdown("_Run analysis first_")

                gr.HTML('<p class="label" style="margin-top:10px">Edit Prompts (optional)</p>')
                editors = [gr.Textbox(label=f"Panel {i}", lines=2, visible=False) for i in range(6)]

                gr.HTML("<hr>")
                gen_btn = gr.Button("⚡ Generate Storyboard", elem_classes=["primary"], size="lg", interactive=False)

                mode_note = gr.Markdown(
                    "_Generation will use **Kaggle GPU API** ✓_" if is_api_mode()
                    else "_⚠ No API URL set. Generation runs locally (slow). Set `CINEMORPH_API_URL` to use Kaggle GPU._"
                )

            # ── RIGHT: Log + Results ──────────────────────────────────────────
            with gr.Column(scale=5, min_width=400):

                gr.HTML('<p class="label">Agent Pipeline Log</p>')
                log_box = gr.Textbox(
                    value="Waiting...", lines=10,
                    show_label=False, interactive=False, elem_id="log-box",
                )

                gr.HTML('<p class="label" style="margin-top:14px">Storyboard Panels</p>')
                gallery = gr.Gallery(
                    show_label=False, columns=3, rows=2,
                    height=360, object_fit="cover",
                )

                gr.HTML('<p class="label" style="margin-top:14px">Full Storyboard Grid</p>')
                grid_img = gr.Image(show_label=False, visible=False)

                gr.HTML('<p class="label" style="margin-top:14px">Continuity Report</p>')
                continuity_md = gr.Markdown("_Generate to see report_")

                dl_btn = gr.DownloadButton("⬇ Download Grid", visible=False, elem_classes=["secondary"])

        # ── Handlers ──────────────────────────────────────────────────────────

        def on_analyse(story, style):
            if not story.strip():
                return ("Please enter a story.", *[gr.update(visible=False)]*6, "_No panels_", gr.update(interactive=False), None)

            state = runner.run_pre_generation(story, style)

            editor_ups = []
            for i in range(6):
                if i < len(state.panels):
                    p = state.panels[i]
                    editor_ups.append(gr.update(value=p["prompt"], visible=True, label=f"Panel {i} [{p['shot_type']}]"))
                else:
                    editor_ups.append(gr.update(visible=False))

            return (
                runner.get_logs(),
                *editor_ups,
                fmt_panel_table(state.panels),
                gr.update(interactive=True),
                state.to_dict(),
            )

        def on_generate(state_dict, style, use_lora, *editor_vals):
            if not state_dict:
                yield ("Run analysis first.", [], gr.update(visible=False), "_No report_", gr.update(visible=False))
                return

            state = CineMorphState.from_dict(state_dict)

            # Collect edits
            user_edits = {}
            for i, val in enumerate(editor_vals):
                if i < len(state.panels) and val and val != state.panels[i]["prompt"]:
                    user_edits[i] = val

            runner.log(f"▶ Generation starting ({'API' if is_api_mode() else 'local'} mode)...")

            yield (runner.get_logs(), [], gr.update(visible=False), "_Generating..._", gr.update(visible=False))

            try:
                gen_result = generate(state, user_edits)
            except Exception as e:
                runner.log(f"✗ Generation failed: {e}")
                yield (runner.get_logs(), [], gr.update(visible=False), f"**Error:** {e}", gr.update(visible=False))
                return

            runner.log(f"✓ Generated in {gen_result.get('elapsed_s', '?')}s")

            # Update state with paths
            state.generated_panel_paths = gen_result["panel_paths"]
            state.storyboard_grid_path  = gen_result["grid_path"]

            # Continuity check
            runner.log("▶ Continuity Checker Agent")
            state = continuity_checker_agent(state)
            for log in state.agent_logs[-4:]:
                runner.log(f"  {log}")

            # Load images for gallery
            gallery_imgs = []
            for idx in sorted(gen_result["panel_paths"].keys()):
                path = gen_result["panel_paths"][idx]
                try:
                    img = Image.open(path)
                    shot = state.panels[idx]["shot_type"] if idx < len(state.panels) else ""
                    gallery_imgs.append((img, f"Panel {idx} — {shot}"))
                except Exception:
                    pass

            grid_update = gr.update(visible=False)
            dl_update   = gr.update(visible=False)
            grid_path   = gen_result.get("grid_path")
            if grid_path and Path(grid_path).exists():
                grid_update = gr.update(value=Image.open(grid_path), visible=True)
                dl_update   = gr.update(value=grid_path, visible=True)

            yield (
                runner.get_logs(),
                gallery_imgs,
                grid_update,
                fmt_continuity(state.continuity_report),
                dl_update,
            )

        # Wire up
        analyse_btn.click(
            fn=on_analyse,
            inputs=[story_box, style_dd],
            outputs=[log_box, *editors, panel_table, gen_btn, state_store],
        )
        gen_btn.click(
            fn=on_generate,
            inputs=[state_store, style_dd, lora_cb, *editors],
            outputs=[log_box, gallery, grid_img, continuity_md, dl_btn],
        )

    return demo

if __name__ == "__main__":
    health = check_api_health()
    logger.info(f"Mode: {health}")
    demo = build()
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False, show_error=True)