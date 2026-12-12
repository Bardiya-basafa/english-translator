"""Gradio demo.

Run from the repository root:
    python -m app.app --model_dir export            # local export
    python -m app.app --hub <hf-username>/en-fa-compact-mt
    python -m app.app --model_dir export --share    # public link (Colab)
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gradio as gr  # noqa: E402

from src.translator import Translator, detect_lang  # noqa: E402

DIRECTIONS = ["Auto-detect", "English → Persian", "Persian → English"]
EXAMPLES = [
    ["Where is the nearest hospital?", "Auto-detect", 4],
    ["How much does a ticket to Isfahan cost?", "English → Persian", 4],
    ["I don't eat meat. Is there a vegetarian dish?", "English → Persian", 4],
    ["ببخشید، ایستگاه مترو کجاست؟", "Persian → English", 4],
    ["من حساسیت به بادام‌زمینی دارم.", "Auto-detect", 4],
]


def build_demo(translator: Translator) -> gr.Blocks:
    def run(text: str, direction: str, beam: float):
        if not text or not text.strip():
            return "", ""
        if direction == "English → Persian":
            src, tgt = "en", "fa"
        elif direction == "Persian → English":
            src, tgt = "fa", "en"
        else:
            src = detect_lang(text)
            tgt = "en" if src == "fa" else "fa"
        start = time.perf_counter()
        out = translator.translate_text(text, src, tgt, beam_size=int(beam))
        ms = (time.perf_counter() - start) * 1000.0
        return out, f"{src} → {tgt} · beam {int(beam)} · {ms:.0f} ms on CPU"

    with gr.Blocks(title="Offline English ↔ Persian Translator") as demo:
        gr.Markdown(
            "# Offline English ↔ Persian Translator\n"
            "A ~52M-parameter Transformer trained from scratch, running locally on CPU. "
            "No text leaves this machine."
        )
        with gr.Row():
            with gr.Column():
                source = gr.Textbox(label="Text", lines=6, placeholder="Type English or Persian…")
                direction = gr.Radio(DIRECTIONS, value="Auto-detect", label="Direction")
                beam = gr.Slider(1, 8, value=4, step=1, label="Beam size (1 = greedy, fastest)")
                button = gr.Button("Translate", variant="primary")
            with gr.Column():
                output = gr.Textbox(label="Translation", lines=6)
                info = gr.Markdown()
        button.click(run, inputs=[source, direction, beam], outputs=[output, info])
        source.submit(run, inputs=[source, direction, beam], outputs=[output, info])
        gr.Examples(EXAMPLES, inputs=[source, direction, beam])
    return demo


def main() -> None:
    ap = argparse.ArgumentParser(description="Gradio demo for the translator.")
    ap.add_argument("--model_dir", default=os.environ.get("MODEL_DIR", ""))
    ap.add_argument("--hub", default=os.environ.get("HF_REPO", ""))
    ap.add_argument("--float32", action="store_true", help="use model.pt instead of the INT8 model")
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()

    quantized = not args.float32
    if args.model_dir:
        translator = Translator.from_dir(args.model_dir, "cpu", quantized=quantized)
    elif args.hub:
        translator = Translator.from_hub(args.hub, "cpu", quantized=quantized)
    else:
        ap.error("give --model_dir or --hub")
    build_demo(translator).launch(server_name="0.0.0.0", server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
