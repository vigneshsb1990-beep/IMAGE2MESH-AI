import json
import os
import tempfile
import traceback
from pathlib import Path

import gradio as gr
import spaces

from inference_engine import generate_mesh
from mesh_processor import export_glb, mesh_report

OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "/tmp/image2mesh_outputs"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def backend_status():
    try:
        import torch
        return {
            "status": "ready",
            "cuda_available": torch.cuda.is_available(),
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "note": "GPU inference requires an eligible Hugging Face ZeroGPU Space."
        }
    except Exception as exc:
        return {"status": "error", "message": str(exc)}


@spaces.GPU(duration=120)
def generate(image, foreground_ratio, resolution):
    if image is None:
        raise gr.Error("Upload a reference image first.")
    try:
        mesh = generate_mesh(
            image,
            foreground_ratio=float(foreground_ratio),
            resolution=int(resolution),
        )
        output_path = OUTPUT_DIR / f"image2mesh_{next(tempfile._get_candidate_names())}.glb"
        export_glb(mesh, output_path)
        report = mesh_report(mesh)
        return str(output_path), str(output_path), json.dumps(report, indent=2), "3D mesh generated."
    except Exception as exc:
        traceback.print_exc()
        raise gr.Error(f"3D generation failed: {exc}") from exc


with gr.Blocks(title="IMAGE2MESH AI") as demo:
    gr.Markdown("# IMAGE2MESH AI\nUpload one image and generate a downloadable 3D GLB mesh.")
    with gr.Row():
        with gr.Column():
            source = gr.Image(type="pil", label="Reference image")
            ratio = gr.Slider(0.5, 0.95, value=0.85, step=0.05, label="Foreground ratio")
            resolution = gr.Slider(128, 512, value=256, step=32, label="Mesh resolution")
            run = gr.Button("Generate 3D mesh", variant="primary")
            status_button = gr.Button("Check backend")
            status = gr.JSON(label="Backend status")
        with gr.Column():
            preview = gr.Model3D(label="3D preview")
            download = gr.File(label="Download GLB")
            report = gr.Code(label="Mesh report", language="json")
            message = gr.Textbox(label="Result", interactive=False)
    run.click(generate, inputs=[source, ratio, resolution],
              outputs=[preview, download, report, message])
    status_button.click(backend_status, outputs=status)

demo.queue(max_size=8).launch(server_name="0.0.0.0", server_port=7860)
