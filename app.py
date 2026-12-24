"""IMAGE2MESH AI — Gradio + TripoSR Space."""
# Import spaces before torch/any CUDA-aware libraries.
import spaces

import json
import os
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import gradio as gr
import numpy as np
import torch
import rembg
from PIL import Image

# TripoSR is a source repository (not a normal pip package). Fetch its source
# into the Space container, then import its tsr package.
TRIPOSR_DIR = Path(os.getenv("TRIPOSR_DIR", "/tmp/TripoSR"))
if not (TRIPOSR_DIR / "tsr" / "system.py").exists():
    subprocess.run(
        ["git", "clone", "--depth", "1",
         "https://github.com/VAST-AI-Research/TripoSR.git", str(TRIPOSR_DIR)],
        check=True,
        timeout=300,
    )
sys.path.insert(0, str(TRIPOSR_DIR))

from tsr.system import TSR
from tsr.utils import remove_background, resize_foreground, to_gradio_3d_orientation

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL = TSR.from_pretrained(
    "stabilityai/TripoSR",
    config_name="config.yaml",
    weight_name="model.ckpt",
)
MODEL.renderer.set_chunk_size(8192)
MODEL.to(DEVICE)
REMBG_SESSION = rembg.new_session()

OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "/tmp/image2mesh_outputs"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def backend_status():
    return {
        "app": "IMAGE2MESH AI",
        "model_loaded": MODEL is not None,
        "runtime_device": DEVICE,
        "triposr_source": str(TRIPOSR_DIR),
        "note": "A successful startup does not replace a real image-to-GLB inference test."
    }


def preprocess_image(image, remove_bg, foreground_ratio):
    if image is None:
        raise gr.Error("Upload a reference image first.")
    image = image.convert("RGBA")
    if remove_bg:
        image = remove_background(image.convert("RGB"), REMBG_SESSION)
        image = resize_foreground(image, float(foreground_ratio))
        arr = np.asarray(image).astype(np.float32) / 255.0
        arr = arr[:, :, :3] * arr[:, :, 3:4] + (1.0 - arr[:, :, 3:4]) * 0.5
        image = Image.fromarray((arr * 255.0).astype(np.uint8))
    elif image.mode == "RGBA":
        arr = np.asarray(image).astype(np.float32) / 255.0
        arr = arr[:, :, :3] * arr[:, :, 3:4] + (1.0 - arr[:, :, 3:4]) * 0.5
        image = Image.fromarray((arr * 255.0).astype(np.uint8))
    return image.convert("RGB")


@spaces.GPU(duration=120)
def generate_3d(image, remove_bg, foreground_ratio, resolution):
    if image is None:
        raise gr.Error("Upload a reference image first.")
    try:
        prepared = preprocess_image(image, remove_bg, foreground_ratio)
        with torch.inference_mode():
            scene_codes = MODEL([prepared], device=DEVICE)
            meshes = MODEL.extract_mesh(
                scene_codes, True, resolution=int(resolution)
            )
        if not meshes or len(meshes[0].vertices) == 0:
            raise RuntimeError("TripoSR returned an empty mesh.")

        mesh = to_gradio_3d_orientation(meshes[0])
        handle = tempfile.NamedTemporaryFile(
            suffix=".glb", prefix="image2mesh_", dir=OUTPUT_DIR, delete=False
        )
        output_path = Path(handle.name)
        handle.close()
        mesh.export(str(output_path), file_type="glb")
        if not output_path.exists() or output_path.stat().st_size < 100:
            raise RuntimeError("GLB export failed or produced an empty file.")

        report = {
            "vertices": int(len(mesh.vertices)),
            "faces": int(len(mesh.faces)),
            "watertight": bool(getattr(mesh, "is_watertight", False)),
            "file_size_bytes": int(output_path.stat().st_size),
            "format": "GLB",
            "vertex_colors": True,
            "rigging": "not included",
            "animation": "not included",
        }
        return str(output_path), str(output_path), json.dumps(report, indent=2), "3D mesh generated."
    except Exception as exc:
        traceback.print_exc()
        raise gr.Error(f"3D generation failed: {exc}") from exc


with gr.Blocks(title="IMAGE2MESH AI") as demo:
    gr.Markdown(
        "# IMAGE2MESH AI\n"
        "Convert one reference image into a downloadable 3D GLB mesh with TripoSR.\n\n"
        "**Note:** This version generates a mesh with vertex colors. "
        "Humanoid rigging and animation are not included."
    )
    with gr.Row():
        with gr.Column():
            source = gr.Image(type="pil", image_mode="RGBA", label="Reference image")
            remove_bg = gr.Checkbox(value=True, label="Remove background")
            ratio = gr.Slider(0.5, 1.0, value=0.85, step=0.05, label="Foreground ratio")
            resolution = gr.Slider(64, 320, value=256, step=32, label="Mesh resolution")
            run = gr.Button("Generate 3D mesh", variant="primary")
            status_button = gr.Button("Check backend")
            status = gr.JSON(label="Backend status")
        with gr.Column():
            preview = gr.Model3D(label="3D preview (GLB)")
            download = gr.File(label="Download GLB")
            report = gr.Code(label="Mesh report", language="json")
            message = gr.Textbox(label="Result", interactive=False)

    run.click(
        fn=generate_3d,
        inputs=[source, remove_bg, ratio, resolution],
        outputs=[preview, download, report, message],
    )
    status_button.click(fn=backend_status, outputs=status)

demo.queue(max_size=4).launch(server_name="0.0.0.0", server_port=7860)
