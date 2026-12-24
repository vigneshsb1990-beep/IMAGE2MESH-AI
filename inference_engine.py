"""TripoSR single-image mesh reconstruction."""
from functools import lru_cache
from PIL import Image


@lru_cache(maxsize=1)
def _load_model():
    import torch
    from tsr.system import TSR

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Deploy this app as an eligible Hugging Face ZeroGPU Space."
        )
    model = TSR.from_pretrained(
        "stabilityai/TripoSR",
        config_name="config.yaml",
        weight_name="model.ckpt",
    )
    model.renderer.set_chunk_size(8192)
    model.to("cuda")
    model.eval()
    return model


def _prepare_image(image: Image.Image, foreground_ratio: float) -> Image.Image:
    image = image.convert("RGBA")
    try:
        from rembg import remove
        image = remove(image)
    except Exception:
        pass

    bbox = image.getchannel("A").getbbox()
    if bbox:
        image = image.crop(bbox)

    side = 512
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    target = max(64, min(side, int(side * foreground_ratio)))
    image.thumbnail((target, target), Image.Resampling.LANCZOS)
    canvas.alpha_composite(image, ((side - image.width) // 2, (side - image.height) // 2))
    return canvas.convert("RGB")


def generate_mesh(image: Image.Image, foreground_ratio: float = 0.85,
                  resolution: int = 256):
    if not isinstance(image, Image.Image):
        raise TypeError("Expected a PIL image.")
    model = _load_model()
    prepared = _prepare_image(image, foreground_ratio)
    import torch

    with torch.inference_mode():
        scene_codes = model([prepared], device="cuda")
        meshes = model.extract_mesh(scene_codes, resolution=int(resolution))

    if not meshes:
        raise RuntimeError("TripoSR did not return a mesh.")
    mesh = meshes[0]
    if mesh.vertices is None or len(mesh.vertices) == 0:
        raise RuntimeError("The generated mesh contains no vertices.")
    return mesh
