"""Mesh validation and GLB export helpers."""
from pathlib import Path


def mesh_report(mesh):
    vertices = getattr(mesh, "vertices", [])
    faces = getattr(mesh, "faces", [])
    bounds = getattr(mesh, "bounds", None)
    return {
        "vertices": int(len(vertices)),
        "faces": int(len(faces)),
        "watertight": bool(getattr(mesh, "is_watertight", False)),
        "bounds": bounds.tolist() if hasattr(bounds, "tolist") else None,
    }


def export_glb(mesh, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not hasattr(mesh, "export"):
        raise TypeError("The generated object does not support mesh export.")
    mesh.export(str(output_path), file_type="glb")
    if not output_path.exists() or output_path.stat().st_size < 100:
        raise RuntimeError("GLB export failed or produced an empty file.")
    return output_path
