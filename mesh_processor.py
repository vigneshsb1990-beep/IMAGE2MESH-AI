"""GLB validation helpers."""
from pathlib import Path
import trimesh


def mesh_report(mesh, output_path=None):
    result = {
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "watertight": bool(getattr(mesh, "is_watertight", False)),
        "bounds": mesh.bounds.tolist() if hasattr(mesh.bounds, "tolist") else None,
    }
    if output_path is not None:
        path = Path(output_path)
        result["file_size_bytes"] = path.stat().st_size if path.exists() else 0
    return result


def export_glb(mesh, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(output_path), file_type="glb")
    if not output_path.is_file() or output_path.stat().st_size < 100:
        raise RuntimeError("GLB export failed or produced an empty file.")
    # Re-open the exported asset to verify that it is a readable GLB.
    loaded = trimesh.load(str(output_path), force="scene")
    if loaded is None:
        raise RuntimeError("Exported GLB could not be reopened.")
    return output_path
