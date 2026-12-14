"""LOC3D: contrastive 3D pretraining from 2D object and part masks."""

from .identity import artifact_root, project_name, project_slug

__version__ = "1.0.0"

__all__ = ["__version__", "artifact_root", "project_name", "project_slug"]

from .inference.api import Session, encode, room, room_clicks, save_result, cosine, project
from .inference.scene import Scene, load_scene
from .registry import download, catalog, for_mode

__all__ += ["Session", "encode", "room", "room_clicks", "save_result", "cosine",
            "project", "Scene", "load_scene", "download", "catalog", "for_mode"]
