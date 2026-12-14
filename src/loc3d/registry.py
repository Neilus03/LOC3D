"""Single source of truth for the three public downloads."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import urllib.request
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Literal

from .runtime.records import file_sha256


@dataclass(frozen=True)
class Model:
    id: str
    title: str
    task: Literal["encoder", "mask3d", "agile3d"]
    mode: Literal["features", "instances", "interactive"]
    architecture: str
    training: str
    epoch: int
    config: str
    input: str
    grid_m: float
    normalization: str
    sha256: str
    bytes: int
    tensors: int
    url: str
    license: str
    reference: dict
    headline: str

    @property
    def filename(self) -> str:
        return f"{self.id}.safetensors"


def catalog() -> dict[str, Model]:
    records = json.loads(files("loc3d.resources").joinpath("models.json").read_text())
    models = {item["id"]: Model(**item) for item in records}
    if len(models) != 3 or len({m.task for m in models.values()}) != 3:
        raise ValueError("Incomplete LOC3D registry")
    return models


def for_mode(mode: str) -> Model:
    for model in catalog().values():
        if model.mode == mode:
            return model
    raise ValueError(f"Unknown mode {mode!r}")


def cache_dir() -> Path:
    default = Path(os.getenv("XDG_CACHE_HOME", "~/.cache")) / "loc3d" / "weights"
    return Path(os.getenv("LOC3D_WEIGHTS_DIR", default)).expanduser().resolve()


def verify(path: Path, model: Model) -> Path:
    if path.stat().st_size != model.bytes or file_sha256(path) != model.sha256:
        raise ValueError(f"{path} failed size or SHA-256 verification for {model.id}. "
                         "Move the file aside and repeat the download.")
    return path


def download(model_id: str, *, directory: str | Path | None = None,
             offline: bool = False, source: str | None = None) -> Path:
    """Fetch one verified file atomically. An explicit source must match the registry."""
    try:
        model = catalog()[model_id]
    except KeyError as exc:
        raise ValueError(f"Unknown model {model_id!r}. Use loc3d models.") from exc
    directory = Path(directory).expanduser().resolve() if directory else cache_dir()
    path = directory / model.filename
    if path.exists():
        return verify(path, model)
    if offline or os.getenv("LOC3D_OFFLINE") == "1":
        raise FileNotFoundError(f"Offline mode requires {path}")
    source = source or model.url
    if not source:
        raise FileNotFoundError(f"Place {model.filename} in {directory} or supply --source URL.")
    if '://' not in source:
        source = Path(source).expanduser().resolve().as_uri()
    directory.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            digest = hashlib.sha256()
            with urllib.request.urlopen(source, timeout=90) as response:
                while block := response.read(1024 * 1024):
                    if stream.tell() + len(block) > model.bytes:
                        raise ValueError("Download exceeds expected size")
                    stream.write(block)
                    digest.update(block)
            if stream.tell() != model.bytes or digest.hexdigest() != model.sha256:
                raise ValueError(f"Downloaded data failed size or SHA-256 verification for {model.id}")
            stream.flush()
            os.fsync(stream.fileno())
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return path
