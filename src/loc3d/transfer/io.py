"""Small file helpers shared by the transfer experiments."""

import fcntl
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def require(condition, message):
    if not condition:
        raise ValueError(message)


@contextmanager
def writer(path):
    path.mkdir(parents=True, exist_ok=True)
    with (path / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def check_recipe(folder, recipe):
    path = folder / "recipe.json"
    if path.is_file():
        require(read(path) == recipe, "Incompatible inputs or code. Use a new output directory.")
    else:
        save(path, recipe)


def checked_npz(path, digest):
    import io

    import numpy as np

    raw = Path(path).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == digest, f"Changed prepared file {path}")
    with np.load(io.BytesIO(raw), allow_pickle=False) as a:
        return dict(a)
