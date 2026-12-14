"""LOC3D artifact directories and input roots."""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_NAME = "LOC3D"
WORK_ROOT_ENV = "LOC3D_WORK_ROOT"
ARTIFACT_ROOT_ENV = "LOC3D_ARTIFACT_ROOT"


def project_name() -> str:
    return DEFAULT_NAME


def project_slug() -> str:
    return DEFAULT_NAME.lower()


def work_root() -> Path:
    return Path(os.path.expandvars(os.path.expanduser(
        os.environ.get(WORK_ROOT_ENV, str(Path.cwd() / "data"))
    ))).resolve()


def artifact_root() -> Path:
    configured = os.environ.get(ARTIFACT_ROOT_ENV)
    if configured:
        return Path(os.path.expandvars(os.path.expanduser(configured))).resolve()
    return work_root() / project_slug()


def data_root(name: str) -> Path:
    env_name = f"LOC3D_{str(name).upper()}_ROOT"
    configured = os.environ.get(env_name)
    if configured:
        return Path(os.path.expandvars(os.path.expanduser(configured))).resolve()
    defaults = {
        "structured3d": work_root() / "structured3d_raw",
        "scannet": work_root() / "scannet_raw",
        "scannetpp": work_root() / "scannetpp_data",
        "litept": work_root() / "LitePT",
    }
    try:
        return defaults[str(name).lower()].resolve()
    except KeyError as exc:
        raise ValueError(f"Unknown data root {name!r}") from exc


def identity_record() -> dict[str, str]:
    return {
        "project_name": project_name(),
        "project_slug": project_slug(),
        "artifact_root": str(artifact_root()),
    }


__all__ = [
    "DEFAULT_NAME",
    "artifact_root",
    "data_root",
    "identity_record",
    "project_name",
    "project_slug",
    "work_root",
]
