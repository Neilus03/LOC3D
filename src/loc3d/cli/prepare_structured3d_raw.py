"""Read and index RGB-D views for the geometry-only Structured3D pass."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from loc3d.source.common.types import FrameRecord
from loc3d.source.datasets.structured3d.reader import Structured3DReader, focal_lengths
from loc3d.training.contracts import frame_split_all_available


@dataclass(frozen=True)
class _ArchiveFrame:
    room: str
    frame: str
    record: FrameRecord


class Structured3DArchiveAdapter:
    """Collect the valid cameras in the original supervision order."""

    def __init__(self, *, scene_id: str, reader: Structured3DReader) -> None:
        self.scene_id = scene_id
        self.reader = reader
        self._frames: list[_ArchiveFrame] | None = None
        self._by_id: dict[str, _ArchiveFrame] = {}

    def _base(self, value: _ArchiveFrame) -> str:
        return (
            f"Structured3D/{self.scene_id}/2D_rendering/{value.room}/"
            f"perspective/full/{value.frame}"
        )

    def list_frames(self) -> list[FrameRecord]:
        if self._frames is None:
            root = f"Structured3D/{self.scene_id}/2D_rendering"
            rows: list[_ArchiveFrame] = []
            for room in sorted(self.reader.listdir(root)):
                base = f"{root}/{room}/perspective/full"
                try:
                    frames = sorted(self.reader.listdir(base), key=lambda value: int(value))
                except ValueError:
                    frames = sorted(self.reader.listdir(base))
                for frame in frames:
                    prefix = f"{base}/{frame}"
                    required = (
                        f"{prefix}/rgb_rawlight.png",
                        f"{prefix}/depth.png",
                        f"{prefix}/camera_pose.txt",
                    )
                    if not all(path in self.reader.names_mapper for path in required):
                        continue
                    frame_id = f"{room}:{frame}"
                    record = FrameRecord(
                        frame_id=frame_id,
                        rgb_path=Path(f"archive://{prefix}/rgb_rawlight.png"),
                        depth_path=Path(f"archive://{prefix}/depth.png"),
                        pose_path=Path(f"archive://{prefix}/camera_pose.txt"),
                        intrinsics_path=Path(f"archive://{prefix}/camera_pose.txt"),
                    )
                    row = _ArchiveFrame(room=room, frame=frame, record=record)
                    rows.append(row)
                    self._by_id[frame_id] = row
            if not rows:
                raise RuntimeError(f"{self.scene_id}: no complete archive frames")
            self._frames = rows
        return [row.record for row in self._frames]

    def _frame(self, record: FrameRecord) -> _ArchiveFrame:
        if not self._by_id:
            self.list_frames()
        return self._by_id[record.frame_id]

    def _camera(self, record: FrameRecord) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        value = self._frame(record)
        cam_r, cam_t, cam_f = self.reader.read_camera(
            f"{self._base(value)}/camera_pose.txt"
        )
        if cam_f is None or np.asarray(cam_f).shape != (2,):
            raise ValueError(f"{self.scene_id}/{record.frame_id}: missing camera FOV")
        depth = self.reader.read_depth(f"{self._base(value)}/depth.png")
        height, width = depth.shape
        intrinsic = np.eye(3, dtype=np.float32)
        intrinsic[0, 2], intrinsic[1, 2] = width / 2.0, height / 2.0
        intrinsic[0, 0], intrinsic[1, 1] = focal_lengths(height, width, cam_f)
        pose = np.eye(4, dtype=np.float32)
        camera_axis_conversion = np.array(
            [[0, 0, 1], [0, -1, 0], [1, 0, 0]], dtype=np.float32
        )
        pose[:3, :3] = cam_r @ camera_axis_conversion.T
        pose[:3, 3] = cam_t
        return pose, intrinsic, depth

    def load_rgb(self, record: FrameRecord) -> np.ndarray:
        return np.ascontiguousarray(
            self.reader.read_color(f"{self._base(self._frame(record))}/rgb_rawlight.png")
        )

    def load_depth_m(self, record: FrameRecord) -> np.ndarray:
        return self._camera(record)[2].astype(np.float32) / 1000.0

    def load_pose_c2w(self, record: FrameRecord) -> np.ndarray:
        return self._camera(record)[0]

    def load_intrinsics(self, record: FrameRecord) -> np.ndarray:
        return self._camera(record)[1]


def _select_all_complete_valid_pose_frames(
    adapter: Structured3DArchiveAdapter,
) -> tuple[list[FrameRecord], list[dict[str, str]], list[str], list[str]]:
    candidates = adapter.list_frames()
    selected: list[FrameRecord] = []
    invalid: list[dict[str, str]] = []
    for frame in candidates:
        try:
            adapter.load_pose_c2w(frame)
            adapter.load_intrinsics(frame)
        except Exception as exc:
            invalid.append({"frame_id": frame.frame_id, "reason": repr(exc)})
        else:
            selected.append(frame)
    if not selected:
        raise RuntimeError(f"{adapter.scene_id}: no archive frame has valid calibration")
    train, heldout = frame_split_all_available(
        [frame.frame_id for frame in selected]
    )
    return selected, invalid, train, heldout
