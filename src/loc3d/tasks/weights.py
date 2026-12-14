"""Tensor-only weights for task evaluation and backbone initialization."""

from pathlib import Path


def read_weights(path: str | Path, task: str):
    """Read an exported model. Training checkpoints use a separate resume path."""
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as archive:
        metadata = archive.metadata() or {}
        if metadata.get("task", "encoder") != task:
            raise ValueError(f"Expected {task} weights, got {metadata.get('task', 'encoder')}")
        if task != "encoder" and int(metadata.get("epoch", 0)) < 1:
            raise ValueError("A task export must record its completed epoch count")
        state = {name: archive.get_tensor(name) for name in archive.keys()}
    return state, metadata


def load_weights(model, state):
    """Reject missing, extra, wrongly typed or corrupted tensors before any copy."""
    import torch

    expected = model.state_dict()
    if expected.keys() != state.keys():
        raise ValueError(f"Model keys differ: {sorted(expected.keys() ^ state.keys())[:5]}")
    for name, tensor in state.items():
        target = expected[name]
        if tensor.shape != target.shape or tensor.dtype != target.dtype:
            raise ValueError(f"Shape or dtype mismatch for {name}")
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise ValueError(f"Non-finite values in {name}")
    model.load_state_dict(state, strict=True)
