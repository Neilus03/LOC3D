"""Read enc0 through enc4 along LitePT's native pooling paths."""

from __future__ import annotations

from contextlib import contextmanager

import torch

WIDTHS = (36, 72, 144, 252, 504)


@contextmanager
def capture(model):
    """Copy the encoder features before decoder unpooling mutates the Point objects."""
    stages = {}

    def hook(i):
        def save(_, inputs, out):
            if out.feat.shape[1] != WIDTHS[i]:
                raise ValueError(f"Unexpected LitePT encoder width at stage {i}")
            stages[i] = (
                out.feat.detach().clone(),
                out.pooling_inverse.detach().long().clone() if i else None,
            )

        return save

    modules = list(model.model.enc.children())
    if len(modules) != len(WIDTHS):
        raise ValueError("Expected five LitePT encoder stages")
    handles = [module.register_forward_hook(hook(i)) for i, module in enumerate(modules)]
    try:
        yield stages
    finally:
        for handle in handles:
            handle.remove()


def gather(stages, index):
    """Expand by original vertex multiplicity and bound the temporary gather size."""
    result = torch.empty((len(index), sum(WIDTHS)), dtype=torch.float32, device=index.device)
    offset = 0
    for i, width in enumerate(WIDTHS):
        features, parent = stages[i]
        if i:
            index = parent[index]
        for start in range(0, len(index), 32768):
            chunk = slice(start, start + 32768)
            result[chunk, offset : offset + width] = features[index[chunk]]
        offset += width
    if not torch.isfinite(result).all():
        raise ValueError("Non-finite encoder features")
    return result
