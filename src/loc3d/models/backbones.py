"""Explicit backbone selection shared by task models and feature probes."""
from __future__ import annotations

from loc3d.training.concerto_contract import (
    DIRECT_INPUT_PROJECTION, NATIVE_STAGE_RECIPE,
)


TASK_COMPARISONS = {"sonata": 992, "concerto": 992, "utonia": 972, "segment3d": 96, "mosaic3d": 768}
POOLED_FINAL_RECIPE = "mean_pooled_final_features"


def backbone_name(config):
    model = config.get("model", {})
    name = model.get("backbone_name", model.get("litept_variant", "litept_s_star"))
    if name == "concerto_small":
        return "concerto"
    if name == "sonata_small":
        return "sonata"
    if name != "litept_s_star" and name not in TASK_COMPARISONS:
        raise ValueError(f"Unsupported backbone: {name}")
    return name


def ptv3_recipe(config):
    name = backbone_name(config)
    return config[name].get("feature_recipe", "native_encoder_memory_with_all_five_finest_concat")


def ptv3_direct_inputs(config):
    return config[backbone_name(config)].get("input_projection", DIRECT_INPUT_PROJECTION) == DIRECT_INPUT_PROJECTION


def build_ptv3_backbone(config, *, frozen, grid_size):
    name = backbone_name(config)
    settings = config[name]
    if name == "sonata":
        from loc3d.models.sonata_wrapper import SonataBackbone
        constructor = SonataBackbone
    elif name == "utonia":
        from loc3d.models.utonia_wrapper import UtoniaBackbone
        constructor = UtoniaBackbone
        if not ptv3_direct_inputs(config):
            raise ValueError("Utonia requires native decoder inputs")
    elif name == "concerto":
        from loc3d.models.concerto_wrapper import ConcertoBackbone
        constructor = ConcertoBackbone
    else:
        raise ValueError("Expected a supported PTv3 encoder")
    return constructor(
        source_root=settings["source_root"], checkpoint=settings["checkpoint"],
        frozen=frozen, grid_size=grid_size, feature_recipe=ptv3_recipe(config),
        activation_checkpointing=settings.get("activation_checkpointing", False),
    )


def build_comparison_backbone(config, *, frozen, grid_size):
    name = backbone_name(config)
    if name in ("segment3d", "mosaic3d"):
        from loc3d.models.sparse_comparison import SparseEncoder
        if not ptv3_direct_inputs(config) or ptv3_recipe(config) != POOLED_FINAL_RECIPE:
            raise ValueError("Sparse encoders use direct projections of pooled final features")
        return SparseEncoder(name, config[name], frozen=frozen, grid_size=grid_size)
    return build_ptv3_backbone(config, frozen=frozen, grid_size=grid_size)


def comparison_config(config, name):
    """Use the matched input projections with the common task schedule."""
    width = TASK_COMPARISONS[name]
    if name == "mosaic3d" and config["task"] != "mask3d":
        raise ValueError("Mosaic3D downstream evaluation uses frozen Mask3D")
    recipe = POOLED_FINAL_RECIPE if name in ("segment3d", "mosaic3d") else NATIVE_STAGE_RECIPE
    config["model"]["backbone_name"] = name
    prefix = "LOC3D_" + name.upper()
    config[name] = dict(source_root="${" + prefix + "_ROOT}", checkpoint="${" + prefix + "_CHECKPOINT}",
                        adapter_seed=42, feature_recipe=recipe,
                        input_projection=DIRECT_INPUT_PROJECTION, activation_checkpointing=False)
    if config["task"] == "agile3d":
        config["model"]["feature_dim"] = width
        config["encoder_initialization"] = dict(kind=name, checkpoint=None)
    else:
        config["initialization"].update(backbone_source=name, backbone_checkpoint=None)
