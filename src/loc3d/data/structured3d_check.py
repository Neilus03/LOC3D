"""Compare prepared Structured3D supervision with the published training recipe."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from loc3d.runtime.config import preset
from loc3d.runtime.records import file_sha256, write_json


def reference_splits(reference):
    names = {}
    for name, expected in reference["splits"].items():
        path = preset(f"splits/structured3d_{name}.txt")
        rows = path.read_text().splitlines()
        if (file_sha256(path) != expected["sha256"] or
                len(rows) != expected["count"] or len(set(rows)) != len(rows)):
            raise ValueError(f"Structured3D {name} split differs from the published version")
        names[name] = rows
    train, val = set(names["train"]), set(names["val"])
    if train & val or train | val != set(names["all"]) or not set(names["fixed_eval"]) <= val:
        raise ValueError("Structured3D split membership is inconsistent")
    return names


def verify(dataset, audit, fixed):
    reference = json.loads(preset("datasets/structured3d.json").read_text())
    splits = reference_splits(reference)
    training = set(splits["train"])
    train_rows = [row for row in dataset["scenes"] if row["scene_id"] in training]
    manifests = {row["scene_id"]: row["manifest_sha256"] for row in dataset["scenes"]}
    totals = {
        "point_count": sum(row["point_count"] for row in dataset["scenes"]),
        "physical_frames": sum(row["physical_frames"] for row in dataset["scenes"]),
        "train_supervision_frames": sum(row["train_frames"] for row in train_rows),
        "train_proposals": sum(row["trainable_proposals"] for row in train_rows),
    }
    checks = {
        "ordered_scenes": [row["scene_id"] for row in dataset["scenes"]] == splits["all"],
        "cached_hashes": dataset.get("complete") and dataset.get("cache_hashes_verified"),
        "teacher": (all(row["teacher"]["official_repository_commit"] == reference["teacher_commit"]
                        for row in dataset["scenes"])
                    and dataset["teacher_checkpoint_sha256"] == reference["teacher_sha256"]
                    and all(dataset["automatic_mask_generator"].get(k) == v
                            for k, v in reference["teacher_settings"].items())),
        "data_identity": (audit.get("passed") and audit.get("artifact_hashes_verified")
                          and audit["source_cells"] == ["2d/sam2"]
                          and {row["scene_id"]: row["manifest_sha256"] for row in audit["scenes"]} == manifests),
        "ordered_training_split": audit["splits"]["optimization"]["sha256"] == reference["splits"]["train"]["sha256"],
        "ordered_validation_split": audit["splits"]["validation"]["sha256"] == reference["splits"]["val"]["sha256"],
        "fixed_panel": [row["scene_id"] for row in fixed["scenes"]] == splits["fixed_eval"],
        "fixed_policy": (fixed["seed"] == reference["seed"] and fixed["allow_shared_proposal_negatives"] is True
                         and fixed["sam2_maximum_raw_points"] == reference["fixed_eval_point_limit"]
                         and fixed.get("grid_size", 0.02) == reference["grid_size"]
                         and fixed["sampling_profile"] == "pf_hnm_512_v1"
                         and fixed["source_cells"] == ["2d/sam2"]),
        "fixed_sources": all(row["source_manifest_sha256"] == manifests.get(row["scene_id"])
                             for row in fixed["scenes"]),
        **{k: count == reference[k] for k, count in totals.items()},
    }
    return {"schema": "loc3d_structured3d_check/v1", "passed": all(checks.values()),
            "checks": checks, **totals, "fixed_eval_scenes": len(fixed["scenes"])}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Output of sam2-seal")
    parser.add_argument("--audit", type=Path, required=True, help="Output of seal")
    parser.add_argument("--fixed-eval", type=Path, required=True, help="Directory from fixed-eval")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    inputs = {"dataset": args.dataset, "audit": args.audit, "fixed": args.fixed_eval / "manifest.json"}
    report = verify(**{k: json.loads(path.read_text()) for k, path in inputs.items()})
    report["sha256"] = {k: file_sha256(path) for k, path in inputs.items()}
    write_json(args.output, report)
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        parser.error("Prepared data differ from the reference. See failed checks in the output JSON.")
