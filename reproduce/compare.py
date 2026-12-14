"""Show unrounded metric deltas only after checking the model and coverage."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


BASE = Path(__file__).resolve().parent
REFERENCES = json.loads((BASE / "references.json").read_text())["models"]


def compare(record: dict) -> dict:
    digest = record.get("weights_sha256") or record.get("checkpoint_sha256")
    known = {m["sha256"]: (name, m) for name, m in REFERENCES.items()}
    if digest not in known:
        raise ValueError("Weight digest does not identify a released model")
    name, card = known[digest]
    ref = card["metrics"]
    if name == "loc3d-encoder-e150":
        dataset = record["dataset"]
        reference = ref[dataset]
        coverage = ("scenes", "objects", "trials")
        if (not record["full_split"] or record["grid_m"] != .02 or
                any(record[key] != reference[key] for key in coverage)):
            raise ValueError("Expected full 2 cm retrieval coverage")
        reference = {k: v for k, v in reference.items() if k not in coverage}
        observed = {k: record[k] for k in reference}
    else:
        dataset = "scannet"
        if not record["state_unchanged"] or record["epoch"] != card["epoch"]:
            raise ValueError("Expected the final model with unchanged normalization buffers")
        mask = name == "loc3d-mask3d-scannet-e600"
        data = record["data_identity" if mask else "evaluation_data"]
        split = "scannet_val.txt" if mask else "agile3d_val.txt"
        expected = (BASE.parent / "configs/splits" / split).read_text().splitlines()
        if set(data["scenes"]) != set(expected) or len(expected) != card["coverage"]["scenes"]:
            raise ValueError("Expected the complete 312-scene validation split")
        if mask:
            reference = ref
            if record["normalization_policy"] != "train_no_update":
                raise ValueError("Unexpected backbone normalization")
            observed = {key: 100 * record["metrics"]["raw_queries"][key] for key in reference}
        else:
            observed = {}
            for prefix in ("multi", "single"):
                key = prefix + "_object"
                if key not in record:
                    continue
                values = record[key]
                if prefix == "single":
                    if not values["full_benchmark"] or values["objects"] != card["coverage"]["objects"]:
                        raise ValueError("Expected all single-object episodes")
                    values = values["metrics"]
                for budget in (5, 10):
                    score = f"IoU@{budget}"
                    observed[f"{prefix}_{score}"] = 100 * values[score]
            if not observed:
                raise ValueError("No interactive benchmark metrics")
            reference = {k: ref[k] for k in observed}
    if not all(math.isfinite(v) for v in observed.values()):
        raise ValueError("Non-finite benchmark value")
    return {"model": name, "dataset": dataset, "comparison": {
        key: {"value": observed[key], "reference": v, "delta": observed[key] - v}
        for key, v in reference.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps([compare(json.loads(p.read_text())) for p in args.results], indent=2))
