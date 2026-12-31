"""Compare full evaluation reports with a row of the paper, including custom runs."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
SPLITS = HERE.parent / "configs/splits"
COVERAGE = {"scannet": (312, 10357), "s3dis": (68, 2348), "scannetpp": (50, 5303)}
TRANSFER = {"s3dis": (68, 1860, 2330), "scannetpp": (50, 2614, 2661), "kitti360": (3617, 4248, 3572)}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def references():
    rows = {}
    with (HERE / "paper.csv").open(encoding="utf-8", newline="") as f:
        for entry in csv.DictReader(f):
            values = rows.setdefault(entry["row"], {})
            key = entry["metric"]
            require(key not in values, "Duplicate reference")
            values[key] = float(entry["value"])
    return rows


def retrieval(report, cohort, *, clustering=False):
    name = "scannet" if cohort == "scannet200" else cohort
    scenes, objects = COVERAGE[name]
    require(
        report["dataset"] == name and report["full_split"] is True, "Expected a full retrieval split"
    )
    if "probe" in report:
        require(
            report["probe"] in ("retrieval", "objective") and report["inputs"] == scenes,
            "Unexpected probe or scene count",
        )
        metrics = report["metrics"][cohort]
    else:
        require(report["grid_m"] == 0.02 and report["scenes"] == scenes, "Expected 2 cm retrieval")
        metrics = report
    if cohort == "scannet200":
        objects = 7966
    require((metrics["objects"], metrics["trials"]) == (objects, objects * 3), "Missing click trials")
    if clustering:
        # One small ScanNet++ instance contributes to clustering only.
        require(
            metrics["cluster_objects"] == (5304 if name == "scannetpp" else objects),
            "Missing clustering targets",
        )
    return metrics


def downstream(report, task, frozen):
    mask = task == "mask3d"
    expected = set((SPLITS / ("scannet_val.txt" if mask else "agile3d_val.txt")).read_text().split())
    data = report["data_identity" if mask else "evaluation_data"]
    require(set(data["scenes"]) == expected and len(expected) == 312, "Incomplete ScanNet validation")
    require(
        report["state_unchanged"] is True and report["epoch"] == (600 if mask else 1100),
        "Expected a final evaluation with unchanged model state",
    )
    values = report["metrics"]["raw_queries"] if mask else report["multi_object"]
    policy = report["normalization_policy"] if mask else values["backbone_batchnorm_policy"]
    require(policy == ("eval" if frozen else "train_no_update"), "Unexpected BatchNorm policy")
    keys = ("AP", "AP50", "AP25") if mask else ("IoU@5", "IoU@10")
    return {k: 100 * values[k] for k in keys}


def budget(report):
    training = report["training_data"]
    if "sparse" in training:
        return str(training["sparse"]["budget"]) + "pts"
    scenes = set(training["scenes"]) - set(report["evaluation_data"]["scenes"])
    order = (SPLITS / "scannet_limited_seed42.txt").read_text().split()
    for pct in (1, 5, 10, 20):
        if scenes == set(order[: 12 * pct]):
            return f"{pct}pct"
    raise ValueError("Expected one of the four seed-42 training splits")


def projection(reports):
    result, agile = {}, {}
    for report in reports:
        if "dataset" in report:
            name = report["dataset"]
            result[name] = retrieval(report, name)["rAP@5"]
        elif "multi_object" in report:
            agile[budget(report)] = downstream(report, "agile3d", True)["IoU@5"]
        else:
            result["mask3d"] = downstream(report, "mask3d", True)["AP"]
    require(
        len(reports) == 12
        and set(result) == set(COVERAGE) | {"mask3d"}
        and set(agile) == {"1pct", "5pct", "10pct", "20pct", "20pts", "50pts", "100pts", "200pts"},
        "Table 6 needs three retrieval reports, eight distinct AGILE3D budgets and one Mask3D evaluation",
    )
    return dict(result, agile3d=mean(agile.values()))


def transfer(row, report):
    table = row[0]
    dataset = "kitti360" if table == "14" else row[1]
    task = "agile3d" if table == "12" else row[-1]
    mode = row[3] if table == "4" else "frozen"
    recipe = report["recipe"]
    require(
        recipe.get("smoke") is False
        and (recipe["dataset"], recipe["task"], recipe["mode"]) == (dataset, task, mode),
        "Wrong transfer protocol or smoke run",
    )
    source = table == "12"
    epochs = (600 if task == "mask3d" else 1100) * (2 if dataset == "s3dis" else 1)
    require(
        (recipe.get("source") == "scannet") == source and recipe["epochs"] == (0 if source else epochs),
        "Check the head initialization and schedule",
    )
    if source:
        model = row[2]
        require(recipe.get("comparison", "loc3d") == model, "Wrong Table 12 model")
        expected = "dense" if dataset == "s3dis" else "blocked_4096"
        count = recipe.get("dense_episodes", 0)
        if count:
            require(
                dataset == "scannetpp" and count == {"loc3d": 1914, "segment3d": 1882}.get(model),
                "Wrong Table 12 dense episode count",
            )
            expected = "dense_then_blocked_4096"
        require(
            recipe.get("click_distance") == expected,
            f"Table 12 requires the {expected} click simulator for {dataset}. Rerun in a fresh directory.",
        )
    scenes, objects, episodes = TRANSFER[dataset]
    if task == "mask3d":
        require((report["scenes"], report["objects"]) == (scenes, objects), "Incomplete instance split")
    else:
        require(report["objects"] == episodes, "Incomplete single-object benchmark")
    return report["metrics"]


def observed(row, reports):
    table, *tags = row.split("/")
    if table == "6":
        return projection(reports)
    require(len(reports) == 1, "Specify one full report")
    report = reports[0]
    if table in ("1", "5", "8"):
        return retrieval(report, "scannet" if table == "8" else tags[0], clustering=table == "5")
    if table == "2":
        require(budget(report) == tags[-1], "Wrong annotation budget")
        return downstream(report, "agile3d", tags[1] == "frozen")
    if table == "3":
        return downstream(report, "mask3d", tags[-1].startswith("frozen"))
    if table in ("4", "12", "14"):
        return transfer(row.split("/"), report)
    require(report["full_split"] is True, "Partial result")
    if table == "10":
        metrics = report["metrics"]
        require((metrics["pairs"], metrics["scenes"]) == (4610, 311), "Incomplete target pairs")
        return metrics
    if table == "11":
        method = tags[0] if tags[0] in ("xyz", "rgb") else "features"
        metrics = report["metrics"][method]
        require(
            (report["scenes"], metrics["parts"], metrics["matched_parts"]) == (42, 1445, 1434),
            "Incomplete part split",
        )
        return metrics
    require(
        table == "13"
        and report["with_clip"] is (tags[0] == "3d_clip")
        and report["scenes"] == 312
        and report["train_scenes"] == 1201
        and report["masks"] > 0,
        "Wrong semantic protocol or coverage",
    )
    return report["mIoU"]


def compare(row, reports):
    """Report differences in paper units. Model/variant names are chosen by the caller."""
    reference = references()[row]
    values = observed(row, reports)
    for k in reference:
        require(
            type(values[k]) in (int, float) and 0 <= values[k] <= 100 and math.isfinite(values[k]),
            f"Invalid {k} score",
        )
    return {
        k: {"value": values[k], "reference": v, "delta": values[k] - v} for k, v in reference.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("row", nargs="?", help="Row ID from paper.csv. Omit to list rows.")
    parser.add_argument("reports", nargs="*", type=Path)
    args = parser.parse_args()
    if not args.row:
        print("\n".join(references()))
    else:
        try:
            print(
                json.dumps(
                    compare(args.row, [json.loads(p.read_text()) for p in args.reports]), indent=2
                )
            )
        except (KeyError, ValueError, OSError, TypeError) as e:
            parser.error(f"Check the row and evaluation reports ({e})")
