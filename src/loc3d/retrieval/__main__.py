"""Prepare, audit, run or reduce a retrieval evaluation."""
import argparse
import json
import os
from pathlib import Path

from loc3d.registry import download, for_mode
from . import evaluate, score, validate_inputs
from .data import prepare_scannet, split


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("prepare", "validate", "evaluate", "score"):
        p = commands.add_parser(action)
        datasets = ["scannet"] if action == "prepare" else ["scannet", "s3dis", "scannetpp"]
        p.add_argument("--dataset", choices=datasets, required=True)
        p.add_argument("--scene", help="One validation scene, e.g. scene0423_01")
        if action != "score":
            p.add_argument("--root", type=Path, default=os.getenv("LOC3D_RETRIEVAL_ROOT"))
        if action == "prepare":
            p.add_argument("--source", required=True, type=Path, help="ScanNet-v2 scans/ directory")
        if action in ("evaluate", "score"):
            p.add_argument("--output", required=True, type=Path)
        if action == "evaluate":
            p.add_argument("--weights", type=Path, help="Offline path to the released encoder")
            p.add_argument("--shard", type=int, default=0)
            p.add_argument("--shards", type=int, default=1)
    a = parser.parse_args(argv)
    if a.action != "score" and not a.root:
        parser.error("Provide --root or set LOC3D_RETRIEVAL_ROOT")
    if a.action == "prepare":
        scenes = [a.scene] if a.scene else list(split(a.dataset))
        for scene in scenes:
            prepare_scannet(a.source, a.root, scene)
            print("Prepared", scene, flush=True)
        return
    if a.action == "score":
        result = score(a.dataset, a.output, scene=a.scene)
    elif a.action == "validate":
        result = validate_inputs(a.dataset, a.root, scene=a.scene)
    else:
        result = evaluate(a.dataset, a.root, a.weights or download(for_mode("features").id),
                          a.output, scene=a.scene, shard=a.shard, shards=a.shards)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
