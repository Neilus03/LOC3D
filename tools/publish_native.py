#!/usr/bin/env python3
"""Assemble static/native/ from exported scene packages (tools/export_native.py).

Public mode (default) publishes only what the dataset terms allow: every LOC3D layer for every scan, but
scan geometry (positions, colors) only where the license permits redistribution (Replica). Benchmark scans
are drawn from a visitor's own licensed copy, verified in the browser against the manifest's coordinate hash.
--private keeps geometry for local, licensed testing; never publish a private tree.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


PREFIXES = ("/cluster/work/igp_psr/nedela/", "/cluster/scratch/nedela/", "/cluster/home/nedela/nedela/projects/")


def archive_paths(value):
    """Provenance keeps file names and hashes; absolute cluster paths become archive-relative."""
    if isinstance(value, dict):
        return {k: archive_paths(v) for k, v in value.items()}
    if isinstance(value, list):
        return [archive_paths(v) for v in value]
    if isinstance(value, str):
        for prefix in PREFIXES:
            if value.startswith(prefix):
                return "archive:" + value[len(prefix):]
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenes", type=Path, help="export_native.py output directory")
    parser.add_argument("site", type=Path, help="tools/native-site.json")
    parser.add_argument("out", type=Path, help="site root to write static/native/ into")
    parser.add_argument("--private", action="store_true", help="keep scan geometry (licensed local testing only)")
    args = parser.parse_args()
    target = args.out / "static/native"
    target.mkdir(parents=True, exist_ok=True)
    rows, missing = [], []
    for meta in json.loads(args.site.read_text())["scans"]:
        scan = meta["scan"]
        src = args.scenes / scan
        if not (src / "manifest.json").is_file():
            missing.append(scan)
            continue
        m = json.loads((src / "manifest.json").read_text())
        records = list(m["files"].values()) + [q["scores"] for q in m["queries"]]
        records += [m[k]["file"] for k in ("mask3d", "agile3d", "parts", "neighbor") if k in m]
        for f in records:
            assert sha(src / f["file"]) == f["sha256"], (scan, f["file"])
        keep_geometry = m["geometry"]["public"] or args.private
        dest = target / scan
        if dest.exists():
            shutil.rmtree(dest)
        files = dict(m["files"])
        if not keep_geometry:
            files.pop("positions"), files.pop("rgb")
            m["geometry"]["delivery"] = "licensed copy loaded by the visitor and verified in the browser" if m["geometry"]["official_file"] else "not available"
        m["files"] = files
        layers = [f["file"] for f in files.values()] + [q["scores"]["file"] for q in m["queries"]]
        layers += [m[k]["file"]["file"] for k in ("mask3d", "agile3d", "parts", "neighbor") if k in m]
        for name in layers:
            (dest / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src / name, dest / name)
        m = archive_paths(m)
        (dest / "manifest.json").write_text(json.dumps(m, indent=1) + "\n")
        official = m["geometry"]["official_file"]
        rows.append(dict(meta, dataset=m["dataset"], points=m["points"], public=m["geometry"]["public"], geometry=keep_geometry,
                         layers=sorted(["rgb", "pca", "similarity", "kmeans"] + [k for k in ("mask3d", "agile3d", "parts", "neighbor") if k in m]),
                         mask3d=m.get("mask3d", {}).get("transfer"), xyz_sha256=m["geometry"]["source_xyz_sha256"],
                         official=official and {k: official[k] for k in ("file", "relative_path", "vertices")},
                         license=m["geometry"]["license"]["terms"]))
    (target / "catalog.json").write_text(json.dumps(dict(format="loc3d-native-1", private=args.private, scans=rows), indent=1) + "\n")
    size = sum(p.stat().st_size for p in target.rglob("*") if p.is_file())
    print(f"{len(rows)} scans, {size / 1e6:.1f} MB, missing: {missing or 'none'}")


if __name__ == "__main__":
    main()
