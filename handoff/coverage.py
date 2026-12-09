#!/usr/bin/env python3
"""Per-scene coverage checklist from verify_native.py results.

usage: coverage.py CATALOG.json OUT.md RESULTS.json [RESULTS.json ...]
Each RESULTS file is labelled by its parent folder name (e.g. verify-private-123, verify-public-456).
"""
import json
import sys
from pathlib import Path

catalog = json.loads(Path(sys.argv[1]).read_text())["scans"]
runs = [(Path(p).parent.name, json.loads(Path(p).read_text())) for p in sys.argv[3:]]


def mark(results, scan, *needles):
    rows = [r for r in results if r["scan"] == scan and any(n in r["name"] for n in needles)]
    if not rows:
        return "—"
    return "✓" if all(r["passed"] for r in rows) else "✗ " + "; ".join(r["name"] for r in rows if not r["passed"])


def link_mark(results, scan):
    rows = [r for r in results if r["scan"] == "links" and r.get("target") == scan]
    if not rows:
        return "—"
    good = sum(r["passed"] for r in rows)
    return f"✓ {good}/{len(rows)}" if good == len(rows) else f"✗ {good}/{len(rows)}"


lines = ["# LOC3D native 3D explorer: coverage by scene", ""]
for label, data in runs:
    results = data["results"]
    records = {r["scan"]: r for r in data["records"]}
    passed = sum(r["passed"] for r in results)
    lines += [f"## {label}: {passed}/{len(results)} checks passed", "",
              "| Scene | Dataset | Page sections | Geometry here | Native orbit | Point query after rotation (desktop, 375 px touch) | Colored k-means | Mask3D (same scan) | Recorded steps | Entry links | Load (ms) | Frame median (ms) |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---: | ---: |"]
    for s in catalog:
        scan, rec = s["scan"], records.get(s["scan"], {})
        if s["geometry"]:
            geometry = "published"
        elif rec.get("licensed"):
            geometry = "licensed file"
        elif rec.get("locked"):
            geometry = "locked: " + ("licensed-file route" if s.get("official") else "no route")
        else:
            geometry = "not run"
        steps = mark(results, scan, "every recorded step")
        mask = mark(results, scan, "same-scan Mask3D") if s.get("mask3d") else "none exported"
        lines.append(" | ".join([
            f"| {s['name']} (`{scan}`)", s["dataset"], ", ".join(s.get("groups", [])), geometry,
            mark(results, scan, "drag orbits"), mark(results, scan, "pane after rotation", "375 px touch"),
            mark(results, scan, "k-means shows"), mask, steps, link_mark(results, scan),
            f"{rec['ready_ms']:.0f}" if rec.get("ready_ms") else "—",
            f"{rec['frame_median_ms']:.0f}" if rec.get("frame_median_ms") else "—"]) + " |")
    teaser = [r for r in results if r["scan"] == "teaser"]
    if teaser:
        lines += ["", "Teaser figure:", ""] + [f"- {'✓' if r['passed'] else '✗'} {r['name']}" + (f" ({r['detail']})" if r["detail"] else "") for r in teaser]
    failed = [r for r in results if not r["passed"]]
    if failed:
        lines += ["", "Failures:", ""] + [f"- `{r['scan']}` {r['name']}: {r['detail']}" for r in failed]
    lines.append("")
lines += ["Frame times come from software WebGL (SwiftShader) and are informational; real-GPU timings are reported separately.", ""]
Path(sys.argv[2]).write_text("\n".join(lines))
print("\n".join(lines[:8]))
