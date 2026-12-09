#!/bin/bash
#SBATCH --job-name=loc3d-web-verify-public
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=6G
#SBATCH --time=04:00:00
#SBATCH --output=/cluster/work/igp_psr/nedela/loc3d_native_web_20261209/logs/%x-%j.out
#SBATCH --error=/cluster/work/igp_psr/nedela/loc3d_native_web_20261209/logs/%x-%j.out
# Check the deployed page through its public route: every published scan, and every benchmark scan loaded from
# the official licensed file through the page's own file input (read locally by the browser, never uploaded).
set -euo pipefail
module load eth_proxy >/dev/null 2>&1 || true
NEW=/cluster/work/igp_psr/nedela/loc3d_native_web_20261209
WORK=/cluster/work/igp_psr/nedela
BPY=$NEW/browser-env/bin/python
export PLAYWRIGHT_BROWSERS_PATH=$NEW/browsers
BASE=${1:-https://neilus03.github.io/LOC3D/}
MAP=$NEW/licensed-map.json
"$BPY" - "$NEW/public/static/native/catalog.json" "$MAP" <<EOF
import json, sys
from pathlib import Path
roots = {"ScanNet": Path("$WORK/chorus_poc"), "ScanNet++": Path("$WORK/scannetpp_data")}
cat = json.loads(Path(sys.argv[1]).read_text())
files = {}
for s in cat["scans"]:
    if s["official"]:
        p = roots[s["dataset"]] / s["official"]["relative_path"]
        assert p.is_file(), p
        files[s["scan"]] = str(p)
Path(sys.argv[2]).write_text(json.dumps(files, indent=1))
print(len(files), "licensed files")
EOF
"$BPY" "$NEW/code/verify_native.py" "$BASE" "$NEW/verify-public-${SLURM_JOB_ID:-local}" --licensed "$MAP"
