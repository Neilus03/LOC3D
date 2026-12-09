#!/bin/bash
#SBATCH --job-name=loc3d-web-pipeline
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=6G
#SBATCH --time=04:00:00
#SBATCH --output=/cluster/work/igp_psr/nedela/loc3d_native_web_20261209/logs/%x-%j.out
#SBATCH --error=/cluster/work/igp_psr/nedela/loc3d_native_web_20261209/logs/%x-%j.out
# Export all 26 scans, build the private (licensed testing) and public trees, then run the browser checks.
# usage: sbatch pipeline.sbatch [export|publish|verify|all]
set -euo pipefail
module load stack/2024-06 gcc/12.2.0 python/3.12.8 >/dev/null 2>&1 || true
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
NEW=/cluster/work/igp_psr/nedela/loc3d_native_web_20261209
SITE=$NEW/site-verify
PY=/cluster/work/igp_psr/nedela/litept-env/bin/python
BPY=$NEW/browser-env/bin/python
OUT=$NEW/scenes
STAGE=${1:-all}
WORK=/cluster/work/igp_psr/nedela

if [[ $STAGE == all || $STAGE == export ]]; then
  # One scan per call: a failed scan is reported by name and the others still export.
  mkdir -p "$OUT"
  for scan in $("$PY" -c "import json; print(' '.join(s['scan'] for s in json.load(open('$SITE/tools/native-site.json'))['scans']))"); do
    if [[ -e "$OUT/$scan" ]]; then echo "kept existing export: $scan"; continue; fi
    start=$(date +%s)
    if LOC3D_SITE=/cluster/home/nedela/nedela/projects/loc3d.github.io "$PY" -B "$SITE/tools/export_native.py" "$OUT" --scan "$scan"; then
      echo "exported $scan in $(( $(date +%s) - start )) s"
    else
      echo "EXPORT FAILED: $scan"; rm -rf "$OUT/$scan"
    fi
  done
fi

if [[ $STAGE == all || $STAGE == publish ]]; then
  # Keep the committed scene-card thumbnails; replace everything else the last publish wrote.
  mkdir -p "$SITE/static/native"
  find "$SITE/static/native" -mindepth 1 -maxdepth 1 ! -name thumbs -exec rm -rf {} +
  rm -rf "$NEW/public"
  "$PY" -B "$SITE/tools/publish_native.py" "$OUT" "$SITE/tools/native-site.json" "$SITE" --private
  "$PY" -B "$SITE/tools/publish_native.py" "$OUT" "$SITE/tools/native-site.json" "$NEW/public"
  # The public tree must not contain benchmark geometry.
  "$PY" - "$NEW/public/static/native" <<'EOF'
import json, sys
from pathlib import Path
root = Path(sys.argv[1]); cat = json.loads((root / "catalog.json").read_text())
assert not cat["private"]
for s in cat["scans"]:
    m = json.loads((root / s["scan"] / "manifest.json").read_text())
    has = (root / s["scan"] / "geometry").exists() or "positions" in m["files"] or "rgb" in m["files"]
    assert has == (m["dataset"] == "Replica") == s["geometry"], s["scan"]
    assert "/cluster/" not in json.dumps(m), s["scan"]
size = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
print(f"public tree OK: {len(cat['scans'])} scans, {size / 1e6:.1f} MB, geometry only for", [s["scan"] for s in cat["scans"] if s["geometry"]])
EOF
fi

if [[ $STAGE == all || $STAGE == verify ]]; then
  export PLAYWRIGHT_BROWSERS_PATH=$NEW/browsers
  PORT=$((20000 + RANDOM % 20000))
  (cd "$SITE" && exec "$BPY" -m http.server "$PORT" --bind 127.0.0.1 >/dev/null 2>&1) &
  SERVER=$!
  trap 'kill $SERVER' EXIT
  sleep 3
  RUN=$NEW/verify-private-${SLURM_JOB_ID:-local}
  "$BPY" "$NEW/code/verify_native.py" "http://127.0.0.1:$PORT/" "$RUN"
fi
