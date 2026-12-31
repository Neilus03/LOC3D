# Frozen feature evaluation

Prepare the [ordered retrieval inputs](../docs/retrieval.md) and set `LOC3D_RETRIEVAL_ROOT`. For ScanNet200 and same-category pairs also provide the raw ScanNet directory with `scans/<scene>/<scene>.aggregation.json` and `metadata/scannetv2-labels.combined.tsv`. The TSV may also be at the root. Use the original official category strings.

```bash
export LOC3D_LITEPT_ROOT="$VIRTUAL_ENV/share/loc3d/LitePT"
encoder="$(loc3d download loc3d-encoder-e150)"
```

Use one GPU for a full run. Adding `--scene <id>` evaluates only that scene. Run again without the scene argument in the same output directory to complete the split. Completed scenes are reused after checking the recorded inputs. Choose a new output directory when changing the model. The original full-split evaluator and [released-weight checker](README.md#compare-results) remain available.

## Point retrieval

Use [the released model evaluator](../docs/retrieval.md) for the main Table 1 LOC3D row. For a custom epoch, projection variant or [external descriptor set](comparisons.md), use the common evaluator below. Native descriptors are pooled on the same 2 cm cells before scoring. Positive clicks are included. The metric uses the maximum cosine similarity across the clicks, three starts per object and 20 rounds. Reports are in percentages except cNoC80.

```bash
for dataset in scannet s3dis scannetpp; do
  python -m loc3d.probes.benchmark retrieval --dataset "$dataset" \
    --root "$LOC3D_RETRIEVAL_ROOT" --weights "$encoder" --output results/custom
  python reproduce/paper.py "1/$dataset/loc3d" "results/custom/$dataset/retrieval/metrics.json"
done
```

For Table 8 replace `--weights` with the [epoch-50 exports](ablations.md), give each run its own output root and use only ScanNet. For example, compare the uniform control with `python reproduce/paper.py 8/uniform results/no_hard/scannet/retrieval/metrics.json`.

## Objective comparison

For Table 5 run both [matched checkpoints](ablations.md#direct-mask-prediction). The `objective` command scores up to eight queries per batch on all three datasets. The ScanNet pass also filters its retrieval trajectories to the 7,966 ScanNet200 foreground objects. The clustering routine fits spherical k-means to the foreground cells using the ground-truth instance count for K. It selects one of five restarts by mean cosine similarity, then matches instances on original points with a one-to-one Hungarian assignment. The reported mIoU is a mean of per-scene object means.

```bash
for method in mask contrastive; do
  weights=runs/direct-mask/encoder-50.safetensors
  if [[ "$method" == contrastive ]]; then weights=runs/structured3d/encoder-50.safetensors; fi
  for dataset in scannet s3dis scannetpp; do
    python -m loc3d.probes.benchmark objective --dataset "$dataset" \
      --root "$LOC3D_RETRIEVAL_ROOT" --raw data/scannet --weights "$weights" \
      --output "results/$method"
    python reproduce/paper.py "5/$dataset/$method" \
      "results/$method/$dataset/objective/metrics.json"
  done
  python reproduce/paper.py "5/scannet200/$method" \
    "results/$method/scannet/objective/metrics.json"
done
```

ScanNet++ contributes 5,304 objects to clustering and 5,303 to retrieval. The latter requires enough distinct points for a 20-click sequence.

## Same-category pairs

Table 10 and Figure 8 use full-scene features. For each ScanNet target choose the nearest same-category distractor within a 0.50 m robust surface gap. Restrict the ranking to the two objects, exclude the clicked points and average AP and AUROC over three five-click starts. The full split has 4,610 directed pairs in 311 of 312 scenes.

```bash
python -m loc3d.probes.benchmark pairs --dataset scannet \
  --root "$LOC3D_RETRIEVAL_ROOT" --raw data/scannet --weights "$encoder" \
  --output results/loc3d
python reproduce/paper.py 10/loc3d results/loc3d/scannet/pairs/metrics.json
```

For the paired 95% interval first run the same command with `--comparison segment3d` in place of `--weights "$encoder"` and `--output results/segment3d`. This resamples scenes 5,000 times, retaining the original target weights. The check requires identical target and distractor IDs.

```bash
python - <<'PY'
import json
from pathlib import Path
from loc3d.probes.pairs import difference

def rows(name):
    return json.loads((Path("results") / name / "scannet/pairs/pairs.json").read_text())

print(difference(rows("loc3d"), rows("segment3d")))
PY
```

## Part selectivity

Table 11 uses the [42 Articulate3D validation scenes](../configs/splits/articulate3d_val.txt). These differ from the ScanNet++ retrieval split. Supply the original `data/<scene>/scans/mesh_aligned_0.05.ply` meshes and [Articulate3D](https://huggingface.co/datasets/INSAIT-Institute/Articulate3D) `<scene>_parts.json` annotations. Preserve vertex order.

```bash
python -m loc3d.probes.parts --data data/scannetpp/data \
  --annotations data/articulate3d/annotations --weights "$encoder" \
  --output results/parts/loc3d
python reproduce/paper.py 11/loc3d results/parts/loc3d/metrics.json
python reproduce/paper.py 11/xyz results/parts/loc3d/metrics.json
python reproduce/paper.py 11/rgb results/parts/loc3d/metrics.json
```

The code reuses pure-cell query anchors at 5 cm where available and draws the remaining anchors from 2 cm cells. It scores 7,225 queries on 1,445 parts at 2 cm, excludes the query cell and compares siblings on the same parent object. Spatial and color matching leaves 1,434 parts for AUROC. Average the five queries per part, parts per scene, then scenes equally. `per_scene.json` preserves the inputs for paired resampling. `--controls --device cpu` in place of `--weights` runs the distance and RGB controls alone. Use a separate output directory for the controls.

## Object hierarchies

Figure 9 extracts frozen 5 cm descriptors over each whole scene. The [grouping code](figure9.py) selects the original ScanNet object, connects tokens sharing a mesh edge and joins disconnected components by nearest spatial neighbors. Ward merging uses unit-normalized descriptors and weights each token by its number of object vertices. It uses no part annotations.

```bash
python reproduce/figure9.py --root "$LOC3D_RETRIEVAL_ROOT" \
  --scans data/scannet/scans --weights "$encoder" --output results/figure9
```

Each NPZ gives a single merge tree, original vertex indices and nested cuts for K = 2, 3, 4 and 6. For example, `row["k3"][row["vertex_to_leaf"]]` gives the group IDs at `row["vertices"]`. Larger children keep their parent’s color ID. The script stores the view angles and leaves rendering to the reader.

| Object | ScanNet scene | Raw `objectId` | Object vertices | 5 cm tokens |
| --- | --- | ---: | ---: | ---: |
| Office chair | scene0378_00 | 40 | 2,437 | 423 |
| Wooden chair | scene0616_00 | 9 | 3,435 | 552 |
| Stool | scene0231_02 | 44 | 1,778 | 288 |
| Table | scene0578_01 | 6 | 6,073 | 1,360 |
| Stove | scene0488_01 | 11 | 4,251 | 770 |
