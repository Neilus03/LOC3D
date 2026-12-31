# Figure inputs and qualitative examples

The scripts below compute the data behind the figures. The [project page](https://neilus03.github.io/LOC3D/) also lets you inspect individual scenes. Some paper panels use fitted surfaces, selected viewpoints and hand-composed layouts. The scripts keep predictions in the input point order for comparison before rendering.

## Frozen features and point affinities

For Figures 1, 2, 5 and 13–16 use the [retrieval inputs](../docs/retrieval.md) and the [KITTI-360 ZIP](transfer.md#kitti-360). Also provide the [ScanNet label TSV and aggregations](probes.md) and the S3DIS `segment.npy` files. [gallery.json](gallery.json) records the scenes in figure order, the original query vertices, K and the five KITTI-360 boxes in world coordinates. The KITTI-360 query indices refer to the complete static PLY before cropping.

```bash
encoder="$(loc3d download loc3d-encoder-e150)"
for scene in scene0616_00 scene0423_01 scene0187_01 scene0217_00 scene0355_00 \
             scene0549_01 scene0575_01 21d970d8de 09c1414f1b 13c3e046d7 \
             5ee7c22ba0 fb5a96b1a2 lobby_1 office_4 office_25 office_36 office_41; do
  python reproduce/gallery.py "$scene" --root "$LOC3D_RETRIEVAL_ROOT" \
    --raw data/scannet --weights "$encoder" --output results/gallery
done
for crop in 429 1315 2448 1059 3366; do
  python reproduce/gallery.py "$crop" --archive data/data_3d_semantics.zip \
    --weights "$encoder" --output results/gallery
done
```

After [setting up the comparison encoders](comparisons.md), replace `--weights "$encoder"` with `--comparison utonia` for `scene0616_00` and `scene0575_01`, and with `--comparison concerto` or `--comparison segment3d` for `scene0423_01`.

Each `<scene>-<model>.npz` contains normalized features at 5 cm, one row per occupied cell. Use `pca_rgb[inverse]` and `cosine[inverse]` to color the original vertices in `index`. Clip negative cosine values to zero for display. `cluster` and `matched` are already per vertex. `matched` indexes `object_ids` after a one-to-one IoU assignment, with −1 for points outside the displayed foreground. Cluster IDs and PCA axes are local to each model and scene.

- **Figures 1 and 5** use `scene0616_00` (25 objects) and `scene0423_01` (5 objects). Fit spherical k-means on all cells, including background. Apply the gray display mask after fitting and matching. PCA bases are independent with a shared color scale. Figure 5 has no query.
- **Figure 2** uses `scene0575_01`. The `affinity` array is a 168 × 168 cosine matrix. [Each row of the sample file](figure2.csv) lists 28 pure 5 cm cells from one chair. The A–F ScanNet object IDs are 7, 12, 6, 14, 13 and 10. Use the same cells for both encoders and hide the diagonal for display.
- **Figures 13–16** fit spherical k-means on cells touched by eligible foreground instances. Figure 13 uses ScanNet200. Figures 14 and 15 exclude wall, floor and ceiling and preserve overlapping ScanNet++ masks. Figure 16 requires at least 100 points per instance in the box. The paper used a CPU encoder implementation for these street crops. The script uses the released CUDA encoder and retains CPU clustering for them. Small differences near ties can change cluster assignments.

## Pretraining and downstream views

**Figures 3 and 4** illustrate [mask lifting](../docs/data.md) and [training](../docs/training.md). The overview uses Structured3D `scene_00473`. **Figure 7** has its own [curve data and plotting script](scannet.md#learning-curves).

**Figure 6** uses `scene0552_00` at epoch 50 of [joint Mask3D training](scannet.md#automatic-segmentation). Use the saved epoch-50 checkpoints if available. To train just this portion of the 600-epoch schedule, first configure the [ScanNet task data](../docs/tasks.md) and [Utonia-S](comparisons.md).

```bash
export LOC3D_BACKBONE_CHECKPOINT="$(loc3d download loc3d-encoder-e150)"
loc3d train --config configs/tasks/mask3d.yaml --stop-after-epoch 50 \
  --output runs/loc3d/joint/mask3d
loc3d train --config configs/tasks/mask3d.yaml --stop-after-epoch 50 \
  --comparison utonia --output runs/utonia/joint/mask3d
for method in loc3d utonia; do
  python reproduce/instances.py --figure 6 --method "$method" \
    --checkpoint "runs/$method/joint/mask3d/checkpoints/epoch_0050.pt" \
    --output results/figure6
done
```

For display, keep masks with score ≥ 0.25 and at least 100 points. In descending score order, discard masks with IoU > 0.5 against any retained mask and keep up to 20. The highest scoring mask wins overlaps. These filters do not apply to the AP computation.

**Figure 8** uses the [same-category probe](probes.md#same-category-pairs). Panel (a) shows `scene0575_01` with target 5, distractor 6, repeat 0 and clicks 105436, 104039, 106432, 100762 and 99939. For panel (b), run both Table 10 evaluations and install [Matplotlib](scannet.md#learning-curves). Match the pairs by identity and compute all 4,610 differences before restricting the visible range. In the paper 38 targets fall outside that range.

```bash
python - <<'PY'
import json
from pathlib import Path
import matplotlib.pyplot as plt

def scores(method):
    path = Path("results") / method / "scannet/pairs/pairs.json"
    rows = json.loads(path.read_text())
    result = {(r["scene"], r["target_id"], r["distractor_id"]): r["ap"] for r in rows}
    assert len(result) == len(rows) == 4610
    return result

a, b = scores("loc3d"), scores("segment3d")
assert a.keys() == b.keys()
delta = [100 * (a[key] - b[key]) for key in a]
fig, ax = plt.subplots()
ax.hist(delta, bins=range(-100, 101, 5), rwidth=0.86, color="#7898aa")
ax.axvline(0, ls="--", color="black")
ax.set(xlim=(-30, 30), xlabel="LOC3D − Segment3D AP@5 (pp)", ylabel="Targets")
fig.savefig("results/figure8b.pdf", bbox_inches="tight")
PY
```

For **Figure 9**, see [object hierarchies](probes.md#object-hierarchies).

**Figure 10** uses two AGILE3D heads trained on all 1,200 dense ScanNet scenes with frozen encoders. The illustration uses different training snapshots. Run the following with [task data](../docs/tasks.md) and [Segment3D](comparisons.md) configured.

```bash
export LOC3D_BACKBONE_CHECKPOINT="$(loc3d download loc3d-encoder-e150)"
args=(--config configs/tasks/agile3d.yaml --set model.freeze_encoder=true
      --set evaluation.backbone_batchnorm_policy=eval)
loc3d train "${args[@]}" --output runs/parts/loc3d
loc3d train "${args[@]}" --comparison segment3d --stop-after-epoch 1024 \
  --output runs/parts/segment3d
```

Use both training checkpoints with the [ScanNet retrieval inputs](../docs/retrieval.md). The [replay script](figure10.py) runs the frozen encoders on the full, centered scene using native 5 cm cells and the first vertex per cell. The quantitative AGILE3D benchmark uses a different coordinate origin.

```bash
for method in loc3d segment3d; do
  python reproduce/figure10.py --method "$method" --root "$LOC3D_RETRIEVAL_ROOT" \
    --checkpoint "runs/parts/$method/checkpoints/checkpoint.pth" --output results/figure10
done
```

Each `<scene>-<method>.npz` contains `xyz`, `rgb` and three Boolean `masks` in original vertex order. Each panel starts a new query. Positive and negative signs below mark foreground and background clicks. The script enforces their labels on the corresponding 5 cm cells. Positions are zero-based original vertex indices. Crop only for display.

| Scene | First panel | Second panel | Third panel |
| --- | --- | --- | --- |
| `scene0378_00` | +73553 | +73553 −118169 −72571 | +118169 −73553 |
| `scene0278_00` | +39612 | +40837 | +40837 −39612 |
| `scene0316_00` | +22005 | +22005 −18904 | +22005 −18904 +21417 |

**Figure 11** shows `scene0549_00`, `scene0651_02`, `scene0633_01`, `scene0423_01` and `scene0488_01`. The paper gallery used a separate encoder at pretraining epoch 100 followed by 600 Mask3D epochs. That earlier run allowed up to **500,000 points** per training visit and excluded negatives that shared another proposal with the anchor. It used the same policy for fixed validation. Keep the 150-epoch learning rate schedule and pause at update 24,420.

Start from the sealed [Structured3D packs](../docs/data.md), the environment variables in [training](../docs/training.md#train-on-structured3d) and the [ScanNet task data](../docs/tasks.md). Use a new validation directory. Setting the policy only in the training sampler would leave the wrong validation pairs.

```bash
(
  set -e
  export LOC3D_FIXED_EVAL="$PWD/data/structured3d/figure11_eval"
  export LOC3D_OUTPUT_DIR="$PWD/runs/figure11-pretraining"
  loc3d prepare --action fixed-eval --teacher sam2 --grid-size 0.02 \
    --source-root "$LOC3D_SOURCE_ROOT" --holdout-split configs/splits/structured3d_val.txt \
    --no-allow-shared-proposal-negatives --output "$LOC3D_FIXED_EVAL"
  torchrun --standalone --nproc_per_node=2 --module loc3d pretrain \
    --config configs/pretrain/structured3d.yaml --no-allow-shared-proposal-negatives \
    --sam2-maximum-raw-points 500000 --pause-after-update 24420
  loc3d export --checkpoint "$LOC3D_OUTPUT_DIR/checkpoints/epoch_0100.pt" \
    --output "$LOC3D_OUTPUT_DIR/encoder.safetensors"
  export LOC3D_BACKBONE_CHECKPOINT="$LOC3D_OUTPUT_DIR/encoder.safetensors"
  loc3d train --config configs/tasks/mask3d.yaml --output runs/figure11-mask3d
  python reproduce/instances.py --figure 11 \
    --checkpoint runs/figure11-mask3d/checkpoints/epoch_0600.pt --output results/figure11
)
```

For a comparison with the released Table 3 model initialized from the epoch-150 encoder, apply the same display rule to the released checkpoint.

```bash
python reproduce/instances.py --figure 11 \
  --checkpoint "$(loc3d download loc3d-mask3d-scannet-e600)" --output results/figure11-e150
```

Keep queries with confidence ≥ 0.5 and positive mask logits on at least 100 original vertices. Confidence is the foreground class probability times the mean sigmoid probability over those vertices. At each vertex with overlapping positive masks, maximize confidence times that vertex’s sigmoid probability. Break ties by lower query index and leave unassigned vertices gray. The [interactive viewer](../docs/inference.md) keeps small masks and resolves overlaps by confidence alone.

For both Figures 6 and 11 the [export script](instances.py) uses seed 42 per scene and per-scene BatchNorm without updating buffers. Only load trusted local training checkpoints. Each `<scene>-<method>.npz` stores `xyz` and `instance` in mesh vertex order. A positive label `i` refers to `query_indices[i-1]` and `scores[i-1]`. Zero means unassigned. Retraining and differences in GPU or voxel ordering can change the predictions.

**Figure 12** uses the [Table 14 split](transfer.md#kitti-360). The zero-based entries in `episodes.json` are 1938 (traffic sign), 432 (box) and 939 (garage). Show the first and fifth click. Both models start at the same point, then receive corrections based on their own errors. The parked cars and truck are entries 2609 and 586 in `val.json`. For display, use Mask3D scores ≥ 0.50 and match colors by IoU. The quantitative evaluation retains lower-scoring predictions.


After training the four frozen task models, set the [Utonia-S paths](comparisons.md) and run one process per model. The following assumes each Table 14 run was saved under `runs/transfer/kitti360/<method>/<task>`.

```bash
for method in loc3d utonia; do
  for task in agile3d mask3d; do
    python reproduce/figure12.py --data data/transfer/kitti360 \
      --method "$method" --task "$task" \
      --checkpoint "runs/transfer/kitti360/$method/$task/checkpoint.pt" --output results/figure12
  done
done
```

The [exporter](figure12.py) writes the point coordinates, RGB, reference labels (`target`) and masks before surface fitting or cropping for display. Interactive files include `first_click` as a point index and `masks` and `iou` at clicks 1 and 5. Automatic files contain the selected `query_indices`, `scores`, `masks` and per-query `colors`. Use the same palette for `target` and the final `instance` labels. Zero denotes unassigned points. Highest confidence wins overlaps, and predictions without a matching object get a new color. These display choices leave the quantitative records unchanged.
