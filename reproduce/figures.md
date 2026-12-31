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

**Figure 6** uses `scene0552_00` at epoch 50 of [joint Mask3D training](scannet.md#automatic-segmentation) for LOC3D and Utonia-S. For display, keep masks with score ≥ 0.25 and at least 100 points. In descending score order, suppress duplicate masks at 0.5 IoU and keep up to 20. The highest scoring mask wins overlaps. These filters do not apply to the AP computation.

**Figure 8** uses the [same-category probe](probes.md#same-category-pairs). Panel (a) shows `scene0575_01` with target 5, distractor 6, repeat 0 and clicks 105436, 104039, 106432, 100762 and 99939. Use all 4,610 directed pairs for the comparison in panel (b). For **Figure 9**, see [object hierarchies](probes.md#object-hierarchies).

**Figure 10** uses two AGILE3D heads trained on all 1,200 dense ScanNet scenes with frozen encoders. The illustration uses different training snapshots. Run the following with [task data](../docs/tasks.md) and [Segment3D](comparisons.md) configured.

```bash
export LOC3D_BACKBONE_CHECKPOINT="$(loc3d download loc3d-encoder-e150)"
args=(--config configs/tasks/agile3d.yaml --set model.freeze_encoder=true
      --set evaluation.backbone_batchnorm_policy=eval)
loc3d train "${args[@]}" --output runs/parts/loc3d
loc3d train "${args[@]}" --comparison segment3d --stop-after-epoch 1024 \
  --output runs/parts/segment3d
```

Apply each complete click list to the full scene with the corresponding trained decoder. The signs indicate foreground and background. Each list starts empty. Positions are zero-based original mesh vertices. Crop only for display.

| Scene | First panel | Second panel | Third panel |
| --- | --- | --- | --- |
| `scene0378_00` | +73553 | +73553 −118169 −72571 | +118169 −73553 |
| `scene0278_00` | +39612 | +40837 | +40837 −39612 |
| `scene0316_00` | +22005 | +22005 −18904 | +22005 −18904 +21417 |

**Figure 11** shows `scene0549_00`, `scene0651_02`, `scene0633_01`, `scene0423_01` and `scene0488_01`. The archived qualitative exports used a separate epoch-100 pretraining run followed by 600 Mask3D epochs. For a comparison on these rooms with the released Table 3 checkpoint, use [instance inference](../docs/inference.md) with `--threshold 0.5`. Expect some masks to differ.

**Figure 12** uses the [Table 14 split](transfer.md#kitti-360). The zero-based entries in `episodes.json` are 1938 (traffic sign), 432 (box) and 939 (garage). Show the first and fifth click. Both models start at the same point, then receive corrections based on their own errors. The parked cars and truck are entries 2609 and 586 in `val.json`. For display, use Mask3D scores ≥ 0.50 and match colors by IoU. The quantitative evaluation retains lower-scoring predictions.
