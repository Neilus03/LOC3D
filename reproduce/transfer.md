# Indoor and outdoor transfer

Use the [student environment](../docs/installation.md). Run a separate command for each target, task and model. `--plan` prints the schedule without data or a GPU. These runs start from the released encoder unless a trained ScanNet head is specified. Install [Open3D 0.19](../environment/data.txt) before preparing S3DIS or KITTI-360 interactive crops. It estimates normals on each crop.

```bash
python -m pip install -r environment/data.txt
export LOC3D_LITEPT_ROOT="$VIRTUAL_ENV/share/loc3d/LitePT"
export LOC3D_BACKBONE_CHECKPOINT="$(loc3d download loc3d-encoder-e150)"
python -m loc3d.transfer s3dis mask3d --mode joint --plan
python -m loc3d.transfer kitti360 agile3d --plan
```

## Indoor inputs

Use the following dataset layouts. See [retrieval preparation](../docs/retrieval.md) for the data providers. Transfer needs the train split as well as validation.

- **S3DIS** uses Pointcept rooms under `Area_1/` through `Area_6/` with `coord.npy`, `color.npy`, `normal.npy`, `instance.npy` and `segment.npy`. Keep the original point order. Area 5 is validation. For interactive evaluation also supply the [AGILE3D benchmark](https://github.com/ywyue/AGILE3D/tree/b73638da41edbabe52a1b578d52ddeb8fa552173/benchmark) S3DIS folder with `single/object_ids.npy` and `single/crops/`. Keep the PLY coordinates at native precision through centering. For the 30-neighbor Open3D normals, the original preprocessing rounds coordinates to float32 first. Regenerate S3DIS crops in a fresh preparation directory if you used the earlier float64 normal estimation.
- **ScanNet++** uses the original 856/50 split. Supply `splits/nvs_sem_{train,val}.txt`, `metadata/semantic_benchmark/{top100_instance.txt,map_benchmark.csv}` and `data/<scene>/scans/{mesh_aligned_0.05.ply,segments.json,segments_anno.json}`. The loader keeps overlapping instance memberships.

Use CUDA for the training inputs. `--device cpu` is for diagnostics. Keep each prepared dataset and its manifests together.

```bash
python -m loc3d.transfer.indoor --dataset s3dis --source data/s3dis \
  --agile-root data/agile3d/S3DIS --data data/transfer/s3dis
python -m loc3d.transfer.indoor --dataset scannetpp --source data/scannetpp \
  --data data/transfer/scannetpp
```

| Target | Training scenes | Validation scenes | Mask3D instances | AGILE3D episodes |
| --- | ---: | ---: | ---: | ---: |
| S3DIS | 204 | 68 | 1,860 | 2,330 |
| ScanNet++ | 856 | 50 | 2,614 | 2,661 |

Each protocol has its own target set. One S3DIS training room has no eligible interactive object, giving 203 AGILE3D updates per epoch.

## Indoor training

Table 4 fits a **fresh task head on the target training split**. `frozen` keeps the pretrained backbone fixed. `joint` updates the backbone and task head together. Both use a 5 cm grid, one scene per update and seed 42. Indoor Mask3D initializes the decoder immediately after building the backbone. KITTI-360 initializes a shared decoder template separately. Both protocols seed the input projections separately. Mask3D uses the 540-D LOC3D readout and a peak learning rate of 0.0001 for both components. After joint Mask3D training, the evaluator recalibrates BatchNorm on the unaugmented training rooms. It disables serialization order shuffling during both calibration and validation. AGILE3D uses an initial decoder LR of 0.0001 and a joint encoder LR of 0.00001.

| Target | Mask3D epochs × updates | AGILE3D epochs × updates |
| --- | ---: | ---: |
| S3DIS | 1,200 × 204 | 2,200 × 203 |
| ScanNet++ | 600 × 856 | 1,100 × 856 |

The example runs one cell. Repeat with `dataset=scannetpp`, `task=agile3d` and `mode=joint` to cover all eight LOC3D cells. See [comparison models](comparisons.md) for Segment3D.

```bash
dataset=s3dis
task=mask3d
mode=frozen
out="runs/transfer/$dataset/loc3d/$mode/$task"
python -m loc3d.transfer "$dataset" "$task" --mode "$mode" \
  --data "data/transfer/$dataset" --output "$out"
python reproduce/paper.py "4/$dataset/loc3d/$mode/$task" "$out/metrics.json"
```

## Zero-shot interaction

Table 12 uses the [frozen AGILE3D run trained on 60 ScanNet scenes](scannet.md#limited-supervision). Use its final training checkpoint. The publicly released full-supervision head was trained under a different protocol. This command makes **zero target updates**. It reports single-object IoU at 5, 10 and 15 clicks, and the mean clicks to 80% and 90% IoU capped at 20.

```bash
for dataset in s3dis scannetpp; do
  out="results/zero-shot/$dataset/loc3d"
  python -m loc3d.transfer "$dataset" agile3d --data "data/transfer/$dataset" \
    --from-scannet runs/loc3d/frozen/5pct/checkpoints/checkpoint.pth \
    --output "$out"
  python reproduce/paper.py "12/$dataset/loc3d" "$out/metrics.json"
done
```

Run each dataset and [comparison model](comparisons.md) in a fresh Python process, as above. Reusing one process across datasets changed Utonia-S features in a controlled test, even with the same per-object seed.

The simulator measures each error point’s distance to the nearest point outside the error region. Table 12 uses a full distance matrix on S3DIS crops. On ScanNet++ the default reduces distances in 4,096-point blocks to fit large scenes in GPU memory. This reproduced all 15 printed ScanNet++ scores with the original checkpoints. Floating-point ties can change individual clicks and subsequent masks.

For the **original ScanNet++ distance schedule**, add `--original-scannetpp-distances` and choose a new output folder. The original evaluation retained 1,914 LOC3D and 1,882 Segment3D episodes computed with the full matrix before switching to blocks. Utonia-S used blocks throughout. The full matrix can require substantially more GPU memory. The example below prints the schedule. To evaluate it, remove `--plan`.

```bash
python -m loc3d.transfer scannetpp agile3d --data data/transfer/scannetpp \
  --from-scannet runs/loc3d/frozen/5pct/checkpoints/checkpoint.pth \
  --original-scannetpp-distances --output results/zero-shot-original/scannetpp/loc3d --plan
```

The evaluator checks the episode order before switching methods. The Table 12 checker verifies the model, `recipe.click_distance` and the number of dense episodes for mixed runs. Rerun evaluations that predate these fields in a fresh directory.

## KITTI-360

For Table 14 obtain the original [KITTI-360](https://www.cvlibs.net/datasets/kitti-360/) static semantics ZIP, including the train and validation lists under `data_3d_semantics/train/`. Keep the archive intact. The preparation step reads static PLY windows, partitions them into tiles and constructs the single-object validation crops. Adjust `--workers` to available memory. Omit crop preparation with `--skip-crops` only if evaluating Mask3D alone.

```bash
python -m loc3d.transfer.kitti360 --archive data/data_3d_semantics.zip \
  --data data/transfer/kitti360 --workers 2
for task in mask3d agile3d; do
  out="runs/transfer/kitti360/loc3d/$task"
  python -m loc3d.transfer kitti360 "$task" --mode frozen \
    --data data/transfer/kitti360 --output "$out"
  python reproduce/paper.py "14/loc3d/$task" "$out/metrics.json"
done
```

- Exclude drive 0000 from the official training list. Use 6,453 labeled tiles in the remaining 205 training windows. Freeze the encoder, initialize a fresh task decoder and train at 5 cm. AGILE3D uses 264,000 updates and Mask3D uses 720,000.
- Evaluate **all 61 official static validation windows** across nine drives. The 3,617 tiles include 1,551 with no target and 4,248 eligible instance fragments with at least 100 points. Empty tiles can contribute false positives. AP averages thresholds 0.50 through 0.90 in increments of 0.05.
- Launch each model and task in its own process. To repeat the paper evaluation after training, rerun the same command with `--evaluate-only`. The KITTI-360 evaluator disables cuDNN TF32 for AGILE3D and uses the PyTorch 2.4 default for Mask3D.
- AGILE3D evaluates 3,572 object-centered crops. Report IoU at 1, 5, 10, 15 and 20 clicks. For the second encoder see [Utonia-S](comparisons.md).

## Check, resume and rescore

Add `--smoke` with a separate output directory to test two epochs on two training examples and a short validation subset. For zero-shot transfer it restricts evaluation only. For a full run, launch without `--smoke` in a fresh directory. Training saves `checkpoint.pt` after each epoch. Repeating the same command recovers the last completed epoch if the input hashes and recipe match. To evaluate only, append `--evaluate-only`. Keep `recipe.json`, `metrics.json` and `records.json` together. Metrics use percentage units and click counts.
