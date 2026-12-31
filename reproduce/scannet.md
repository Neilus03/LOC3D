# ScanNet supervision and training curves

Use the [ScanNet task guide](../docs/tasks.md#prepare-the-inputs) to prepare the geometry, normals and validation labels. All examples use one GPU per task run and Bash from the checkout root. Keep separate output folders for different training conditions.

```bash
export LOC3D_LITEPT_ROOT="$VIRTUAL_ENV/share/loc3d/LitePT"
export LOC3D_BACKBONE_CHECKPOINT="$(loc3d download loc3d-encoder-e150)"
```

## Limited supervision

Table 2 uses the official AGILE3D **multi-object** benchmark on 312 validation scenes. Train a new decoder for each budget. All runs use seed 42, 5 cm voxels, batches of up to five scenes and 1,100 epochs. AdamW starts at 0.0001 with weight decay 0.0001 and a tenfold drop after epoch 1,000.

**Scene fractions.** The [seed-42 order](../configs/splits/scannet_limited_seed42.txt) defines nested subsets of 12, 60, 120 and 240 of the 1,200 dense training scenes. Keep the original sample mapping and object identifiers. This produces `train_1pct.json`, `train_5pct.json`, `train_10pct.json` and `train_20pct.json`.

```bash
python -m loc3d.tasks.agile3d.limited dense \
  --train-list "$LOC3D_AGILE3D_TRAIN_LIST" --output data/limited
```

**Point annotations.** Obtain the [official ScanNet point allocations](https://kaldir.vc.in.tum.de/3dsis/data_efficient/points.zip) and keep the original ZIP. Its SHA-256 is checked before reading the serialized indices. The sparse protocol covers all 1,201 training scenes, including `scene0380_01`. Use the raw ScanNet root with `scans/` and `metadata/scannetv2-labels.combined.tsv`. Only the preparation step reads the training annotations.

```bash
export LOC3D_SPARSE_ROOT="$PWD/data/sparse"
python -m loc3d.tasks.agile3d.limited sparse --raw data/scannet \
  --points data/points.zip --output "$LOC3D_SPARSE_ROOT"
```

The [preparation script](../src/loc3d/tasks/agile3d/limited.py) preserves the original XYZ and RGB precision. Fifteen training scenes used float64 and the remaining 1,186 used float32. Normals are float32 throughout. The precision matters because the loader rotates the coordinates before assigning 5 cm voxels. If your sparse inputs predate this change, rerun the command in a new output directory.

The loader sees all geometry and only the selected labels. Keep duplicate indices as supplied. Conflicting labels in one voxel become unknown. Only observed voxels contribute training clicks, corrections and losses. A batch with no observed foreground skips the optimizer update.

**Run one budget.** This trains the frozen 5% model used again in Table 12. For a point run change `budget` to `20pts`, `50pts`, `100pts` or `200pts` after preparing the sparse inputs. The choice of encoder and optimization mode is shared by preparation-independent training and evaluation.

```bash
budget=5pct
mode=frozen
method=loc3d
case "$budget" in
  1pct|5pct|10pct|20pct)
    args=(--config configs/tasks/agile3d.yaml
          --set "paths.train_list=$PWD/data/limited/train_$budget.json") ;;
  20pts|50pts|100pts|200pts)
    args=(--config configs/tasks/agile3d_sparse.yaml
          --set "sparse.points=${budget%pts}") ;;
  *) exit 2 ;;
esac
case "$mode" in
  frozen) args+=(--set model.freeze_encoder=true --set evaluation.backbone_batchnorm_policy=eval) ;;
  joint)  ;;
  scratch) method=litept
           args+=(--set encoder_initialization.kind=scratch --set encoder_initialization.checkpoint=null) ;;
  *) exit 2 ;;
esac
case "$method" in
  sonata|concerto|utonia|segment3d) args+=(--comparison "$method") ;;
esac
run="$method/$mode/$budget"
loc3d train "${args[@]}" --output "runs/$run"
loc3d evaluate-task "${args[@]}" --protocol mo \
  --checkpoint "runs/$run/checkpoints/checkpoint.pth" --output "results/$run"
python reproduce/paper.py "2/$run" "results/$run/evaluation_epoch_1100.json"
```

For the fine-tuned LOC3D rows use `mode=joint`. For random LitePT-S* use `mode=scratch`. Joint runs and scratch use per-scene evaluation statistics with buffers preserved. Frozen LOC3D uses saved running statistics. See [comparison encoders](comparisons.md) for the external rows. For a short check, append `--stop-after-epoch 1` to training, then [resume](../docs/tasks.md#train-and-resume) with the same arguments and `--resume "runs/$run/checkpoints/checkpoint.pth"`. Only use local training checkpoints you trust.

## Automatic segmentation

Table 3 uses all 1,201 training scenes. The [standard task guide](../docs/tasks.md) covers the joint model and released weights. The two frozen LOC3D probes keep the same cross-attention memories. The multiscale readout aligns the four decoder levels through the exact pooling maps, concatenating 72, 72, 144 and 252 channels at the finest resolution. Only the final mask projection changes input width. Compare the 100 raw class-agnostic queries on the original vertices, using the saved running statistics.

```bash
for readout in frozen frozen-dec0-3; do
  args=(--config configs/tasks/mask3d.yaml --set initialization.freeze_backbone=true
        --set eval.backbone_batchnorm_policy=eval)
  if [[ "$readout" == frozen-dec0-3 ]]; then
    args=(--config configs/tasks/mask3d_dec0_3.yaml)
  fi
  run="loc3d/$readout/mask3d"
  loc3d train "${args[@]}" --output "runs/$run"
  loc3d evaluate-task "${args[@]}" --checkpoint "runs/$run/checkpoints/latest.pt" \
    --output "results/$run"
  python reproduce/paper.py "3/loc3d/$readout" "results/$run/evaluation_epoch_0600.json"
done
```

Table 9 gives the full supervision schedules. Mask3D uses 600 epochs and a OneCycle schedule over 241 updates per epoch. The decoder peak LR is 0.0001 and weight decay is 0.01. For AGILE3D use the full `train_list.json` in `configs/tasks/agile3d.yaml`. Both tasks update the encoder and decoder at the same rate when fine-tuning. Use the final epoch. The [validation guide](../docs/tasks.md#matching-the-final-mask3d-validation) explains small changes in standalone Mask3D inference.

## Projection head summary

For each Table 6 encoder use three [retrieval reports](probes.md#point-retrieval), the eight frozen AGILE3D runs above and the standard frozen 72-D Mask3D run. Keep the projected and [unprojected](ablations.md#projection-head) encoders in separate directories. Point `LOC3D_BACKBONE_CHECKPOINT` at the corresponding exported encoder before training each set of heads.

Both Table 6 runs used up to eight queries per batch on all three datasets. The following example evaluates the standard encoder and combines its 12 reports.

```bash
for dataset in scannet s3dis scannetpp; do
  python -m loc3d.probes.benchmark retrieval --dataset "$dataset" \
    --root "$LOC3D_RETRIEVAL_ROOT" --weights "$LOC3D_BACKBONE_CHECKPOINT" \
    --query-batch-size 8 --output results/table6/projection
done
python reproduce/paper.py 6/projection \
  results/table6/projection/{scannet,s3dis,scannetpp}/retrieval/metrics.json \
  results/loc3d/frozen/{1pct,5pct,10pct,20pct,20pts,50pts,100pts,200pts}/evaluation_epoch_1100.json \
  results/loc3d/frozen/mask3d/evaluation_epoch_0600.json
```

For `6/no_projection`, use the other encoder’s reports for all 12 inputs. The three retrieval entries are rAP@5. AGILE3D is the unweighted mean of the eight IoU@5 scores. Mask3D is AP across IoU thresholds from 0.50 through 0.90.

## Learning curves

Replot Figure 7 from [the measurements](figure7.csv) using Matplotlib (3.10.9 for the manuscript PDF).

```bash
python -m pip install 'matplotlib==3.10.9'
python reproduce/figure7.py --output figure7.pdf
```

To measure new curves, use the full training sets and [AGILE3D](../configs/tasks/agile3d_curve.yaml) and [Mask3D](../configs/tasks/mask3d_curve.yaml) curve presets. These validate at epochs 5, 10, 15, 20, 30, 40, 50, 75, 100, 150, 200 and 250, then every 50 epochs. The full schedules and learning rates stay unchanged. Repeat with the [external comparisons](comparisons.md) and a scratch encoder. For scratch Mask3D use `--set initialization.backbone_source=scratch --set initialization.backbone_checkpoint=null`. For scratch AGILE3D use the overrides above.

```bash
loc3d train --config configs/tasks/agile3d_curve.yaml --output runs/curve-agile
loc3d train --config configs/tasks/mask3d_curve.yaml --output runs/curve-mask
```

Record `IoU@5` from validation rows in AGILE3D `metrics.jsonl` and `validation.raw_queries.AP50` from Mask3D `eval_epoch_NNNN.json`. Multiply each by 100. Supply the same four columns and five method names with `--scores my-curves.csv` to plot a new run.
