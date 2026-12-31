# Full-supervision ScanNet tasks

For the other ScanNet runs, see [scene fractions, sparse labels, frozen decoders and learning curves](../reproduce/scannet.md). For new datasets see [transfer](../reproduce/transfer.md).

[Installation](installation.md) · [Model weights](models.md) · [Evaluation](evaluation.md)

Use these recipes for full-scene ScanNet v2 training and validation. The [viewer](inference.md) needs only the appropriate model and an input point cloud.

| | Mask3D | AGILE3D |
|---|---|---|
| [Task configs](../configs/tasks) | [Automatic instance masks](../configs/tasks/mask3d.yaml) | [Interactive masks](../configs/tasks/agile3d.yaml) |
| Training scenes | 1,201 | 1,200 |
| Validation | 312 scenes | 312 scenes or 10,357 single objects |
| Update | AdamW, five scenes | AdamW, five scenes |
| Learning rate | OneCycleLR, peak 0.0001, per update | 0.0001, divided by ten after epoch 1,000 |
| Weight decay | 0.01 | 0.0001 |
| Final checkpoint | Epoch 600 | Epoch 1,100 |
| Validation reference (%) | AP25 89.40, AP50 77.58, AP 56.70 | Multi-object IoU@5 83.66, IoU@10 85.77. Single-object IoU@5 81.12, IoU@10 84.54 |

Both tasks initialize LitePT-S* from the epoch-150 encoder, then train the backbone and decoder at equal learning rates. Both use XYZ in meters, RGB and normals on a 5 cm grid. Training uses seed 42. The fresh Mask3D and AGILE3D decoders use seeds 42 and 20260912 respectively. Training recreates them on the CPU. No decoder template download is required.

AGILE3D encodes click order with a fixed 200 × 128 sinusoidal table. CPU math libraries round the sine, cosine and exponential functions differently. The [bundled table](../src/loc3d/resources/agile3d_click_time.npz) preserves the float32 values from the reference run. It contains only the output of [the positional formula](../src/loc3d/evaluation/agile3d_decoder.py). The [initialization test](../tests/test_task_release.py) checks the formula and the exact hash of each fresh decoder.

## Prepare the inputs

Run these commands from the checkout with the installed environment active. The example paths assume your licensed datasets are under `$PWD/data`. Adjust the roots for your installation. Keep raw inputs separate from generated outputs.

Obtain ScanNet v2 from the [dataset provider](https://github.com/ScanNet/ScanNet#scannet-data). The raw scans directory should contain a directory per scene, including the cleaned triangle mesh (`*_vh_clean_2.ply`), segmentation, aggregation and annotation files. Place the official `scannetv2-labels.combined.tsv` under the metadata root. Point to the LitePT source prepared during installation if the installer did not set it automatically.

```bash
export LOC3D_SCANNET_ROOT="$PWD/data/scannet/scans"
export LOC3D_SCANNET_METADATA_ROOT="$PWD/data/scannet/metadata"
export LOC3D_MASK3D_SCANS="$PWD/data/mask3d/scans"
export LOC3D_MASK3D_GT_CACHE="$PWD/data/mask3d/targets"
mkdir -p data/splits
cat configs/splits/scannet_{train,val}.txt > data/splits/mask3d.txt
loc3d prepare --action task-inputs --task mask3d \
  --raw-scans-root "$LOC3D_SCANNET_ROOT" --scene-ids-file data/splits/mask3d.txt \
  --output-root "$LOC3D_MASK3D_SCANS" --gt-cache-root "$LOC3D_MASK3D_GT_CACHE"
```

The geometry uses float32 coordinates and RGB values in [0, 1]. Face cross products accumulate in float64 before normalization. The result includes a per-scene `points.npy`, `colors.npy`, `normals.npy` and `scene_meta.json` plus a separate target cache with a manifest and one NPZ per scene. For evaluation alone, pass `configs/splits/scannet_val.txt` as the scene list. Use new output directories when preparing a different split.

For AGILE3D obtain the processed ScanNet benchmark described in the [upstream guide](https://github.com/ywyue/AGILE3D/tree/b73638da41edbabe52a1b578d52ddeb8fa552173/benchmark). Use its original scan PLYs, sample mappings, object IDs and classes. The preparation step computes sidecar normals and checks that the mesh vertices align with those PLYs. The upstream dense training list excludes `scene0380_01`. Both tasks share the same ordered validation scenes.

```bash
export AGILE_DATA="$PWD/data/agile3d/ScanNet"
export LOC3D_AGILE3D_SCANS="$AGILE_DATA/scans"
export LOC3D_AGILE3D_TRAIN_LIST="$AGILE_DATA/train_list.json"
export LOC3D_AGILE3D_VAL_LIST="$AGILE_DATA/val_list.json"
export LOC3D_AGILE3D_OBJECTS="$AGILE_DATA/single"
export LOC3D_AGILE3D_NORMALS="$PWD/data/agile3d/normals"
mkdir -p data/splits
cat configs/splits/agile3d_{train,val}.txt > data/splits/agile3d.txt
loc3d prepare --action task-inputs --task agile3d \
  --raw-scans-root "$LOC3D_SCANNET_ROOT" --scene-ids-file data/splits/agile3d.txt \
  --processed-scan-folder "$LOC3D_AGILE3D_SCANS" \
  --output-root "$LOC3D_AGILE3D_NORMALS"
```

Each scene gets `coord.npy` and `normal.npy`. Normals use the Pointcept area weighting and float32 normalization with an epsilon of 1e-8. For evaluation alone use `configs/splits/agile3d_val.txt`. The `single` directory with `object_ids.npy` and `object_classes.txt` is needed only for single-object evaluation. Each preparation command writes a `preparation.json` containing the scene count and input hashes.

## Validate a checkpoint

Use one CUDA device. The final checkpoints contain the entire task model. For validation, only the corresponding task checkpoint and validation data are required.

```bash
loc3d evaluate --model loc3d-mask3d-scannet-e600 --dataset scannet --output results/mask3d
loc3d evaluate --model loc3d-agile3d-scannet-e1100 --dataset scannet \
  --protocol multi-object --output results/agile3d-mo
loc3d evaluate --model loc3d-agile3d-scannet-e1100 --dataset scannet \
  --protocol single-object --output results/agile3d-so
```

Each run records a JSON report (`evaluation_epoch_0600.json` or `evaluation_epoch_1100.json`) with the checkpoint SHA-256 and evaluation inputs. The reference scores above come from the original validation runs. For Mask3D use `metrics.raw_queries`. AP pools all eligible ScanNet20 instances into one foreground class and scores up to 100 raw queries on original vertices. This differs from class-aware ScanNet leaderboard AP. Display masks can be filtered and recolored independently. For AGILE3D use `multi_object` or `single_object.metrics`. Scores are stored as fractions. Multiply by 100 for the table.

Both released fine-tuned models use `train_no_update` during evaluation. This computes BatchNorm statistics on each scene while keeping stochastic layers in evaluation mode. A before-and-after state check verifies that evaluation preserves every parameter and running buffer. Changing scene order, quantization, click policy or normalization may change the scores.

### Matching the final Mask3D validation

LitePT-S* shuffles the order in which it processes voxels, even during validation. The published Mask3D score was measured immediately after training epoch 600. With the registered model and the ordered 312-scene split, the evaluator restores that point in the random sequence. It starts with seed 642, advances past the training loader and sampler seeds, then replays two four-order permutations per training batch. The 1,201 scenes form 241 batches of up to five scenes. This step needs only the split list.

Check for `serialization_order.mode` equal to `final_training_epoch` in the JSON report. A different checkpoint or split uses standalone evaluation. To measure the standalone variant explicitly, use `loc3d evaluate-task` with `--set eval.replay_epoch_order=false`. A single scene can yield different predictions when processed outside the full split. Record the GPU, software versions and evaluation mode with each comparison.

The A100 run reproduced the paper’s 56.70 AP. These two full validations used the same installed package, PyTorch 2.4.1 with CUDA 12.4, checkpoint, inputs and serialization order. Scores are percentages from `metrics.raw_queries`.

| GPU | AP25 | AP50 | AP |
| --- | ---: | ---: | ---: |
| NVIDIA A100 80 GB PCIe | 89.40 | 77.58 | 56.70 |
| NVIDIA GeForce RTX 4090 | 89.34 | 77.41 | 56.54 |

### Quick checks

For a one-scene Mask3D run, provide a one-line split. The second command replays the chair in the README, official single-object index 8579 in `scene0651_02`. Clicks are simulated on the full scene. The first four are positive and the fifth is negative.

```bash
mkdir -p results
printf '%s\n' scene0329_01 > results/one-scene.txt
loc3d evaluate-task --config configs/tasks/mask3d.yaml \
  --checkpoint "$(loc3d download loc3d-mask3d-scannet-e600)" \
  --set data.val_split=results/one-scene.txt --output results/one-mask
loc3d evaluate-task --config configs/tasks/agile3d.yaml \
  --checkpoint "$(loc3d download loc3d-agile3d-scannet-e1100)" \
  --protocol so --object-index 8579 --output results/one-object
```

The archived episode reached 33.24%, 77.34% and 79.95% IoU after clicks 1, 3 and 5. Check `results/one-object/single_object/episodes/08579.json` for all 21 values, including the initial empty mask. A single scene or object is a functionality check. Report benchmark scores only for the complete validation set.

## Train and resume

Use the installed `loc3d` CLI from the source checkout. Set the data variables above and provide the encoder weights. Use a fresh output directory for each experiment. These commands stop after the first **full epoch** without shortening either schedule.

```bash
export LOC3D_BACKBONE_CHECKPOINT="$(loc3d download loc3d-encoder-e150)"
loc3d train --config configs/tasks/mask3d.yaml --output runs/mask3d --stop-after-epoch 1
loc3d train --config configs/tasks/agile3d.yaml --output runs/agile3d --stop-after-epoch 1
```

Check `metrics.jsonl`, `status.json` and the latest training checkpoints. Continue with the same data, output directory and optimizer configuration. Omit the stop flag for a full schedule. Resume only your own trusted training checkpoints, which include optimizer and scheduler state. Public inference exports cannot resume an optimizer.

```bash
loc3d train --config configs/tasks/mask3d.yaml --output runs/mask3d \
  --resume runs/mask3d/checkpoints/latest.pt
loc3d train --config configs/tasks/agile3d.yaml --output runs/agile3d \
  --resume runs/agile3d/checkpoints/checkpoint.pth
```

For a short pipeline test, use a separate directory and a five-scene split. Keep the same overrides on resume. The following example schedules one optimizer step before stopping.

```bash
mkdir -p results
head -n 5 configs/splits/scannet_train.txt > results/five.txt
head -n 1 configs/splits/scannet_val.txt > results/one.txt
loc3d train --config configs/tasks/mask3d.yaml --output runs/test-mask \
  --set data.train_split=results/five.txt --set data.val_split=results/one.txt \
  --stop-after-epoch 1
```

If a geometry check fails, compare PLY vertex counts and order before recomputing normals. Never reorder a mesh independently of its labels. For host-memory pressure, try `--set data.preload=false --set train.num_workers=0` for Mask3D or `--set runtime.num_workers=0` for AGILE3D. Keep the original batch size and schedule for comparable results. If resume refuses changed data or a mismatched scheduler, restore the original inputs and configuration and check the latest saved epoch.
