# Reproduce the validation results

The [paper experiment index](../reproduce/README.md) maps every table to its training inputs, commands and reference values.

These are reference values from the original runs. [Machine-readable references](../reproduce/references.json) use percentage points except for click counts. The main models are evaluated without training. Prepare [retrieval inputs](retrieval.md) or [ScanNet task inputs](tasks.md) and follow the [installation checks](installation.md) first.

## Frozen point retrieval

```bash
loc3d evaluate --model loc3d-encoder-e150 --dataset scannet --task retrieval --scene scene0423_01 --output results/check
for dataset in scannet s3dis scannetpp; do
  loc3d evaluate --model loc3d-encoder-e150 --dataset "$dataset" --task retrieval --output results/retrieval
done
```

| Validation split | Scenes | Objects | rAP@5 | rAP@10 | rAP@20 | cNoC80 ↓ | Hit80 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ScanNet v2 | 312 | 10,357 | 77.48 | 83.02 | 87.11 | 7.55 | 81.85 |
| S3DIS Area 5 | 68 | 2,348 | 81.53 | 86.70 | 90.40 | 5.89 | 89.24 |
| ScanNet++ | 50 | 5,303 | 72.78 | 77.87 | 81.78 | 9.72 | 66.23 |

The frozen encoder uses all points, saved BatchNorm statistics and 2 cm voxels. Each object has three shared query starts. Score vertices by maximum cosine similarity over clicks, keep ties together and include the clicks in the AP computation. Average the three trials within each object, then average objects. See [retrieval](retrieval.md) for the 20-click cohort, input checks, outputs and rescoring. A single scene is a diagnostic.

## ScanNet v2 fine-tuning

```bash
loc3d evaluate --model loc3d-mask3d-scannet-e600 --dataset scannet --output results/mask3d
loc3d evaluate --model loc3d-agile3d-scannet-e1100 --dataset scannet --protocol multi-object --output results/multi
loc3d evaluate --model loc3d-agile3d-scannet-e1100 --dataset scannet --protocol single-object --output results/single
```

Each command writes an evaluation JSON record. [Check a single scene or the README chair](tasks.md#quick-checks) before running the full splits.

| Final checkpoint | Coverage | Validation reference |
| --- | --- | --- |
| LOC3D + Mask3D, epoch 600 | 312 scenes | AP25 89.40 · AP50 77.58 · AP 56.70 |
| LOC3D + AGILE3D, epoch 1,100 | 312 scenes | Multi-object IoU@5 83.66 · IoU@10 85.77 |
| Same AGILE3D model | 10,357 objects | Single-object IoU@5 81.12 · IoU@10 84.54 |

Use the raw class-agnostic query scores for Mask3D. See [validation order and GPU results](tasks.md#matching-the-final-mask3d-validation) when comparing AP across machines. The viewer's confidence slider and exclusive colors do not enter AP. The interactive protocols simulate signed clicks. They use a separate decoder and normalization policy from frozen retrieval.

## Compare a run

Record the package version, model and input hashes, ordered split, command, device, seed, runtime, counts and summary. Compare coverage before comparing rounded table entries. If results differ, repeat the same command to a fresh output directory to measure numerical variation. First check vertex order, color scaling, oriented normals, click identities, grid size and BatchNorm. A changed split invalidates a direct comparison.

The main recipes cover the three LOC3D models above. Baseline training, semantic classifiers, part probes and separate diagnostic analyses require their own assets and environments. No additional trained models are included.

Use [the comparison tool](../reproduce/README.md) to check saved reports against the registered checkpoints and the expected evaluation cohorts.
