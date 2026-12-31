# Frozen point retrieval

For custom checkpoints and the paper’s additional probes see [frozen feature evaluation](../reproduce/probes.md).

A set of positive clicks specifies one object. LOC3D scores each original point by the maximum cosine similarity to the clicked descriptors. This benchmark measures how well the ranking recovers the object. It uses no trained task decoder. A click trajectory here contains only positive clicks sampled from the target. For signed corrective clicks and mask IoU see [interactive segmentation](evaluation.md).

## Results to reproduce

These references come from the saved evaluation of the epoch-150 encoder. Scores are percentages except for the capped mean click count. The [evaluation settings](../configs/evaluation/retrieval.json) and [ordered validation splits](../src/loc3d/retrieval/scenes.json) give the corresponding machine-readable values.

| Split | Scenes | Objects | rAP@5 | rAP@10 | rAP@20 | cNoC80 | Hit80 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ScanNet v2 validation | 312 | 10,357 | 77.5 | 83.0 | 87.1 | 7.55 | 81.9 |
| S3DIS Area 5 | 68 | 2,348 | 81.5 | 86.7 | 90.4 | 5.89 | 89.2 |
| ScanNet++ validation | 50 | 5,303 | 72.8 | 77.9 | 81.8 | 9.72 | 66.2 |

## Set up one dataset

Follow [installation](installation.md). Use the original datasets under their respective access terms. The repository contains no scans. Pick a directory for the datasets you have access to.

```bash
export LOC3D_RETRIEVAL_ROOT="$HOME/data/loc3d-retrieval"
mkdir -p "$LOC3D_RETRIEVAL_ROOT"
```

The directory tree for all three datasets looks like this. Only the dataset being evaluated needs to exist. You can link the prepared folders to existing data.

```text
scannet/val/scene0423_01/
    coord.npy  color.npy  normal.npy  instance.npy
s3dis/Area_5/WC_1/
    coord.npy  color.npy  normal.npy  instance.npy
scannetpp/data/7b6477cb95/scans/
    mesh_aligned_0.05.ply  segments.json  segments_anno.json
```

**ScanNet v2.** Obtain the [ScanNet](https://github.com/ScanNet/ScanNet#scannet-data) validation scans. Each original directory contains the `_vh_clean_2.ply` mesh, `_vh_clean_2.0.010000.segs.json` segments and `.aggregation.json` annotations prefixed by the scene name. Prepare them with the command below, replacing the example source path. This computes mesh normals and keeps the mesh vertex order. It writes new scene directories and refuses to overwrite existing data. To try a single scene in an empty root, append `--scene scene0423_01`.

```bash
python -m loc3d.retrieval prepare --dataset scannet --source /path/to/scans
```

Existing Pointcept-style validation arrays can also be used directly. Keep zero-based raw object IDs including structural instances and `-1` for background. In `scene0217_00` each of 31 groups appears twice. Preparation verifies identical labels and segment sets and retains the later raw IDs 31–61. Relabeling objects can change the sampled queries.

**S3DIS.** Follow the [S3DIS access instructions](https://github.com/Pointcept/Pointcept#s3dis) and agree to the dataset terms before downloading [Pointcept’s `s3dis.tar.gz`](https://huggingface.co/datasets/Pointcept/s3dis-compressed/blob/main/s3dis.tar.gz). This version includes aligned rooms and normals. The reference archive has SHA-256 `ecddae85c5d0a53606d47c4859821e790072dfb771a3f0044eb958056eb71b1d`. Place the extracted `Area_5` directory under `s3dis/`. Use all 68 complete rooms with their original coordinates, row order, instance IDs and normals. Both array datasets use metre-scale XYZ, RGB and normals shaped `[N,3]` and integer instance IDs aligned with those rows.

**ScanNet++.** Use the [ScanNet++](https://scannetpp.mlsg.cit.tum.de/) data for the 50 scenes in `nvs_sem_val.txt` matching the packaged split. Link or place the original `data` directory under `scannetpp/`. The reader computes area-weighted normals from the 0.05 mesh, checks that segments follow vertex order, and preserves the independent raw masks in `segGroups`. Overlapping masks can each serve as targets. No semantic class filter is applied. Of 5,304 eligible targets, object 177 in `09c1414f1b` has only nine vertices. All five metrics use the same 5,303 targets that support twenty distinct clicks.

## Check inputs and run

First try one ScanNet scene. The first command only needs the CPU. It checks the ordered target and click identities against stored SHA-256 digests. The second requires the native CUDA environment and a verified encoder. See [models](models.md) for the weight cache and offline setup.

```bash
python -m loc3d.retrieval validate --dataset scannet --scene scene0423_01
loc3d evaluate --model loc3d-encoder-e150 --task retrieval \
  --dataset scannet --scene scene0423_01 --output results/retrieval
```

A successful one-scene result prints `"full_split": false`. For `scene0423_01`, check for 41,518 original points, six objects and 18 trials. The archived rAP@5 is 98.55% on this example. Full validation can resume from the same output directory. For each desired split, run the corresponding command.

```bash
loc3d evaluate --model loc3d-encoder-e150 --task retrieval --dataset scannet --output results/retrieval
loc3d evaluate --model loc3d-encoder-e150 --task retrieval --dataset s3dis --output results/retrieval
loc3d evaluate --model loc3d-encoder-e150 --task retrieval --dataset scannetpp --output results/retrieval
```

Each run stores `results/retrieval/<dataset>/scenes/<scene>.json` with ordered click indices, AP trajectories, input and weight hashes, elapsed time and peak allocated CUDA bytes. A full run produces `metrics.json` in the dataset directory. Verify `full_split`, scene count and object count before comparing scores. Use a new output folder when changing the environment, code, data or weights. Resume checks the input and weight hashes, protocol and click identities before reusing a completed scene.

Recompute the metrics on CPU from the saved AP trajectories. This step needs no scans or model weights.

```bash
python -m loc3d.retrieval score --dataset scannet --output results/retrieval
```

For multiple workers, run `python -m loc3d.retrieval evaluate --dataset scannet --output results/retrieval --shards 3 --shard 0` and assign shards 1 and 2 to separate workers with the same arguments. Each worker needs its own visible device and a distinct shard index. Run the score command after all workers finish. It rejects missing scenes and incomplete query sets. Saved validation trajectories across all datasets occupy approximately 33 MiB.

## Protocol details

- **Features.** Use uncapped scenes, native 72-channel descriptors at 2 cm and the pretrained running BatchNorm statistics. Center the horizontal bounding box and shift the lowest Z to zero. Use RGB divided by 255 and unit surface normals. Each voxel uses its first original vertex. The first four bytes of SHA-256 over `feature-segmentation-input:<scene>` seed the model's order shuffling. S3DIS scene names include the `Area_5/` prefix. The README's 5 cm PCA colors are for visualization.
- **Clicks.** Use three starts numbered 0–2 for every object. Select a distinct original target point on every step by taking the SHA-256 integer modulo the number of remaining indices in ascending order. The first key is `scene|objectId|start`. Append `|fixed-positive|step` for steps 2–20. All models share those indices. Multiple distinct clicks can occupy one cell.
- **Scoring.** Pool native tokens in the common 2 cm grid in proportion to the number of original vertices. Apply L2 normalization and use double precision for cosine similarity and AP. Rank every original point including background and clicked vertices. At each distinct score, multiply the increase in recall by precision after the entire tie group. Sum these terms to obtain rAP.
- **Aggregation.** For each start, record the first step at which rAP reaches 0.8. A miss contributes 20 to cNoC80 and zero to Hit80. Average the three starts per object and give every object equal weight across scenes.

If a query digest fails, check original point order, instance numbering and data version. If GPU memory runs out, run a single worker per device on a larger GPU. Cropping or capping scene points changes the benchmark. Different CUDA kernels can perturb close rankings. Compare the per-scene trajectories before interpreting small numerical differences.
