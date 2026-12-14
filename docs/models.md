# Models and verified downloads

The [registry](../src/loc3d/resources/models.json) is shared by the command, Python API and viewer. Each model is one tensor-only safetensors file. The task models include their fine-tuned backbones and trained decoders. They do not need a second download.

The [MIT license](../LICENSE.md) covers these three weight files and the original LOC3D code. See the [third-party notices](../THIRD_PARTY_NOTICES.md) for dataset, image and dependency terms.

## Download a model

After [installation](installation.md), choose a model by its ID. The CLI fetches a missing file from [GitHub Releases v1.0.0](https://github.com/Neilus03/LOC3D/releases/tag/v1.0.0), checks the byte count and SHA-256, and prints its absolute path. The viewer and Python API use the same cache and check the files on each load.

```bash
loc3d models
loc3d download loc3d-encoder-e150
loc3d download loc3d-mask3d-scannet-e600
loc3d download loc3d-agile3d-scannet-e1100
```

For a manual download, use the individual files below and the [SHA256SUMS manifest](https://github.com/Neilus03/LOC3D/releases/download/v1.0.0/SHA256SUMS). Keep the original filenames.

| Task | Weight file |
| --- | --- |
| Frozen features and retrieval | [loc3d-encoder-e150.safetensors](https://github.com/Neilus03/LOC3D/releases/download/v1.0.0/loc3d-encoder-e150.safetensors) |
| Automatic instance segmentation | [loc3d-mask3d-scannet-e600.safetensors](https://github.com/Neilus03/LOC3D/releases/download/v1.0.0/loc3d-mask3d-scannet-e600.safetensors) |
| Interactive segmentation | [loc3d-agile3d-scannet-e1100.safetensors](https://github.com/Neilus03/LOC3D/releases/download/v1.0.0/loc3d-agile3d-scannet-e1100.safetensors) |

## Offline use

The default cache is `$XDG_CACHE_HOME/loc3d/weights` or `~/.cache/loc3d/weights`. To use a different folder, set `LOC3D_WEIGHTS_DIR`. The `--directory` flag overrides the destination for a single command. Use `--source` to import a local file or an HTTPS mirror into an empty cache. Every source must match the registry.

On an offline host, copy the required files to a directory such as `$PWD/checkpoints`. Enable offline mode and verify the model you intend to use.

```bash
export LOC3D_WEIGHTS_DIR="$PWD/checkpoints"
export LOC3D_OFFLINE=1
loc3d download loc3d-encoder-e150 --offline
loc3d doctor --cpu
```

This flag controls the LOC3D model cache. Install dependencies and prepare any optional teacher models separately. Run `unset LOC3D_OFFLINE` to allow LOC3D downloads again. If verification fails, check the model ID, size and hash. Move any damaged file out of the cache before retrying. For a checkpoint from your own training run, use `loc3d evaluate-task` as shown in the [task guide](tasks.md).

## Input contract

All three models use XYZ coordinates in meters and a six-channel vector with unit-range RGB followed by oriented surface normals. Input order is significant. The [inference guide](inference.md) explains how to preserve point identity. The scores below are validation percentages. See the [evaluation protocols](evaluation.md) and [reference values](../reproduce/references.json).

## loc3d-encoder-e150

**LitePT-S\*** · [Structured3D, epoch 150](../configs/pretrain/structured3d.yaml) · 302 tensors · 64,002,976 bytes

Returns a native 72-D descriptor per occupied voxel and an index for each original point. Uses saved BatchNorm statistics. The retrieval grid is 2 cm. The viewer uses 5 cm for a faster preview. Frozen rAP@5 is 77.5 on ScanNet v2, 81.5 on S3DIS and 72.8 on ScanNet++.

```text
25177dd57ad37247109300f6e3bbf59f1d2f6af5c72e72576ba0669d85a1d231  loc3d-encoder-e150.safetensors
```

## loc3d-mask3d-scannet-e600

**LitePT-S\* + Mask3D** · [ScanNet v2, epoch 600](../configs/tasks/mask3d.yaml) · 397 tensors · 71,158,808 bytes

Predicts up to 100 class-agnostic object queries. The backbone and decoder were jointly fine-tuned for 600 epochs. Segment IDs are optional in the demo and required for benchmark scoring. The 5 cm model uses current-scene BatchNorm without buffer updates. Raw-query AP25, AP50 and AP are 89.40, 77.58 and 56.70.

```text
4ba37b4359a9b7808b4664998a3cfe365c1d08ff5e0d7999ece4d45fc238583d  loc3d-mask3d-scannet-e600.safetensors
```

## loc3d-agile3d-scannet-e1100

**LitePT-S\* + AGILE3D** · [ScanNet v2, epoch 1,100](../configs/tasks/agile3d.yaml) · 386 tensors · 69,848,120 bytes

Predicts one background channel and a channel per selected object. The backbone and decoder were jointly fine-tuned for 1,100 epochs. Use a 5 cm grid and current-scene BatchNorm without buffer updates. Multi-object IoU@5 and IoU@10 are 83.66 and 85.77. Single-object scores are 81.12 and 84.54.

```text
91f38f38ddd493519f763090aa5e44fec6401dbf359bca4305bfed5160a547e5  loc3d-agile3d-scannet-e1100.safetensors
```

Please [cite LOC3D](../CITATION.cff) when using the models. For questions, contact [nedela@ethz.ch](mailto:nedela@ethz.ch).
