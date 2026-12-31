# Comparison encoders

These runs are optional. The three LOC3D checkpoints have no dependency on other pretrained models. Use the [student environment](../docs/installation.md), a separate source checkout for each encoder and the original weights under their respective terms. The loaders check the file SHA-256 and load the required backbone tensors strictly.

| `--comparison` | Feature width | Frozen features | Training and transfer |
| --- | ---: | --- | --- |
| `sonata` | 992 | Tables 1, 11 | Joint, Tables 2–3 and Figure 7 |
| `concerto` | 992 | Tables 1, 11 | Joint, Tables 2–3 and Figure 7 |
| `utonia` | 972 | Tables 1, 10, 11 | Joint and frozen, Tables 2–3. Frozen, Tables 12 and 14. Joint, Figure 7 |
| `segment3d` | 96 | Tables 1, 10, 11 | Frozen, Tables 2–3 and 12. Frozen and joint, Table 4 |
| `mosaic3d` | 768 | Table 1 | Frozen, Table 3 |
| `unscene3d` | 96 | Table 1 | |
| `pointins` | 1,232 | Tables 1, 11 | |

## Obtain the selected model

The [source list](../src/loc3d/runtime/assets/sources.lock.json) gives exact commits. The root variable points to the checkout containing the upstream package. Keep the variables set for training and evaluation. Use trusted upstream code and checkpoints. Never merge different upstream repositories into the LOC3D package.

**Sonata-S, Concerto-S and Utonia-S.** Pick one method. The dependency command expects a new destination. The [weight list](../src/loc3d/runtime/assets/weights.lock.json) gives URLs and checksums for offline use.

```bash
method=utonia
loc3d prepare --action dependencies --source "$method" --destination ".deps/$method"
loc3d prepare --action weights --weight "${method}_small" --output "weights/${method}_small.pth"
export "LOC3D_${method^^}_ROOT=$PWD/.deps/$method"
export "LOC3D_${method^^}_CHECKPOINT=$PWD/weights/${method}_small.pth"
```

**Segment3D, UnScene3D and Mosaic3D.** Download the relevant [Segment3D demo checkpoint](https://drive.google.com/file/d/1Swq9d7rjV2Q1lTuXiKh1z0OZPt9V4sgO/view), [UnScene3D DINO + CSC self-training round 3](https://kaldir.vc.in.tum.de/unscene3d/checkpoints/unscene3d_DINO_CSC_self_train_3.zip) or [Mosaic3D ScanNet-only model](https://huggingface.co/junhalee/Mosaic3D/tree/main). Set the paths below for the chosen method. The two Lightning checkpoints contain serialized configuration and optimizer objects. The [adapter](../src/loc3d/models/sparse_comparison.py) accepts only the original files.

```bash
method=segment3d
loc3d prepare --action dependencies --source "$method" --destination ".deps/$method"
export "LOC3D_${method^^}_ROOT=$PWD/.deps/$method"
export LOC3D_SEGMENT3D_CHECKPOINT="$PWD/weights/segment3d.ckpt"
export LOC3D_UNSCENE3D_CHECKPOINT="$PWD/weights/unscene3d/last.ckpt"
export LOC3D_MOSAIC3D_CHECKPOINT="$PWD/weights/sc.ckpt"
```

For Mosaic3D install `python -m pip install jaxtyping==0.3.3 wadler-lindig==0.1.7`. This enables its PyTorch coordinate indexing implementation.

Segment3D and UnScene3D need MinkowskiEngine and OmegaConf. Build once with CUDA 12.4, GCC 12 and OpenBLAS development headers. The [patch](../src/loc3d/runtime/assets/minkowski-cuda124.patch) supplies missing Thrust headers, preserves the sparse map deleter and disables upstream removal of existing installations. Adjust the architecture to your GPU.

```bash
python -m pip install 'omegaconf==2.3.0'
loc3d prepare --action dependencies --source minkowski --destination .deps/MinkowskiEngine
export TORCH_CUDA_ARCH_LIST='8.0;8.6;8.9'
(cd .deps/MinkowskiEngine && MAX_JOBS=3 python setup.py build_ext --inplace --force_cuda --blas=openblas)
export PYTHONPATH="$PWD/.deps/MinkowskiEngine${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import MinkowskiEngine'
```

**PointINS.** The [PointINS](https://arxiv.org/abs/2603.25165) comparison uses a separate PTv3 plugin and indoor multi-dataset student checkpoint. Obtain these two files from the authors. The standard Pointcept source supplies the remaining modules. Use the plugin file in place without modifying Pointcept. The [loader](../src/loc3d/probes/comparisons.py) checks both hashes and selects `student.backbone.`.

```bash
loc3d prepare --action dependencies --source pointcept --destination .deps/Pointcept
export LOC3D_POINTINS_ROOT="$PWD/.deps/Pointcept"
export LOC3D_POINTINS_PLUGIN="$PWD/pointins_plugin/pointcept/models/point_transformer_v3/point_transformer_v3m1_base.py"
export LOC3D_POINTINS_CHECKPOINT="$PWD/weights/model_last_pointins_indoor_multi.pth"
```

If you already prepared Pointcept for [Table 13](semantic.md), reuse that checkout.

## Frozen features

Use the [same prepared data and clicks](probes.md) for each encoder. Replace `--weights "$encoder"` with `--comparison "$method"` and change the output folder. For instance, after setting the variables above, the following runs one Table 1 row.

```bash
python -m loc3d.probes.benchmark retrieval --dataset scannet \
  --root "$LOC3D_RETRIEVAL_ROOT" --comparison "$method" --output "results/$method"
python reproduce/paper.py "1/scannet/$method" "results/$method/scannet/retrieval/metrics.json"
```

Retrieval uses 2 cm single-scene inference. The PTv3 comparisons concatenate all five stages through the native inverse maps. Segment3D and UnScene3D use their respective color normalization and sparse quantization. Mosaic3D uses its ScanNet condition and native color pooling. All methods pool native tokens into common cells using original vertex multiplicities.

For Sonata-S, Concerto-S and Utonia-S, keep the NumPy build and CPU instruction set consistent across scenes. The native `GridSample` transform sorts equal voxel keys before picking a point with a fixed seed. With NumPy 2.4.3 on an AMD EPYC 9654, the default sort reproduced the archived point selections in all 118 ScanNet++ and S3DIS scenes. In a four-scene test, disabling AVX-512 on that CPU changed 242,490 of 390,622 selections, even though the voxel assignments and random draws stayed identical. Record `numpy.show_runtime()` with your results and use a fresh output folder after changing environments.

The Table 1 scorer groups up to eight click sequences per cosine product on ScanNet. On S3DIS and ScanNet++ it scores one sequence at a time for Segment3D, UnScene3D and Mosaic3D, and up to four for the other encoders. With `--features`, add `--query-batch-size 1` for those six runs. The `--comparison` commands select the correct sizes automatically.

The original scorer also starts a new batch whenever adding a query would make the largest target size times the query count exceed 1,500,000 points. This preserves the matrix shapes that can affect rounding and the order of nearly tied scores. Use a fresh output folder for S3DIS and ScanNet++ if you ran the earlier fixed-size implementation.

PointINS still permutes serialization orders inside its pooling layers. On ScanNet, Table 1 used seed `20261110` before construction. The first scene ran separately and was reused. Each subsequent scene consumed four CPU permutations per forward, first at 2 cm and then at 5 cm for clustering. The loader reconstructs these states in split order so `--scene` and restarts agree with a complete run. On S3DIS and ScanNet++ it seeds each scene independently using the low 32 bits of the first eight SHA-256 bytes of `pointins-cross-v1|<dataset>|<scene>|0.02` (big endian, bare scene name). Use a fresh output folder for PointINS retrieval if you ran the earlier generic seeding recipe.

**Precomputed inputs.** To run in separate environments, use `--features DIR` in place of the encoder option. Supply `DIR/<scene>.npz` for each scene, exactly one model per directory. For S3DIS use the room name without the Area 5 prefix. No pickled arrays are accepted.

```python
import numpy as np

np.savez_compressed(
    path,
    model_id=np.array(checkpoint_id),    # Same string for the entire split
    xyz=original_xyz,                    # [N, 3] raw coordinates in original order
    features=native_descriptors,         # [V, D] finite, before common-cell pooling
    inverse=original_to_native,          # [N] integer indices in [0, V)
)
```

## Task heads

Use the [Table 2 budget command](scannet.md#limited-supervision) with the `method` and `mode` columns above. For Table 3 the following example trains a frozen model. For joint training set `mode=joint`. Use `mask3d_curve.yaml` or `agile3d_curve.yaml` with the joint models to measure [Figure 7](scannet.md#learning-curves).

```bash
mode=frozen
args=(--config configs/tasks/mask3d.yaml --comparison "$method")
if [[ "$mode" == frozen ]]; then
  args+=(--set initialization.freeze_backbone=true --set eval.backbone_batchnorm_policy=eval)
fi
run="$method/$mode/mask3d"
loc3d train "${args[@]}" --output "runs/$run"
loc3d evaluate-task "${args[@]}" --checkpoint "runs/$run/checkpoints/latest.pt" \
  --output "results/$run"
python reproduce/paper.py "3/$method/$mode" "results/$run/evaluation_epoch_0600.json"
```

Downstream models use the matched 5 cm grid and fresh task decoder. Only its input projections change to fit each encoder. PTv3 supplies native coarser memories. The sparse convolution encoders run separately per scene. Mask3D receives their final descriptors, mean-pooled over points on the shared grid and over children on each successive coarser grid.

For [Table 4](transfer.md#indoor-training), add `--comparison segment3d` to the transfer command. For [Table 12](transfer.md#zero-shot-interaction), add `--comparison segment3d` or `--comparison utonia` and use the same method’s frozen 5% ScanNet checkpoint. For [Table 14](transfer.md#kitti-360), add `--comparison utonia`. Remove any explicit `--backbone` argument. Give each method a separate output folder and choose its row in [paper.csv](paper.csv).
