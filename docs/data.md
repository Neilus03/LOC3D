# Preparing data

Use the [installation guide](installation.md) first. Run these commands from the checkout root in Bash with the student environment active. Keep the original data local and follow each provider's access terms.

| Goal | What to prepare |
| --- | --- |
| Try the viewer or run your own cloud | Use the bundled room, or bring an RGB point cloud with normals. See [inference](inference.md). |
| Evaluate frozen descriptors | Follow [retrieval](retrieval.md) for ScanNet v2, S3DIS or ScanNet++. Only prepare the datasets you want to evaluate. |
| Train or evaluate Mask3D and AGILE3D | Follow [ScanNet tasks](tasks.md). The training sets contain 1,201 and 1,200 scenes respectively. Both validation sets contain 312 scenes. |
| Pretrain the encoder from scratch | Follow the Structured3D recipe below. Only this workflow requires SAM 2.1. |

## 1. Get the Structured3D perspective images

Request access to [Structured3D](https://structured3d-dataset.org/). Download the **full perspective** ZIPs to `data/structured3d/raw/`. Keep the original ZIP names and directory structure. The pipeline uses the RGB, depth, pose and albedo files. It does not require instance labels or bounding boxes.

The original run used about 210 GiB of raw archives. The prepared training files took about 109 GB, and the archived 2D masks took about 2.49 GB. Allow additional space for intermediate geometry, fixed evaluation, teacher weights and checkpoints. Change `D` below to use a larger volume.

```bash
export D="$PWD/data/structured3d"
export LOC3D_SOURCE_ROOT="$D/packs"
export LOC3D_SOURCE_AUDIT="$D/source-audit.json"
export LOC3D_CODE_MANIFEST="$D/code.json"
export LOC3D_FIXED_EVAL="$D/fixed_eval"
for part in {00..08} {10..17}
do
  test -r "$D/raw/Structured3D_perspective_full_${part}.zip" || echo "Missing archive $part"
done
```

Check that no archives are missing before proceeding. The 17 archive suffixes above follow the release split. The [ordered split lists](../configs/splits) specify 3,256 scenes in total, 2,930 for training and 326 for validation.

## 2. Reconstruct scene geometry

```bash
loc3d prepare --action geometry \
  --scene-ids-file configs/splits/structured3d_all.txt \
  --raw-zips-dir "$D/raw" --output-root "$D/geometry"
```

This fuses depth in metres using per-frame camera parameters. A 2 cm grid keeps the first point and its RGB for each occupied voxel. RGB values are stored as float32 in [0, 1]. The cross product of neighbouring backprojected depth samples gives a surface normal for each pixel before voxel selection. The same representative supplies the normal, with a 5 cm nearest-point alignment bound when floating-point rounding changes the voxel set. Each `geometry/scene_*/` directory contains `points.npy`, `colors.npy`, `normals.npy`, `crop_indices.npy` and a hashed `source_manifest.json`. Keep their order intact. Projection uses the same local Y-up frame as the poses. The [calibration code](../src/loc3d/source/datasets/structured3d/reader.py) pins the two observed float32 focal-length pairs for the standard 1280 × 720 view. The geometry and mask projection passes differed by one rounding step, enough to change some pixel indices. The training loader rotates positions and normals to Z-up together.

For a small check, use `head -n 1 configs/splits/structured3d_all.txt > "$D/one.txt"` and pass that file to both geometry and mask generation. Give the small run a separate report path. The final coverage checks require the complete split.

## 3. Generate and project SAM 2.1 masks

Use a separate Python 3.12 environment for [SAM 2](https://github.com/facebookresearch/sam2). The student install stays active in the shell. The preparation commands fetch a pinned upstream commit and verify the SHA-256 of the Hiera Large checkpoint.

```bash
loc3d prepare --action dependencies --source sam2 --destination "$D/SAM2"
loc3d prepare --action weights --weight sam2_1_hiera_large \
  --output "$D/sam2.1_hiera_large.pt"
python3.12 -m venv .venv-sam2
.venv-sam2/bin/python -m pip install -r environment/teacher.txt
.venv-sam2/bin/python -m pip install --no-build-isolation -e "$D/SAM2"
.venv-sam2/bin/python scripts/prepare_data.py --action sam2 \
  --scene-ids-file configs/splits/structured3d_all.txt \
  --raw-zips-dir "$D/raw" --reference-source-root "$D/geometry" \
  --annotation-root "$D/annotations" --pack-root "$LOC3D_SOURCE_ROOT" \
  --sam2-root "$D/SAM2" --checkpoint "$D/sam2.1_hiera_large.pt" \
  --worker-label export01 --report "$D/export.json"
```

The teacher uses a 32 × 32 prompt grid, 64 points per batch, predicted IoU threshold 0.8, stability threshold 0.95 and box NMS threshold 0.7. It uses `rgb_rawlight.png` and falls back to albedo when at least 99% of pixels have all three channels at 250 or higher. A doubly saturated view contributes no supervision.

Each mask remains local to its image. Projection keeps overlapping memberships, including both a chair and its seat. The sampler chooses which mask defines each pair during training. A visible point outside every mask is unknown, as is an unseen point. The exporter stores the projected memberships in `packs/scene_*/sam2_projection_cache.npz` alongside the geometry and a scene manifest.

## 4. Check coverage and freeze the validation samples

Run these commands with the student environment. Pass all 326 validation scenes to `fixed-eval`. Its admission step tests whether each scene supplies enough valid points, then writes the selected pairs once. The [322-scene list](../configs/splits/structured3d_fixed_eval.txt) is the expected result.

```bash
loc3d prepare --action sam2-seal \
  --scene-ids-file configs/splits/structured3d_all.txt \
  --pack-root "$LOC3D_SOURCE_ROOT" --label loc3d --verify-cache-hashes \
  --output "$D/dataset.json"
loc3d prepare --action seal --source-root "$LOC3D_SOURCE_ROOT" \
  --train-split configs/splits/structured3d_train.txt \
  --holdout-split configs/splits/structured3d_val.txt \
  --output "$LOC3D_SOURCE_AUDIT"
loc3d prepare --action fixed-eval --teacher sam2 --grid-size 0.02 \
  --source-root "$LOC3D_SOURCE_ROOT" --holdout-split configs/splits/structured3d_val.txt \
  --pretraining-contract configs/pretrain/structured3d.yaml --output "$LOC3D_FIXED_EVAL"
loc3d prepare --action verify-structured3d --dataset "$D/dataset.json" \
  --audit "$LOC3D_SOURCE_AUDIT" --fixed-eval "$LOC3D_FIXED_EVAL" \
  --output "$D/parity.json"
loc3d prepare --action code-record --output "$LOC3D_CODE_MANIFEST"
```

Look for `"passed": true` in `parity.json`. The [reference](../configs/datasets/structured3d.json) includes split order and hashes, teacher settings, 2,006,971,802 fused points, 78,009 physical frames, 61,558 training supervision frames and 2,915,540 projected training proposals. This check compares coverage and validates local file identities. Matching counts alone cannot establish pointwise equality between two independently generated mask sets.

## Troubleshooting

- If geometry fails, check that each ZIP contains `Structured3D/scene_*/2D_rendering/`. Use the full perspective variant and keep the original archives compressed.
- Reuse the pinned teacher checkout on a retry. When splitting a long export across workers, give each a disjoint scene file and separate report. Keep settings fixed across workers.
- A changed teacher, corrupt cache or different scene order can alter the validation set. Inspect `parity.json`, `fixed_eval_admission.json` and individual manifests before starting a reference run. Use separate directories for a changed recipe.
- The code record binds the installed package to the checkout, including configs and scripts. If it changes, save a new record for a new experiment and preserve the original for resume.

Continue with [pretraining and export](training.md).
