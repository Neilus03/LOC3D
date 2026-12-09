# Export interactive 3D rooms

The public gallery displays the paper’s rendered examples. The public free-camera viewer uses the Replica apartment from the supplementary film. The private preview also opens real 3D rooms with point descriptors. The private room catalog and coordinates are Git-ignored.

## Rebuild the benchmark camera views

The public turntables contain rendered raster images of 12 azimuths at two elevations for each verified scene. They keep scan coordinates and cross-view point maps on the cluster. RGB and all available readouts are projected using the same visibility buffer per angle. ScanNet gallery and teaser colors come from the saved foreground fits and their archived feature exports. For the two Mask3D scenes, the code checks the 600-epoch receipts and confirms the prediction vertices match the frozen-feature geometry before rendering side by side. Parts use the published mask arrays and click sequences. Pass the archived single-object replays to include the published AGILE3D five-click states.

```bash
module load stack/2024-06 gcc/12.2.0 python/3.12.8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
/cluster/work/igp_psr/nedela/litept-env/bin/python -B tools/export_orbits.py ../loc3d-orbit-renders \
  --agile-dir /cluster/scratch/nedela/loc3d-web-ft-clicks-y1s9htbo/cpu/agile3d
```

## Rebuild the Replica apartment

Run in the site directory with the Euler CPU environment. This reads the archived film inputs and checks their digests. It exports only measured display samples and PCA-reduced LOC3D features. Spherical k-means fits the native features of cells touching the film’s archived annotated foreground. The manifest records the foreground count, retained instance labels, frozen checkpoint and feature counts. Geometry and RGB are derived from the real scan under the [Replica Dataset Research Terms](https://github.com/facebookresearch/Replica-Dataset/blob/main/LICENSE).

```bash
module load stack/2024-06 gcc/12.2.0 python/3.12.8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
/cluster/work/igp_psr/nedela/litept-env/bin/python -B tools/export_replica.py ../loc3d-room-exports/frl_apartment_1
```

## Rebuild the four private examples on CPU

Run the following in an Euler CPU allocation. Each export writes a new directory and verifies its source files and frozen evaluation provenance. The destinations below are outside the site so the commands can run alongside the existing private examples.

```bash
cd /cluster/home/nedela/nedela/projects/loc3d.github.io
module load stack/2024-06 gcc/12.2.0 python/3.12.8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=/cluster/work/igp_psr/nedela/litept-env/bin/python

"$py" -B tools/export_scene.py --mode gallery --dataset s3dis --scene office_25 \
  --dimensions 24 --output ../loc3d-room-exports/office_25
"$py" -B tools/export_scene.py --mode gallery --dataset scannetpp --scene 5ee7c22ba0 \
  --dimensions 24 --output ../loc3d-room-exports/5ee7c22ba0
"$py" -B tools/export_scene.py --mode retained --scene scene0423_01 \
  --dimensions 24 --voxel 0.035 --output ../loc3d-room-exports/scene0423_01
"$py" -B tools/export_scene.py --mode film --scene scene0355_00 \
  --dimensions 24 --voxel 0.035 --output ../loc3d-room-exports/scene0355_00
```

| Scene | Source and protocol | Available encoders |
| --- | --- | --- |
| Office 25 | S3DIS Area 5, supplementary gallery, 5 cm | LOC3D |
| 5ee7c22ba0 | ScanNet++ validation, supplementary gallery, 5 cm | LOC3D |
| scene0423_01 | ScanNet v2 validation, frozen retrieval features at 2 cm | LOC3D, Utonia-S, Concerto-S, Sonata-S |
| scene0355_00 | ScanNet v2 validation, 2 cm film features and original foreground assignments | LOC3D, Utonia-S |

## Run all eight frozen forward passes

The project’s Euler environment already provides the GPU libraries and original evaluation implementations. Install Mosaic3D’s pinned type-annotation dependency into a separate user cache once on the login node. The exporter wrapper adds this directory to its own Python path. The two packages are already staged for the account used to prepare this page.

```bash
/cluster/work/igp_psr/nedela/litept-env/bin/python -m pip install --no-deps \
  --target "$HOME/.cache/loc3d-export-v1" jaxtyping==0.3.3 wadler-lindig==0.1.7
```

Within an existing Euler A100 or RTX 4090 allocation with access to the project work filesystem, run the following. The wrapper selects the project’s pointrope extension compiled for SM80 and SM86, matching the frozen evaluation runtime. The wrapper uses one visible GPU, loads encoders sequentially in isolated processes, and reads the original checkpoints. It verifies model state before and after inference. Model identities, readouts and checkpoint SHA-256 hashes are recorded per model. The temporary arrays and extracted source tree go to job-local storage.

```bash
cd /cluster/home/nedela/nedela/projects/loc3d.github.io
bash tools/export_euler.sh --scene scene0568_00 \
  --dimensions 24 --voxel 0.035 \
  --output static/scenes/scene0568_00
```

Serve the site and visit `./?scene=scene0568_00#rooms` to inspect that export. To extract just a subset, add `--models loc3d segment3d pointins` to the command and choose a fresh destination. To regenerate the local scene for all eight encoders, use `--scene scene0423_01` and a new output directory, then switch the viewer’s manifest to the completed export.

| Model ID | Frozen point-retrieval readout | Native channels |
| --- | --- | ---: |
| `loc3d` | Epoch 150, finest decoder stage before the projection head | 72 |
| `sonata` | Five concatenated native encoder stages | 992 |
| `concerto` | Five concatenated native encoder stages | 992 |
| `utonia` | Five concatenated native encoder stages | 972 |
| `pointins` | Five concatenated student encoder stages | 1,232 |
| `unscene3d` | Final Res16UNet34C backbone features | 96 |
| `mosaic3d` | Released ScanNet PPT point features | 768 |
| `segment3d` | Final Res16UNet34C backbone features, before the mask projection | 96 |

## What the viewer measures

Each real export uses frozen native descriptors with checkpoint identity and readout recorded per encoder. The free-camera display retains one measured vertex per display voxel. For S3DIS and ScanNet++, the display grid starts at 1.8 cm and adapts to stay within 150,000 points. Each sampled vertex keeps its measured RGB and its index into the original 5 cm feature grid. The saved query keeps its original vertex. ScanNet uses the paper’s original-vertex-to-native-2-cm mapping and a configurable display voxel size. In the film room, the clicked and neighboring chairs retain the exact original query vertices.

For S3DIS and ScanNet++, the exporter fits centered, unwhitened PCA once on the original 5 cm feature cells. Display vertices that share a cell use the same reduced descriptor and PCA color. The ScanNet exporters fit PCA on the displayed descriptors using the same point subset across encoders. The default is 24 components, stored as float16. PCA colours come from the first three components with independent 2nd–98th percentile channel scaling. The browser computes cosine similarity on the reduced vectors. In multi-query mode it takes the maximum over the selected points. The paper’s retrieval scores use the native descriptors. The colour scale in the browser saturates nonpositive scores at the low endpoint.

Spherical k-means uses normalized native descriptors and the annotated foreground. A native cell containing foreground participates once. Background vertices always receive ID zero and render gray. K equals the number of eligible annotated instances. Instance identities align cluster colours after fitting by Hungarian matching on foreground vertex IoU. The gallery and film exporters load the paper’s saved foreground-only assignments. The film exporter verifies every original vertex’s matched cluster ID against the film bundle. The retained/fresh ScanNet modes fit afresh with deterministic seeds for visualization.

The manifest gives scene ID, split, point counts, grid spacing, foreground counts, K, file paths, model readouts, checkpoint SHA-256 hashes and the explained variance ratio of each PCA component. Arrays use tightly packed little-endian, row-major storage. XYZ uses float32, colours use RGB8, reduced descriptors use float16, and instances and matched cluster IDs use uint16. Gallery-mode exports also store a uint32 feature-cell index per display vertex. Their manifest distinguishes the display point count from the feature-cell count. Each scene is capped at 150,000 display points and each binary at 50 MB.

For a private build, put the export in `static/scenes/<scene-id>/`. Set the viewer element’s `data-manifest` to a relative path to its `manifest.json`. An optional `data-rooms="static/scenes/rooms.json"` exposes several rooms. The catalog contains a `rooms` array with `id`, `name` and `manifest` for each entry. Manifest paths in the catalog are relative to the catalog.
