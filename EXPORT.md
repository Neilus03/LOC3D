# Export interactive 3D rooms

The page's 3D explorer (`static/js/native.js`) renders measured scan points with WebGL. Each of the 26 scans behind the page's qualitative figures is exported once, with every experiment that uses it as a layer on the same display points. The exporter reads the archived inputs read-only, checks their digests and verifies every mask's vertex order against the scan before applying it.

## Rebuild the 3D explorer packages

Run on an Euler CPU node (4 cores, 32 GB is ample). The exporter refuses to write into an existing scan folder, so choose a new destination. `LOC3D_SITE` points at this checkout so the exporter can read the click records and gallery images it verifies against.

```bash
cd /cluster/home/nedela/nedela/projects/loc3d.github.io
module load stack/2024-06 gcc/12.2.0 python/3.12.8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LOC3D_SITE=$PWD
py=/cluster/work/igp_psr/nedela/litept-env/bin/python
"$py" -B tools/export_native.py ../loc3d-native-scenes            # all 26 scans
"$py" -B tools/export_native.py ../loc3d-native-scenes --scan scene0329_01   # one scan
"$py" -B tools/publish_native.py ../loc3d-native-scenes tools/native-site.json .
```

`publish_native.py` verifies the SHA-256 of every exported file and writes `static/native/`: a `catalog.json` with the cards of `tools/native-site.json` (room name, groups, dataset, thumbnail, entry mode) and one folder per scan. In its default public mode it drops `geometry/positions.u16` and `geometry/rgb.u8` for every scan whose dataset terms do not allow redistribution, keeping them only for Replica. A visitor with a licensed copy loads the official file named in the manifest; the browser checks the SHA-256 of its float32 coordinates against the manifest before using it. `--private` keeps all geometry for local testing on licensed machines; never publish a private tree.

| Scans | Dataset and terms | Geometry on the page |
| --- | --- | --- |
| frl_apartment_1 | [Replica Dataset Research Terms](https://github.com/facebookresearch/Replica-Dataset/blob/main/LICENSE): clause 1 permits publishing for non-commercial research or education | Published |
| 15 ScanNet v2 scenes | [ScanNet Terms of Use](https://kaldir.vc.in.tum.de/scannet/ScanNet_TOS.pdf), clause 4: access only for associates who first agree to the terms | Visitor's licensed `<scene>_vh_clean_2.ply` |
| 5 ScanNet++ scenes | [ScanNet++ Terms of Use](https://kaldir.vc.in.tum.de/scannetpp/static/scannetpp-terms-of-use.pdf), clause 4: no sharing beyond signed associates | Visitor's licensed `scans/mesh_aligned_0.05.ply` |
| 5 S3DIS rooms | [S3DIS / 2D-3D-S terms](http://buildingparser.stanford.edu/dataset.html): “I will not redistribute the dataset in any way and in any format.” | None: the exported points come from the preprocessed `coord.npy` copy, so there is no official file to verify against. Publishing needs written permission from the dataset authors |

## What the explorer shows

Display points are measured scan vertices, one per display voxel (at most 240,000 per scan); saved clicks and queries keep their exact vertices. Every display point stores its original vertex index and its native feature cell (2 cm for ScanNet, 5 cm for the cross-dataset gallery and Replica, as in the paper).

Descriptors are the frozen LOC3D epoch-150 features (checkpoint SHA-256 `bd11b9c1…`), the same 72-dimensional readout as the paper. For the browser they are projected onto the top 32 uncentered principal directions of the scan's displayed cells and stored as int8 with a per-dimension scale; the browser renormalizes and computes cosine similarity for any picked point. Each manifest records the measured fidelity on its scan (200 random query cells against all displayed cells: Pearson correlation, top-5 % overlap and second moment kept). Saved paper queries are stored as full-dimensional cosine scores. The paper's retrieval metrics always use the native descriptors.

Spherical k-means clusters come from each figure's saved foreground-only fit on L2-normalized native descriptors (Replica: a deterministic refit with the same protocol); each manifest records the fit's agreement with one spherical k-means update. Background is ID 0 and renders gray. Foreground clusters keep the paper's colors where the figure defines them (the teaser and the ScanNet gallery) and otherwise get distinct golden-ratio hues. The teaser's archived palette is stored in [0, 1] units and is converted to 8-bit once, in the exporter. Feature-PCA colors follow the scene's published protocol.

Fine-tuned Mask3D layers are the LOC3D + Mask3D predictions (600 epochs on ScanNet v2 train), filtered as in the paper (score ≥ 0.25, at least 100 vertices, greedy NMS at IoU 0.5, at most 20 masks). ScanNet++ and S3DIS rooms use the same checkpoint zero-shot. Each manifest records the checkpoint, protocol, prediction file digests and the vertex-order check. AGILE3D, parts and neighboring-chair layers replay the recorded clicks from the published click records.

## Rebuild the four private examples on CPU

These research exports (`tools/export_scene.py`) hold several encoders per room and are not loaded by the page. Run the following in an Euler CPU allocation. Each export writes a new directory and verifies its source files and frozen evaluation provenance. The destinations below are outside the site so the commands can run alongside the existing private examples.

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
  --output ../loc3d-room-exports/scene0568_00
```

To extract just a subset, add `--models loc3d segment3d pointins` to the command and choose a fresh destination. To regenerate the local scene for all eight encoders, use `--scene scene0423_01` and a new output directory, and choose a new output directory for it.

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

## What the research exports contain

Each real export uses frozen native descriptors with checkpoint identity and readout recorded per encoder. The free-camera display retains one measured vertex per display voxel. For S3DIS and ScanNet++, the display grid starts at 1.8 cm and adapts to stay within 150,000 points. Each sampled vertex keeps its measured RGB and its index into the original 5 cm feature grid. The saved query keeps its original vertex. ScanNet uses the paper’s original-vertex-to-native-2-cm mapping and a configurable display voxel size. In the film room, the clicked and neighboring chairs retain the exact original query vertices.

For S3DIS and ScanNet++, the exporter fits centered, unwhitened PCA once on the original 5 cm feature cells. Display vertices that share a cell use the same reduced descriptor and PCA color. The ScanNet exporters fit PCA on the displayed descriptors using the same point subset across encoders. The default is 24 components, stored as float16. PCA colours come from the first three components with independent 2nd–98th percentile channel scaling. The browser computes cosine similarity on the reduced vectors. In multi-query mode it takes the maximum over the selected points. The paper’s retrieval scores use the native descriptors. The colour scale in the browser saturates nonpositive scores at the low endpoint.

Spherical k-means uses normalized native descriptors and the annotated foreground. A native cell containing foreground participates once. Background vertices always receive ID zero and render gray. K equals the number of eligible annotated instances. Instance identities align cluster colours after fitting by Hungarian matching on foreground vertex IoU. The gallery and film exporters load the paper’s saved foreground-only assignments. The film exporter verifies every original vertex’s matched cluster ID against the film bundle. The retained/fresh ScanNet modes fit afresh with deterministic seeds for visualization.

The manifest gives scene ID, split, point counts, grid spacing, foreground counts, K, file paths, model readouts, checkpoint SHA-256 hashes and the explained variance ratio of each PCA component. Arrays use tightly packed little-endian, row-major storage. XYZ uses float32, colours use RGB8, reduced descriptors use float16, and instances and matched cluster IDs use uint16. Gallery-mode exports also store a uint32 feature-cell index per display vertex. Their manifest distinguishes the display point count from the feature-cell count. Each scene is capped at 150,000 display points and each binary at 50 MB.
