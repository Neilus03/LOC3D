# Explore your own point cloud

[Install LOC3D](installation.md), select a [model](models.md) and run on a GPU. The built-in studio has 86,069 points and two adjacent chairs. It is generated from primitives by [make_room.py](../examples/make_room.py). The original scene, colored surfaces and oriented normals are bundled in the wheel. This small synthetic example checks the pipeline. Use the [validation splits](evaluation.md) to measure accuracy.

## In the viewer

```bash
loc3d demo --example room --mode features
```

Open the printed loopback URL if a browser does not open. To run on a remote GPU host, add `--no-browser` and forward port 8765 over SSH from your computer. The process binds only to localhost. A single tab owns one scene and one cached model. Close with Ctrl+C.

- **Features** shows principal-component colors. Click a point to color every vertex by cosine similarity to that point. Warmer colors are more similar. Reset restores PCA.
- **Instances** shows class-agnostic queries above the confidence threshold. Overlaps are assigned to the highest-confidence query for display. Lower the threshold if the room appears gray.
- **Interactive** starts with the RGB scene. Choose foreground and click the target, then use background for unwanted regions. Undo removes the last click. Reset clears the selection. **Try clicks** replays the example sequence. A click identifies the original point and its voxel. The latest click wins if two clicks hit the same voxel.

Drag to orbit, Shift-drag to pan and scroll to zoom. The viewer may sample a preview, but the model runs on all vertices. Export NPZ saves the most recent prediction. Only open your own local files.

## Run without a browser

```bash
loc3d infer --example room --mode features --output results/features.npz
loc3d infer --example room --mode instances --threshold 0.25 --output results/instances.npz
loc3d infer --example room --mode interactive --output results/selection.npz
python examples/features.py
```

Each command creates a new file. Choose a different output path if one already exists. The [Python example](../examples/features.py) writes `features.npz` and checks that the query's similarity to itself is 1. Each archive includes a UTF-8 JSON `metadata` scalar with input digest and clicks. Read with `np.load(path, allow_pickle=False)`.

| Mode | Arrays |
| --- | --- |
| Features | `tokens` [V,72], `inverse` [N], `pca` [N,3] in uint8 RGB, and `similarity` [N] when queried |
| Instances | `labels` [N], `scores` [K], `instance_ids` [K], `packed_masks` [ceil(N/8),K], `mask_point_count` |
| Interactive | `labels` [N], `scores` and `instance_ids` per selected object. Label 0 is background. |

Here N counts original points, V counts occupied voxels and K counts retained queries. Recover overlapping boolean masks with `np.unpackbits(data["packed_masks"], axis=0, count=int(data["mask_point_count"]))`. If there are no retained queries, K can be zero.

## Input format

Supply positions in meters in a right-handed, Z-up frame. Preserve vertex order and orient the normals consistently. If you rotate the scene, rotate its normals too.

| Field | NPZ | PLY vertex properties |
| --- | --- | --- |
| XYZ | `points`, finite [N,3] | `x y z` |
| RGB | `colors`, uint8 [0,255] or float [0,1], [N,3] | `red green blue` |
| Normals | `normals`, unit vectors [N,3] | `nx ny nz` |
| Optional segments | `segments`, nonnegative integer [N] | `segment_id` |

The scene reader allows up to one million points and 128 MiB per file. The dedicated benchmark loaders have their own full-scene contracts. PLY faces do not replace normals. Missing segments trigger voxel pooling in the Mask3D demo. Benchmark scoring needs the provided ScanNet segments.

```bash
loc3d demo --input room.ply --mode interactive
loc3d infer --input room.npz --mode features --grid 0.02 --query 12 --output results/query.npz
loc3d infer --input room.ply --mode interactive --clicks clicks.json --output results/mask.npz
```

The click file contains an ordered JSON array. Indices are zero-based. A positive object ID starts or refines that object. Negative clicks indicate background.

```json
[{"point_index": 12, "object_id": 1}, {"point_index": 92, "positive": false}]
```

## Python

```python
import loc3d

scene = loc3d.room()  # or loc3d.load_scene("room.ply")
tokens, inverse = loc3d.encode(scene, grid_size=0.02)
features_in_point_order = tokens[inverse]
session = loc3d.Session(scene, "interactive")
clicks = loc3d.room_clicks()
first = session.predict(clicks[:1])
refined = session.predict(clicks)
assert len(refined["labels"]) == len(scene.points)
```

If a GPU runs out of memory, restart the viewer and try a smaller input or the 5 cm feature grid. Changing the grid changes the descriptors. Run the 2 cm retrieval protocol for comparison with the paper.

## Explore saved descriptors on CPU

After running the feature example above, you can compare the two chair points or assign the points to six clusters. These utilities operate on saved descriptors and do not load a model.

```bash
loc3d probe --features results/features.npz --method cosine --queries 43888,46024 --device cpu --output results/two-queries.npz
loc3d probe --features results/features.npz --method kmeans --k 6 --device cpu --output results/clusters.npz
```

The cosine result assigns each point to its most similar query. The cluster count is a user input. These exploratory assignments are independent of the benchmark protocols.
