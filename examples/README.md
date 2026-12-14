# Example room

The [studio generator](make_room.py) creates a deterministic room from boxes and sampled surfaces. It requires only NumPy. The installed inputs are [room.npz](../src/loc3d/resources/room.npz) and [clicks.json](../src/loc3d/resources/clicks.json). A foreground query starts on the teal chair. A negative point on the orange chair and another positive point on the seat refine the selection.

Run [features.py](features.py) with the verified encoder available. The 5 cm example has 86,069 points and 27,802 occupied voxels. Expect a `(27802, 72)` float32 descriptor array and a cosine similarity of approximately one at the query. The direct [CLI examples](../docs/inference.md#run-without-a-browser) also exercise Mask3D and AGILE3D. All prediction arrays are aligned with the original 86,069 points. Visual quality on this geometric example is independent of the benchmark metrics.
