# LOC3D project page

[Project page](https://neilus03.github.io/LOC3D/) · [Code and weights](https://github.com/Neilus03/LOC3D) · [Reproduce the paper](https://github.com/Neilus03/LOC3D/tree/main/reproduce) · [Software citation](https://github.com/Neilus03/LOC3D/blob/main/CITATION.cff)

This branch serves the static LOC3D project page. To preview locally, run
`python3 -m http.server 8000 --bind 127.0.0.1` from this directory and open
[the local site](http://127.0.0.1:8000/). Keep `.nojekyll` at the root.

## Explore the results

The WebGL viewer loads the scene geometry and model outputs directly. Select one of the 26 rooms to explore its features.

The viewer uses 32-dimensional quantized features for live similarity queries and the original 72-dimensional descriptors for the saved queries. The scene manifests record the grid size, algorithms, coordinate hashes and data sources. The video describes the Replica sequence at 2:18 as spherical k-means. It uses mini-batch k-means on normalized foreground features.

## Credits

The layout and interactions draw on [Register Any Point](https://register-any-point.github.io/), [SpaceFlow](https://spaceflow3d.github.io/) and [MultiMAE](https://multimae.epfl.ch/). The self-hosted Inter typeface uses the [SIL Open Font License](static/fonts/inter-OFL.txt).

The datasets retain their respective terms. See [Structured3D](https://structured3d-dataset.org/), [ScanNet](https://github.com/ScanNet/ScanNet#scannet-data), [ScanNet++](https://scannetpp.mlsg.cit.tum.de/scannetpp/), [S3DIS access instructions](https://github.com/Pointcept/Pointcept#s3dis) and [Replica](https://github.com/facebookresearch/Replica-Dataset/blob/main/LICENSE). Please cite the relevant dataset authors when using their work.

Contact [Neil de la Fuente](mailto:nedela@ethz.ch).
