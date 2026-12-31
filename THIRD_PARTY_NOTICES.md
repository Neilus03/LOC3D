# Third-party notices

## License scope

The [MIT License](LICENSE.md) covers the original LOC3D code and the three LOC3D model
weight files distributed with [version 1.0.0](https://github.com/Neilus03/LOC3D/releases/tag/v1.0.0).

- `loc3d-encoder-e150.safetensors`
- `loc3d-mask3d-scannet-e600.safetensors`
- `loc3d-agile3d-scannet-e1100.safetensors`

This grant excludes datasets, images and illustrations. Third-party software
and third-party weights retain their own terms.

## Included code

| Upstream project | Adapted components | Copyright and license |
| --- | --- | --- |
| [AGILE3D](https://github.com/ywyue/AGILE3D/tree/b73638da41edbabe52a1b578d52ddeb8fa552173) | [Data loaders, click simulation, quantization and evaluation](src/loc3d/tasks/agile3d/protocol/) and [PyTorch click decoder](src/loc3d/evaluation/agile3d_decoder.py) | © 2024 Yuanwen Yue · [MIT](third_party/AGILE3D.LICENSE) |
| [Mask3D](https://github.com/JonasSchult/Mask3D) | [Decoder, losses and segment processing](src/loc3d/tasks/mask3d/) | © 2022 Jonas Schult · [MIT](third_party/Mask3D.LICENSE) |
| [LitePT](https://github.com/Neilus03/LitePT/tree/055c3fa4285a4feef679cffa69c9542e8b09e922) | Mesh normal preparation and [runtime patch](src/loc3d/runtime/assets/litept-runtime.patch) | © 2025 Photogrammetry and Remote Sensing Lab · [MIT](third_party/LitePT.LICENSE) |
| [MinkowskiEngine](https://github.com/NVIDIA/MinkowskiEngine/tree/02fc608bea4c0549b0a7b00ca1bf15dee4a0b228) | [Optional CUDA 12.4 build patch](src/loc3d/runtime/assets/minkowski-cuda124.patch) | © 2020 NVIDIA Corporation, © 2018–2020 Chris Choy · [MIT](third_party/MinkowskiEngine.LICENSE) |

Keep the corresponding copyright and permission notices with redistributed copies or substantial portions of these components.

## External software and weights

The [source manifest](src/loc3d/runtime/assets/sources.lock.json) pins the upstream revisions. The [external weight manifest](src/loc3d/runtime/assets/weights.lock.json) lists the models available through the weights command. For other external inputs, see the [comparison sources and file checks](reproduce/comparisons.md) and [semantic labeling guide](reproduce/semantic.md).

| Source revision | External model weights |
| --- | --- |
| [Concerto](https://github.com/Pointcept/Concerto/tree/5b41117160cdd92c3538be1911277b17e7ef5871) | [Concerto Small](https://huggingface.co/Pointcept/Concerto) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| [Sonata](https://github.com/facebookresearch/sonata/tree/18c09ff8d713494f78a8213792262b910977a65d) | [Sonata Small](https://huggingface.co/facebook/sonata) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| [Utonia](https://github.com/Pointcept/Utonia/tree/de1f9deef4ee65e508d74347f8d0eb848d878abb) | [Utonia Small](https://huggingface.co/Pointcept/Utonia) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| [SAM 2](https://github.com/facebookresearch/sam2/tree/2b90b9f5ceec907a1c18123530e92e794ad901a4) | SAM 2.1 Hiera Large · [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) |

The installer obtains LitePT separately. PyTorch, NumPy, SciPy, OpenCV, Pillow, imageio, plyfile, Open3D, spconv, FlashAttention, torch-scatter, torch-cluster, PointROPE and pointops also retain their respective licenses.

## Data and illustrations

The [LOC3D project](https://neilus03.github.io/LOC3D/) illustrations in the README show ScanNet v2 geometry in the armchair, facing sofas and interactive chair examples. The seat and whole-chair example uses Structured3D. The LOC3D license grants no rights to datasets or illustrations. Consult the respective providers for access, attribution and redistribution terms.

- [ScanNet v2](https://github.com/ScanNet/ScanNet#scannet-data) and the [AGILE3D benchmark](https://github.com/ywyue/AGILE3D/tree/b73638da41edbabe52a1b578d52ddeb8fa552173/benchmark)
- [Structured3D](https://structured3d-dataset.org/)
- [Stanford 3D Indoor Semantics Dataset (S3DIS)](http://buildingparser.stanford.edu/)
- [ScanNet++](https://kaldir.vc.in.tum.de/scannetpp/)
- [Articulate3D](https://insait-institute.github.io/articulate3d.github.io/)
- [KITTI-360](https://www.cvlibs.net/datasets/kitti-360/)

The [bundled room generator](examples/make_room.py) builds the demo scene from geometric primitives without scan data. The benchmark datasets, proposal caches and query records are obtained or generated separately.

Cite [LOC3D](CITATION.cff) and the original projects and datasets you use. For questions, contact [nedela@ethz.ch](mailto:nedela@ethz.ch).
