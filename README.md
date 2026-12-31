<h1 align="center">LOC3D<br>Learning Object-Centric 3D Representations<br>from 2D Mask Relations</h1>

<p align="center"><a href="https://neilus03.github.io/">Neil de la Fuente</a><sup>1</sup> · <a href="https://ywyue.github.io/">Yuanwen Yue</a><sup>1,†</sup> · <a href="https://juliuserbach.github.io/">Julius Erbach</a><sup>1,2,†</sup> · <a href="https://janericlenssen.github.io/">Jan Eric Lenssen</a><sup>2,3</sup> · <a href="https://prs.igp.ethz.ch/group/people/person-detail.schindler.html">Konrad Schindler</a><sup>1</sup></p>

<p align="center"><sup>1</sup> ETH Zürich &nbsp; <sup>2</sup> Max Planck Institute for Informatics &nbsp; <sup>3</sup>&nbsp;Saarland&nbsp;University<br><sup>†</sup> Equal supervision</p>

<p align="center">
  <a href="https://neilus03.github.io/LOC3D/">Project page</a> ·
  <a href="https://neilus03.github.io/LOC3D/#rooms">3D viewer</a> ·
  <a href="https://neilus03.github.io/LOC3D/#video">Video</a> ·
  <a href="#pretrained-models">Weights</a> ·
  <a href="#training-and-evaluation">Training</a> ·
  <a href="reproduce/README.md">Paper experiments</a>
</p>

<p align="center">
  <a href="https://neilus03.github.io/LOC3D/#rooms"><img src="docs/assets/readme/rgb.webp" width="32%" alt="ScanNet room with the query point marked on the armchair"><img src="docs/assets/readme/loc3d-pca.webp" width="32%" alt="The same room colored by the first three principal components of LOC3D features"><img src="docs/assets/readme/loc3d-similarity.webp" width="32%" alt="Warm colors show high cosine similarity to the point on the armchair"></a><br>
  <b>Input RGB &nbsp; · &nbsp; Feature PCA &nbsp; · &nbsp; Query similarity</b>
</p>

**LOC3D learns which 3D points belong together.** We train a 3D encoder from scratch using overlapping 2D masks in synthetic rooms, without 3D object or part labels. A single query on the armchair highlights the rest of the chair.

ScanNet v2 · `scene0616_00` · Vertex 175325. Warmer colors indicate higher cosine similarity. This view uses a 5 cm grid with the frozen encoder. The retrieval benchmark uses 2 cm.

## Quick start

Try the example room without a ScanNet account. You’ll need Linux, Python 3.12, CUDA Toolkit 12.4 and a supported NVIDIA GPU. See the [installation guide](docs/installation.md) for prerequisites, containers and CPU checks.

```bash
git clone https://github.com/Neilus03/LOC3D.git
cd LOC3D
bash scripts/install.sh
source .venv/bin/activate
loc3d doctor
loc3d demo --example room --mode features
```

The first run downloads the encoder and verifies its SHA-256 checksum. Click a point to find similar points. Choose **Instances** for automatic masks or **Interactive** to add foreground and background clicks.

To use your own room, open a PLY or NPZ with XYZ in meters, RGB and oriented normals. See [inference and Python examples](docs/inference.md).

## Pretrained models

We provide the pretrained LOC3D encoder and two models fine-tuned on the full ScanNet v2 training set for class-agnostic instance segmentation and interactive segmentation.

<!-- models:start -->

| Model and training | ScanNet v2 | Weights |
| --- | --- | --- |
| [LOC3D encoder](docs/models.md#loc3d-encoder-e150)<br>[Structured3D · 150 epochs](configs/pretrain/structured3d.yaml) | **77.5 rAP@5** | [64.0 MB](https://github.com/Neilus03/LOC3D/releases/download/v1.0.0/loc3d-encoder-e150.safetensors) |
| [LOC3D + Mask3D](docs/models.md#loc3d-mask3d-scannet-e600)<br>[ScanNet v2 · 600 epochs](configs/tasks/mask3d.yaml) | **56.70 AP** | [71.2 MB](https://github.com/Neilus03/LOC3D/releases/download/v1.0.0/loc3d-mask3d-scannet-e600.safetensors) |
| [LOC3D + AGILE3D](docs/models.md#loc3d-agile3d-scannet-e1100)<br>[ScanNet v2 · 1,100 epochs](configs/tasks/agile3d.yaml) | **83.66 multi-object IoU@5** | [69.8 MB](https://github.com/Neilus03/LOC3D/releases/download/v1.0.0/loc3d-agile3d-scannet-e1100.safetensors) |

<!-- models:end -->

Scores are percentages from the original ScanNet v2 validation runs. See the [model cards](docs/models.md) for checksums and the [evaluation guide](docs/evaluation.md) for protocols and reproduction instructions.

<details>
<summary>Download a model for offline use</summary>

Each command downloads and verifies one model. Set `LOC3D_WEIGHTS_DIR` to choose a directory. Both task models include their fine-tuned encoder.

```bash
loc3d download loc3d-encoder-e150
loc3d download loc3d-mask3d-scannet-e600
loc3d download loc3d-agile3d-scannet-e1100
```

</details>

## Segmentation on ScanNet

### Automatic instance segmentation

<p align="center">
  <a href="docs/assets/readme/m-rgb.webp"><img src="docs/assets/readme/m-rgb.webp" width="49%" alt="Two facing sofas and a coffee table in a ScanNet room"></a><a href="docs/assets/readme/m-loc3d-600.webp"><img src="docs/assets/readme/m-loc3d-600.webp" width="49%" alt="LOC3D with Mask3D assigns separate masks to the two sofas and the table"></a><br>
  <b>Input RGB &nbsp; · &nbsp; LOC3D + Mask3D</b>
</p>

Two sofas face each other across a coffee table. The model gives all three objects separate masks.

ScanNet v2 · `scene0329_01` · Epoch 600. We filter masks and choose colors for display. AP uses raw query predictions.

### Interactive segmentation

<p align="center">
  <a href="docs/assets/readme/a1.webp"><img src="docs/assets/readme/a1.webp" width="32%" alt="Chair mask after 1 simulated click. Single-object IoU 33.2%."></a><a href="docs/assets/readme/a3.webp"><img src="docs/assets/readme/a3.webp" width="32%" alt="Chair mask after 3 simulated clicks. Single-object IoU 77.3%."></a><a href="docs/assets/readme/a5.webp"><img src="docs/assets/readme/a5.webp" width="32%" alt="Chair mask after 5 simulated clicks. Single-object IoU 79.9%."></a><br>
  <b>1 click &nbsp; · &nbsp; 3 clicks &nbsp; · &nbsp; 5 clicks</b>
</p>

The first click selects part of the chair. More foreground clicks (green) add the backrest. A background click (red) corrects the selection near the floor.

ScanNet v2 · `scene0651_02` · LOC3D + AGILE3D, epoch 1,100. This sequence shows single-object episode 08579 from a fixed camera. The table above reports the multi-object benchmark.

## How LOC3D learns

<p align="center">
  <a href="https://neilus03.github.io/LOC3D/#method"><img src="docs/assets/readme/hero-rgb.webp" width="32%" alt="Structured3D chairs in the training example"><img src="docs/assets/readme/hero-sel1.webp" width="32%" alt="The seat proposal groups points on the seat"><img src="docs/assets/readme/hero-sel2.webp" width="32%" alt="The whole-chair proposal groups seat, arms and back together"></a><br>
  <b>Scene points &nbsp; · &nbsp; Seat proposal &nbsp; · &nbsp; Chair proposal</b>
</p>

A seat and a whole chair can both be valid groups. We project overlapping SAM 2 masks into 3D. A point on the backrest lies outside the seat mask but inside the whole-chair mask. That point can form a negative pair for the seat and a positive pair for the chair. After pretraining, LitePT-S* produces a 72-dimensional feature per occupied voxel from XYZ, RGB and normals.

[Explore the training example](https://neilus03.github.io/LOC3D/#method) · [Try the Python example](examples/features.py)

## Training and evaluation

[Prepare the data](docs/data.md) for your task, then follow the [evaluation guide](docs/evaluation.md) to check coverage and compare scores. Frozen retrieval uses three positive-click sequences per object. Instance segmentation reports class-agnostic AP. Interactive segmentation supports single-object and multi-object protocols.

<details open>
<summary>Evaluate the three models</summary>

```bash
loc3d evaluate \
  --model loc3d-encoder-e150 \
  --dataset scannet --task retrieval

loc3d evaluate \
  --model loc3d-mask3d-scannet-e600 \
  --dataset scannet

loc3d evaluate \
  --model loc3d-agile3d-scannet-e1100 \
  --dataset scannet \
  --protocol multi-object
```

[All three retrieval datasets](docs/retrieval.md) · [ScanNet task setup](docs/tasks.md)

</details>

<details>
<summary>Pretrain and fine-tune</summary>

Use the [pretraining guide](docs/training.md) to prepare Structured3D, set the data paths and launch the distributed run. For [fine-tuning](docs/tasks.md), initialize both tasks with the same pretrained encoder.

```bash
encoder="$(loc3d download loc3d-encoder-e150)"
export LOC3D_BACKBONE_CHECKPOINT="$encoder"

loc3d train \
  --config configs/tasks/mask3d.yaml \
  --output runs/mask3d
loc3d train \
  --config configs/tasks/agile3d.yaml \
  --output runs/agile3d
```

</details>

[Reproduce the paper](reproduce/README.md) with commands for each table and a checker for the reported scores. Start with [limited ScanNet labels](reproduce/scannet.md), [indoor and KITTI-360 transfer](reproduce/transfer.md), [pretraining ablations](reproduce/ablations.md), [frozen feature probes](reproduce/probes.md) or [mask-assisted semantic segmentation](reproduce/semantic.md).

## Citation and credits

If you use LOC3D in your research, please cite *LOC3D: Learning Object-Centric 3D Representations from 2D Mask Relations*.

LOC3D builds on LitePT, SAM 2, Mask3D and AGILE3D. The figures use [ScanNet v2](https://github.com/ScanNet/ScanNet#scannet-data) and [Structured3D](https://structured3d-dataset.org/). The bundled example room is procedurally generated.

The [MIT License](LICENSE.md) covers the original LOC3D code and all three [model weights](docs/models.md). Datasets, figures and third-party components retain their own terms.

[Software citation](CITATION.cff) · [Third-party notices](THIRD_PARTY_NOTICES.md)
