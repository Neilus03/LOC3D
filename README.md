# LOC3D: Learning Object-Centric 3D Representations from 2D Mask Relations

Static project page for the manuscript under review. The HTML, JavaScript, styles, Inter font, figures, video and interactive data are all served from relative paths. No build step is required.

## Inspect and publish

From this directory run `python3 -m http.server 8000 --bind 127.0.0.1`, then open [the local site](http://127.0.0.1:8000/). Forward the port when running on Euler. GitHub Pages serves the root of the `gh-pages` branch in `Neilus03/LOC3D`. Keep the empty `.nojekyll` file when copying the site. The release destination is [neilus03.github.io/LOC3D](https://neilus03.github.io/LOC3D/).

## What visitors can explore

| Experiment | Data and controls |
| --- | --- |
| Teaser | Drag one divider over the Figure 1 ScanNet room. RGB is on the left. Select feature PCA, cosine similarity to the marked point, or predicted foreground clusters on the right. |
| Query an image | Choose from four thumbnail cards. Select a visible surface to compare its frozen LOC3D descriptor with the other visible cells. The browser computes cosine on 24-dimensional PCA-reduced descriptors. Open the same scan in the rotation viewer from its toolbar. |
| Scene gallery | Fifteen rendered examples from supplementary Figs. 3–5 across ScanNet, ScanNet++ and S3DIS. Compare RGB, feature PCA, the marked native-feature query and foreground-only spherical k-means. |
| Objects and parts | Three recorded click sequences from supplementary Fig. 2, with synchronized LOC3D and Segment3D predictions, an optional RGB view and a movable divider. |
| Fine-tuned instance segmentation | Compare class-agnostic Mask3D instance masks with RGB or Utonia-S in two ScanNet-v2 validation rooms. Select “LOC3D · 50 vs 600 epochs” to compare checkpoints from the same camera. In “Facing sofas”, the opposite view shows the same predictions from the other side of the room. |
| Fine-tuned interactive segmentation | Step through recorded single-object AGILE3D predictions in four ScanNet-v2 validation scenes. Choose “Before this click” to compare consecutive masks from the same camera. |
| Neighboring chairs | Replay the five clicks in supplementary Fig. 1a on two neighboring chairs. Compare LOC3D with input RGB. The fixed-camera response images use the frozen encoders’ native descriptors on the full-scene 2 cm grid. The annotated turntable and the per-target five-click AP histogram from Fig. 1b are available in the same study. |
| Method and measurements | Inspect the whole-chair and seat proposals in Fig. 3 and compare mask prediction with relational training at the same training budget. Compare both objectives across ScanNet, ScanNet200, S3DIS and ScanNet++ in the four tables from main Table 4. Experiment charts have their protocol captions and expandable exact tables. |
| Downstream learning curves | Open the two original Fig. 7 panels to inspect AGILE3D multi-object IoU@5 and Mask3D AP50 over training. The label-budget comparison shows every reported fine-tuning method and decoder probe. |
| Explore in 3D | Browse by dataset and thumbnail. The teaser, all 15 gallery scenes, the neighboring-chair room, parts crops, and fine-tuned examples link to their original scenes. The benchmark viewer offers synchronized rendered camera views at two elevations. Replica supports free-camera navigation and point picking. |
| Compare predictions in 3D | Both ScanNet Mask3D rooms pair the 600-epoch fine-tuned prediction with foreground-only spherical k-means at the same camera angle. The parts crops replay all three saved LOC3D and Segment3D states per crop. The AGILE3D rooms show the saved five-click prediction. |

The image-space room data in the Pages package include RGB and feature images, visible-cell lookup images and reduced LOC3D descriptors. The public free-camera viewer uses the Replica apartment. The benchmark viewer displays rendered image atlases and keeps source coordinates off the site. The orbit viewer and gallery use foreground-only spherical k-means. The film’s Replica shot uses mini-batch k-means on L2-normalized foreground features; a time-linked note below the video identifies its method. The teaser uses the verified foreground-only spherical k-means fit for ScanNet scene0616_00. It fits normalized LOC3D descriptors from foreground cells on the 5 cm grid. The annotations provide K = 25 and align display colors after fitting. The original query is vertex 175325. All four teaser views were rendered together from the retained 5 cm feature export, using a camera recovered from the paper view and a shared depth buffer. The [teaser camera and source record](tools/teaser-camera.json) identifies the frozen features and saved cluster fit. The animated method figure replays the paper's Fig. 3 example, Structured3D scene_00473 view 771567:1, from images in `static/method`: the rendered view and depth, the SAM 2 mask overlays, point renders of the lifted groups and a zoomed crop of the input scan. Panel (c) shows the measured cosine similarity of the projection-head embeddings to the seat point A, with the pretraining run's recorded initial weights (seed 42, SHA-256 `bb8179b7…`) and its epoch-150 checkpoint (`bd11b9c1…`), extracted with the teaser's audited pipeline (5 cm grid); the epoch-150 features reproduce the earlier Euler extraction to four decimals. The images and values contain no 3D coordinates.

## Sources and release items

The scientific sources are the supplied final anonymous manuscript, supplementary PDF and video, and the retained evaluation assets used to make their figures. The older TeX working directory has an unfinished abstract. The full abstract on this page comes from the final manuscript. The author names and their order come from the supplied byline. The movie is the supplied 2:29 voice-over cut in H.264 with AAC audio.

Still needed for release:

- A shareable manuscript PDF or URL. The submitted review PDF contains conference headers.
- The public arXiv and code URLs.
- Paper-specific contribution or supervision marks, if applicable. The header’s numbered affiliations come from the authors’ current profiles.
- The official BibTeX entry and acknowledgements.

## Files

```text
index.html               Page, semantic figures and exact numerical tables
.nojekyll                GitHub Pages marker
static/css/              Layout and experiment styling
static/js/               Room viewer, feature queries, studies and charts
static/figures/          Manuscript teaser and method
static/evidence/         Quantitative figures
static/method/           Rendered Fig. 3 example for the animated method figure
static/gallery/          Fifteen supplementary scene comparisons
static/previews/         Navigation thumbnails from the real examples
static/studies/          Recorded part masks, chair views and click locations
static/finetuned/        ScanNet-v2 prediction images, click sequences and provenance
static/query/            Four image-space feature exports
static/orbits/           Synchronized rendered benchmark camera angles
static/scenes/frl_apartment_1/  Measured Replica scan and frozen LOC3D features
static/fonts/            Self-hosted Inter and its license
static/videos/           Supplementary film and poster
tools/                   CPU export utilities and Euler inference wrapper
EXPORT.md                Reproducible export commands and protocols
```

Read [the export instructions](EXPORT.md) for commands to reproduce the private rooms or run fresh frozen evaluation features for LOC3D and seven baseline encoders. To regenerate the public query images from the retained gallery, use a new destination:

```bash
cd /cluster/home/nedela/nedela/projects/loc3d.github.io
module load stack/2024-06 gcc/12.2.0 python/3.12.8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=/cluster/work/igp_psr/nedela/litept-env/bin/python
for scene in lobby_1 office_25; do
  "$py" -B tools/export_view.py s3dis "$scene" "../loc3d-query-exports/$scene"
done
for scene in 21d970d8de 5ee7c22ba0; do
  "$py" -B tools/export_view.py scannetpp "$scene" "../loc3d-query-exports/$scene"
done
```

The original layout and interactions draw on [Register Any Point](https://register-any-point.github.io/), [SpaceFlow](https://spaceflow3d.github.io/) and [MultiMAE](https://multimae.epfl.ch/).
