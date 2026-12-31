# Reproduce the LOC3D experiments

Use the [installation guide](../docs/installation.md) and run commands from the checkout root in the student environment. The table and figure numbers follow the December 31, 2026 manuscript. Set `LOC3D_LITEPT_ROOT="$VIRTUAL_ENV/share/loc3d/LitePT"` in your environment if it is unset.

**Start with the released models.** The [three weights](../docs/models.md) cover the epoch-150 encoder, the full-data fine-tuned Mask3D model and the full-data fine-tuned AGILE3D model. [Evaluate them](../docs/evaluation.md) before training additional heads. Each budget, comparison model, ablation and target dataset has its own training or feature-extraction step. Obtain the datasets and any external weights from their providers.

| Paper | Experiment | Code and inputs |
| --- | --- | --- |
| Table 1 | Frozen point retrieval on ScanNet, S3DIS and ScanNet++ | [Prepare 430 scenes](../docs/retrieval.md) and [score encoders](probes.md#point-retrieval) |
| Table 2 | Multi-object interaction with scene fractions and point labels | [Eight ScanNet budgets](scannet.md#limited-supervision) |
| Table 3 | Class-agnostic instance segmentation | [Joint training and both frozen readouts](scannet.md#automatic-segmentation) |
| Table 4 | Target-domain fine-tuning and probing | [Train fresh indoor heads](transfer.md#indoor-training) |
| Table 5 | Mask prediction versus contrastive learning | [Train the controls](ablations.md#direct-mask-prediction), then [score retrieval and clustering](probes.md#objective-comparison) |
| Table 6 | Effect of the projection MLP | [Train the encoder](ablations.md#projection-head) and [combine 12 reports](scannet.md#projection-head-summary) per encoder |
| Table 7 | Pretraining settings | [SAM 2.1 data preparation](../docs/data.md), [training](../docs/training.md) and [recipe](../configs/pretrain/structured3d.yaml) |
| Table 8 | Sampling and loss ablations | [Epoch-50 controls](ablations.md#sampling-and-loss), [retrieval](probes.md#point-retrieval) |
| Table 9 | Full supervision settings | [ScanNet task preparation](../docs/tasks.md), [Mask3D](../configs/tasks/mask3d.yaml) and [AGILE3D](../configs/tasks/agile3d.yaml) |
| Table 10 | Neighboring instances of the same category | [Directed pairs and paired bootstrap](probes.md#same-category-pairs) |
| Table 11 | Articulate3D part selectivity | [Part ranking and spatial controls](probes.md#part-selectivity) |
| Table 12 | Zero-shot interactive transfer | [Apply a frozen 5% ScanNet head](transfer.md#zero-shot-interaction) |
| Table 13 | Mask-assisted semantic segmentation | [Pointwise fallback and mask readouts](semantic.md) |
| Table 14 | Frozen outdoor transfer | [KITTI-360 preparation, training and scoring](transfer.md#kitti-360) |
| Figure 7 | Early and full training curves | [Training cadence, 240 measurements and plotting code](scannet.md#learning-curves) |
| Figure 9 | Coarse-to-fine part groups | [Five ScanNet objects and all four cuts](probes.md#object-hierarchies) |

For the qualitative figures, see [scene IDs, click sequences and gallery commands](figures.md). See [comparison models](comparisons.md) for optional external encoders and the required feature formats. You can inspect all [paper values](paper.csv) and [learning curves](figure7.csv) without any datasets.

## Compare results

For **released weights**, use the strict checker with one or more complete reports. It checks the model digest, split and relevant evaluation settings against [archived references](references.json).

```bash
python reproduce/compare.py results/retrieval/*/metrics.json \
  results/mask3d/evaluation_epoch_0600.json \
  results/multi/evaluation_epoch_1100.json \
  results/single/evaluation_epoch_1100.json
```

For **custom training runs and paper comparisons**, list the row IDs, then choose the row matching your experiment.

```bash
python reproduce/paper.py
python reproduce/paper.py 1/scannet/loc3d results/retrieval/scannet/metrics.json
python reproduce/paper.py 3/loc3d/joint results/mask3d/evaluation_epoch_0600.json
```

`paper.py` checks coverage and protocol fields in the report. You choose the model and variant for comparison. It does not certify checkpoint identity or retrain models. Values are percentages except for click counts. Deltas are measured score minus the printed, rounded reference. Table 6 averages eight unrounded IoU values with equal weight. Tables 7 and 9 contain settings only.

Use separate output directories for different datasets, checkpoints or model settings. Preserve the resolved configuration, seed, input files, package versions and hardware information for each run. Smoke runs and individual scenes only check the pipeline. Fresh training and GPU inference can differ slightly from archived scores, especially near ranking ties and mask thresholds.
