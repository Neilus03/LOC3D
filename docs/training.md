# Training LOC3D

For the matched mask prediction control, projection head and loss variants, see [pretraining ablations](../reproduce/ablations.md).

This guide covers the [Structured3D encoder recipe](../configs/pretrain/structured3d.yaml). For full-supervision ScanNet v2 training, use [Mask3D and AGILE3D](tasks.md). For evaluation with a frozen encoder, use [point retrieval](retrieval.md).

## Check the installation on a small run

Follow [installation](installation.md), activate the student environment and run from the checkout root. The preview prints the recipe with environment placeholders. It does not launch training.

```bash
export LOC3D_LITEPT_ROOT="$VIRTUAL_ENV/share/loc3d/LitePT"
loc3d pretrain --show-config
LOC3D_NATIVE_CHECKS=1 LOC3D_NATIVE_OUTPUT_DIR="$PWD/runs/sam2-check" \
  python tests/native_sam2_policies_workflow.py
```

The check uses synthetic nested masks with one or two visible GPUs. It prepares a fixed validation sample, trains for three updates, resumes from update one, repeats the uninterrupted run and exports an encoder. Look for `"passed": true` in `runs/sam2-check/COMPLETE.json`. The report separates discrete state recovery from floating-point variation. Choose a fresh output directory for each attempt. The synthetic check does not generate teacher masks or measure benchmark performance.

## Train on Structured3D

Complete [data preparation](data.md) first. The teacher is no longer needed once the scene packs are sealed. Start with two visible CUDA GPUs and a fresh output path. Keep the data paths, code record and initialization unchanged across restarts.

```bash
export D="$PWD/data/structured3d"
export LOC3D_SOURCE_ROOT="$D/packs"
export LOC3D_SOURCE_AUDIT="$D/source-audit.json"
export LOC3D_CODE_MANIFEST="$D/code.json"
export LOC3D_FIXED_EVAL="$D/fixed_eval"
export LOC3D_LITEPT_ROOT="$VIRTUAL_ENV/share/loc3d/LitePT"
export LOC3D_OUTPUT_DIR="$PWD/runs/structured3d"
torchrun --standalone --nproc_per_node=2 --module loc3d pretrain \
  --config configs/pretrain/structured3d.yaml
```

The reference configuration uses two 24 GB GeForce RTX 4090 GPUs. In the retained early and middle training logs, the median time was 11.4 seconds per update across 1,887 ten-update intervals. Peak reserved memory reached 7.38 GiB on one GPU in those logs. These measurements cover part of training and exclude the separate mask-generation stage. Budget additional memory for validation and expect storage speed to affect throughput.

The model consumes RGB and normals, voxelizes at 2 cm and returns 72-dimensional native point descriptors. The contrastive objective operates on the projected descriptors. Export preserves the backbone and its saved BatchNorm statistics. The two fine-tuned ScanNet models use their own [normalization protocol](tasks.md).

| Setting | Reference |
| --- | --- |
| Initialization | LitePT-S* from scratch, seed 42 |
| Optimization | AdamW, FP32, synchronized BatchNorm, gradient norm clipped at 5 |
| Schedule | 150 epochs, 36,630 updates, 4,151 warm-up updates followed by cosine decay |
| Peak learning rates | 0.0001 backbone, 0.003 projection head, weight decay 0.05 |
| Batch | 6 accumulated scene visits per GPU, 12 globally. Each 25-epoch block ends with one visit per GPU. |
| Points | Geometry-only fragments up to 100,000 points during training, up to 500,000 for fixed validation. Frozen retrieval uses whole scenes. |
| Sampling target | 16 proposals per scene visit, 64 positive pairs per proposal, 512 negatives per pair |
| Validation | Epochs 0, 25, 50, 75, 100, 125 and 150 on the same 322 scenes |

A pair belongs to a specific image and mask. Two points on the seat can be positive under the seat mask. A point on the backrest can serve as a negative for that mask even if both points belong to a larger chair mask. Unknown points and ambiguous voxel memberships are excluded. The sampler targets 256 uniform and 128 nearby negatives. It adds 128 feature-based hard negatives once the fixed-validation cosine gap has exceeded 0.05 for two consecutive panels and warm-up permits activation. The reference run activated feature mining at update 6,106. Check `feature_hard_gate` in the log for the actual decision.

## Inspect and resume a run

The launcher writes the scratch initialization and execution record beside the run, with suffixes `_initial.pt` and `_execution.json`. Inside the run, inspect `resolved_config.json` for the resolved schedule and data identities, `metrics.jsonl` for losses and validation, and `checkpoints/epoch_*.pt` for recovery. Checkpoints are written at the validation boundaries listed above. A completed run writes `run_summary.json`. Check `mechanics_passed` and the individual checks before exporting the final checkpoint.

To plan a stop after epoch 25, add `--pause-after-update 6105` to the full training command. The stop writes `run_paused.json`. Resume into a new directory from the latest completed checkpoint, keeping all earlier checkpoints in place. This example assumes the first run stopped at epoch 25.

```bash
old="$LOC3D_OUTPUT_DIR"
checkpoint="$old/checkpoints/epoch_0025.pt"
export LOC3D_OUTPUT_DIR="$PWD/runs/structured3d-resumed"
torchrun --standalone --nproc_per_node=2 --module loc3d pretrain \
  --config configs/pretrain/structured3d.yaml \
  --initial-checkpoint "${old}_initial.pt" \
  --resume "$checkpoint" --resume-sha256 "$(sha256sum "$checkpoint" | cut -d' ' -f1)" \
  --resume-into-fresh-attempt
```

The trainer validates the code, data, schedule, negative policy and checkpoint history. It restores model and optimizer state, random number generators and sampling coverage. It copies the parent checkpoints and carries forward the validation history. Keep the previous directory for its original training logs.

## Export a trained encoder

Use only trusted local training checkpoints for resume and export. The training format includes serialized Python objects. The transferable file contains 302 tensors, including the normalization buffers, with no optimizer state or training projection head.

```bash
loc3d export --checkpoint "$LOC3D_OUTPUT_DIR/checkpoints/epoch_0150.pt" \
  --output "$LOC3D_OUTPUT_DIR/encoder.safetensors"
python - <<'PY'
import os
from pathlib import Path
from loc3d.retrieval.encoder import load_encoder
path = Path(os.environ["LOC3D_OUTPUT_DIR"]) / "encoder.safetensors"
encoder = load_encoder(path, device="cuda", grid_size=0.02, allow_custom=True)
print(len(encoder.state_dict()))
PY
```

Export checks the tensor names, shapes, dtypes and values against the training state and reloads the file strictly. `encoder.json` records the source and output SHA-256 hashes, epoch and update. A locally trained encoder requires explicit opt-in. The published benchmark entry points check the registered weight hash.

## Troubleshooting

- If CUDA kernels fail, run `loc3d doctor` in the active student environment and check the compiled GPU architecture. The one-GPU option is limited to the synthetic recovery check.
- If a code or data hash changes, restore the original files before resuming. A different teacher, point cap or negative policy requires a separate run.
- If a resume reports incomplete history, check that the parent directory still contains every checkpoint from epoch zero to the latest saved epoch. Keep the original initialization and use a fresh destination.
- To see complete exceptions from the CLI set `LOC3D_DEBUG=1`. Keep `resolved_config.json`, the environment versions, hashes and logs when comparing two runs.
