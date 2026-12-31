# Pretraining controls

Tables 5–8 use the same Structured3D split, lifted SAM 2.1 proposals and seed-42 backbone initialization. Prepare the [data, source audit and fixed evaluation](../docs/data.md) and set the [training environment](../docs/training.md#train-on-structured3d). All commands run from the repository root.

## Common reference

Follow the standard [150-epoch run](../docs/training.md). Table 7 uses 2,930 training and 326 validation scenes. The fixed evaluation panel contains the 322 validation scenes with eligible pairs. The [recipe](../configs/pretrain/structured3d.yaml) sets 2 cm voxels, 100k-point training fragments and 12 scene visits per nominal update. Two ranks accumulate six visits each. The final update at a panel boundary can be shorter. The 150-epoch schedule has 36,630 updates, including 4,151 warm-up updates.

The reference training command writes a shared scratch initialization named `runs/structured3d_initial.pt` and saves epochs 50 and 150. To stop at epoch 50 while retaining the full LR schedule, use `--pause-after-update 12210` on the original launch. The initial file and epoch-50 checkpoint are training artifacts. The released epoch-150 encoder cannot stand in for either.

```bash
initial="$PWD/runs/structured3d_initial.pt"
loc3d export --checkpoint runs/structured3d/checkpoints/epoch_0050.pt \
  --output runs/structured3d/encoder-50.safetensors
```

## Direct mask prediction

The Table 5 control loads the same initialized backbone and the contrastive sampler’s proposal sequence. A Mask3D-style decoder predicts the proposals. Matching uses a separate support mask for each target so overlaps remain possible. Unknown or mixed voxels do not contribute to the mask loss. The class, binary cross-entropy and Dice coefficients are 2, 5 and 2. Both backbone and decoder peak at 0.0001. The reference optimizer horizon stays at 150 epochs and training ends at update 12,210.

```bash
torchrun --standalone --nproc_per_node=2 --module loc3d.pretraining.mask_prediction \
  --initial-checkpoint "$initial" --output runs/direct-mask
loc3d export --checkpoint runs/direct-mask/update_012210.pt \
  --output runs/direct-mask/encoder-50.safetensors
```

To check a short run, set `--stop-update 2`. Resume with the same arguments, remove the stop limit and add `--resume runs/direct-mask/update_000002.pt`. Each checkpoint stores both ranks’ proposal coverage and the optimizer state. Use a fresh output directory for different inputs or a different run.

[Evaluate both exports](probes.md#objective-comparison) on all three datasets. The ScanNet pass also evaluates the ScanNet200 subset.

## Projection head

Table 6 compares two epoch-150 encoders. Use the reference above for the projected model. The second run loads the full scratch initialization, removes the projection MLP before optimizer construction and applies the cosine objective to the native 72-D descriptors. No sampling budget changes.

```bash
torchrun --standalone --nproc_per_node=2 --module loc3d pretrain \
  --initial-checkpoint "$initial" --ablation-variant no_projection \
  --output-dir runs/no-projection
loc3d export --checkpoint runs/no-projection/checkpoints/epoch_0150.pt \
  --output runs/no-projection/encoder.safetensors
```

Use [frozen retrieval](probes.md#point-retrieval) on each dataset and train the [nine frozen heads per encoder](scannet.md#projection-head-summary).

## Sampling and loss

Table 8 compares the epoch-50 direct-mask and full-reference exports above with four additional runs. Keep the shared initialization and validation pack. This table uses the 312 ScanNet scenes and the same three trajectories per object.

```bash
for variant in no_hard no_feature_hard allow_uncovered_negatives; do
  torchrun --standalone --nproc_per_node=2 --module loc3d pretrain \
    --initial-checkpoint "$initial" --ablation-variant "$variant" \
    --pause-after-update 12210 --output-dir "runs/$variant"
  loc3d export --checkpoint "runs/$variant/checkpoints/epoch_0050.pt" \
    --output "runs/$variant/encoder-50.safetensors"
done
```

| Paper row | Training change |
| --- | --- |
| Uniform negatives only (`no_hard`) | Sample 384 uniform negatives before the reference mining boundary and 512 thereafter. |
| No feature-hard negatives (`no_feature_hard`) | Retain 128 spatial negatives. Increase uniform negatives from 256 to 384 at the boundary. |
| Allow visible uncovered negatives | Extend the training negative pool to camera-visible points outside all masks. Proposal eligibility, positives and fixed evaluation retain the standard support. This requires the visibility arrays in the projection caches. |
| Unnormalized dot-product logits | Keep the MLP and cosine-based feature mining. Omit normalization only for the training loss logits. |

The two-rank controls change budgets at update 6,106. The original unnormalized run used **four ranks**, three visits per rank and rotating padding. Each rank visits 733 scenes per epoch. The first 25-epoch block ends at 6,109 updates, with 12,218 updates by epoch 50. Keep this timing to match the reported control.

```bash
torchrun --standalone --nproc_per_node=4 --module loc3d pretrain \
  --initial-checkpoint "$initial" --ablation-variant no_loss_normalization \
  --expected-world-size 4 --scenes-per-rank-per-update 3 \
  --ablation-activation-update 6110 --pause-after-update 12218 \
  --output-dir runs/no_loss_normalization
loc3d export --checkpoint runs/no_loss_normalization/checkpoints/epoch_0050.pt \
  --output runs/no_loss_normalization/encoder-50.safetensors
```

Use [custom retrieval](probes.md#point-retrieval) and compare each `metrics.json` against its Table 8 [row ID](paper.csv). The code preserves the same frozen native-descriptor readout in every evaluation.
