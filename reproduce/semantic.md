# Mask-assisted semantic labeling on ScanNet

Table 13 evaluates all labeled **vertices** in the 312 ScanNet validation scenes. The mask classifier predicts one of the 18 object categories. A shared 20-class point classifier labels every vertex left uncovered, including wall and floor. Both feature sources use the frozen epoch-150 encoder. The fine-tuned epoch-600 Mask3D checkpoint only generates masks.

## Prepare the inputs

Use [the student environment](../docs/installation.md) and [prepare Mask3D inputs](../docs/tasks.md#prepare-the-inputs) for all 1,201 training and 312 validation scenes. That step defines `LOC3D_SCANNET_ROOT`, `LOC3D_MASK3D_SCANS` and `LOC3D_MASK3D_GT_CACHE`. Keep original mesh order throughout. The point classifier uses the unaligned [Pointcept ScanNet preprocessing](https://github.com/Pointcept/Pointcept/blob/041f5f6a143a8326dd03e28931a0909a91608562/pointcept/datasets/preprocessing/scannet/preprocess_scannet.py). Its input root contains `scans/`. Its output uses `{train,val}/<scene>/{coord,color,normal,segment20}.npy`, with RGB on the 0–255 scale, contiguous class IDs 0–19 and ignore label −1.

```bash
python -m pip install -e '.[semantic]' pandas
export LOC3D_LITEPT_ROOT="$VIRTUAL_ENV/share/loc3d/LitePT"
encoder="$(loc3d download loc3d-encoder-e150)"
mask3d="$(loc3d download loc3d-mask3d-scannet-e600)"
points="$PWD/data/pointcept-scannet"
out="$PWD/runs/semantic"
probe=(python -m loc3d.probes.semantic)

loc3d prepare --action dependencies --source pointcept --destination .deps/Pointcept
python .deps/Pointcept/pointcept/datasets/preprocessing/scannet/preprocess_scannet.py \
  --dataset_root "$(dirname "$LOC3D_SCANNET_ROOT")" --output_root "$points" --num_workers 4
```

Skip the clone and preprocessing if you already have matching Pointcept data. Use one GPU for each model stage. `fit` and `score` run on CPU. Keep all stages under the same fresh `--output` directory. Repeating a scene stage there reuses finished files. Start a new directory if the dataset, weights or code change.

## Train the shared point classifier

```bash
"${probe[@]}" point-train --output "$out" --points "$points" --encoder "$encoder"
"${probe[@]}" vote --output "$out" --points "$points" --encoder "$encoder"
```

The [point probe](../src/loc3d/probes/semantic/pointwise.py) trains one linear layer on 1,008 features at 2 cm. It uses 24 scenes per batch, cross-entropy and Lovász loss, and 100 validation periods of 400 steps. AdamW uses a OneCycle schedule with peak LR 0.002 and weight decay 0.02. `point-train` resumes from `pointwise/last.pt`. `vote` takes `best.pt` by validation mIoU and sums softmax votes across all voxel cycles in 13 test views. Run this stage once for all four entries.

## Extract masks and descriptors

```bash
"${probe[@]}" extract --output "$out" --encoder "$encoder" --mask3d "$mask3d" \
  --scans "$LOC3D_MASK3D_SCANS" --cache "$LOC3D_MASK3D_GT_CACHE"
```

Mask extraction and the frozen encoder use a 5 cm grid with current-scene BatchNorm statistics and unchanged buffers. Keep raw foreground queries with at least 100 positive vertices. For each mask, concatenate the vertex mean and maximum of the [five aligned encoder stages](../src/loc3d/probes/semantic/encoder.py). This gives 2,016 features. Repeated vertices in a voxel contribute their original multiplicity.

Assign each training prediction independently to its highest-IoU eligible object when IoU is at least 0.5. Keep duplicate predictions. The archived run retained 13,481 training masks. Ground-truth validation masks exclude wall, floor and small objects. The reference validation set had 6,316 predicted masks and 4,329 ground-truth masks. Fresh inference can change a few threshold decisions.

## Fit and evaluate the 3D classifier

```bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
"${probe[@]}" fit --output "$out"
"${probe[@]}" score --output "$out" --points "$points"
python reproduce/paper.py 13/3d "$out/metrics_3d.json"
```

Select the logistic regression regularization by class-mean accuracy on a hashed training holdout. Rescans of one room stay together. The reference split contained 10,869 training and 2,612 held-out predictions. Standardization is fitted on the training fold, then the [classifier and scaler](../src/loc3d/probes/semantic/readout.py) are refitted on all matched training predictions. The original best `C` was 0.01 for 3D and 0.1 for 3D + CLIP.

## Add image features

This column also needs the original ScanNet `scans/<scene>/<scene>.sens` recordings, [SAM ViT-H](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth) and [OpenAI CLIP ViT-L/14@336px](https://openaipublic.azureedge.net/clip/models/3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt). Supply both files locally. The loader checks their SHA-256 digests. The image probe uses the original SAM.

```bash
python -m pip install 'git+https://github.com/openai/CLIP.git@d05afc436d78f1c48dc0dbf8e5980a9d471f35f6' \
  'git+https://github.com/facebookresearch/segment-anything.git@dca509fe793f601edb92606367a655c15ac00fdf'
"${probe[@]}" crops --output "$out" --raw "$LOC3D_SCANNET_ROOT" \
  --clip-weights weights/ViT-L-14-336px.pt --sam-weights weights/sam_vit_h_4b8939.pth
"${probe[@]}" fit --output "$out" --with-clip
"${probe[@]}" score --output "$out" --points "$points" --with-clip
python reproduce/paper.py 13/3d_clip "$out/metrics_3d_clip.json"
```

The [crop code](../src/loc3d/probes/semantic/crops.py) samples every tenth frame, ranks up to five views by visible mask support and uses SAM point prompts to refine the box. It averages normalized CLIP features over three crop margins per view, then normalizes the mean. The classifier receives 768 image and 2,016 geometry features.

For both columns, apply the same fitted classifier to predicted and ground-truth validation masks. Resolve overlapping predictions by class confidence times Mask3D quality. Fill the rest from `vote`. `score` sums confusion matrices over all original labeled vertices, then computes mean IoU over 20 classes. For a diagnostic, `extract`, `vote`, `crops` and `score` accept `--scene scene0423_01`. Full training inputs are still needed for `fit`.
