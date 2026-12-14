# Reproduction checklist

Use the [installation guide](../docs/installation.md) and stage the [three verified models](../docs/models.md). The [reference file](references.json) records archived values. The [evaluation guide](../docs/evaluation.md) uses the output layout below.

| Experiment | Training or preparation | Evaluation |
| --- | --- | --- |
| Structured3D encoder | [Prepare RGB, depth and masks](../docs/data.md), then [run 150 epochs](../docs/training.md) | Check the fixed 322-scene panel during training |
| Frozen retrieval | [Prepare 430 scenes](../docs/retrieval.md) | Evaluate the frozen encoder on each dataset |
| Automatic segmentation | [Fine-tune on 1,201 scenes](../docs/tasks.md#train-and-resume) | Score final raw queries for 312 scenes |
| Interactive segmentation | [Fine-tune on 1,200 scenes](../docs/tasks.md#train-and-resume) | Evaluate 312 scenes and 10,357 single-object episodes separately |

Run from the checkout root. Compare one or more **complete** validation reports produced by the released weights.

```bash
python reproduce/compare.py results/retrieval/*/metrics.json \
  results/mask3d/evaluation_epoch_0600.json \
  results/multi/evaluation_epoch_1100.json \
  results/single/evaluation_epoch_1100.json
```

The checker rejects partial coverage, changed checkpoints and non-finite scores. It reports signed differences in percentage points, except for the capped number of clicks. The retrieval references use the full archived precision. The downstream references are rounded to two decimals. Compare repeated controls on the same GPU and library versions before interpreting a difference. New training runs produce their own model hashes. Evaluate those with the custom commands in the linked guides.
