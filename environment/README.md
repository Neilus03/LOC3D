# Environment profiles

For LOC3D 1.0.0, follow the [installation guide](../docs/installation.md) from the repository root. The [installer](../scripts/install.sh) creates `.venv`, verifies the patched LitePT sources, and compiles PointROPE and pointops. The [model files](../docs/models.md) are downloaded separately.

| Goal | Profile |
| --- | --- |
| Inference, evaluation and training | [CUDA 12.4](cuda124.txt) includes [shared packages](base.txt) and [pinned versions](constraints.txt). Install [FlashAttention](attention.txt) after PyTorch. |
| Run tests | Add [development dependencies](dev.txt) to the active environment. |
| Prepare raw geometry | Use the [optional geometry packages](data.txt) when required by the [data guide](../docs/data.md). |
| Generate SAM 2 masks | Use the [teacher profile](teacher.txt) in a separate environment. It requires a different PyTorch version. |

For offline hosts, [cache the dependencies](../docs/installation.md#when-the-gpu-host-is-offline) and transfer the weights separately. The [Apptainer recipe](Apptainer.def) uses an existing native installation.
