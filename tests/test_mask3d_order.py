"""The final Mask3D validation follows the last training batch."""
import torch

from loc3d.registry import for_mode
from loc3d.runtime.config import preset
from loc3d.tasks.mask3d.evaluate import _serialization_order


def test_epoch_permutations_match_training_iterator(monkeypatch, tmp_path):
    # Avoid touching Python, NumPy or CUDA state outside this CPU test.
    monkeypatch.setattr("loc3d.tasks.mask3d.evaluate.set_seed", torch.random.default_generator.manual_seed)
    model = for_mode("instances")
    config = {"experiment": {"seed": 42}, "eval": {"replay_epoch_order": True},
              "data": {"val_split": str(preset("splits/scannet_val.txt"))}}
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(642)
        loader = torch.utils.data.DataLoader(range(1201), batch_size=5, shuffle=True)
        for _ in loader:
            torch.randperm(4)
            torch.randperm(4)
        expected = torch.get_rng_state()
        torch.random.default_generator.manual_seed(42)
        record = _serialization_order(config, model.sha256, model.epoch)
        assert record == {"mode": "final_training_epoch", "seed": 642,
                          "training_batches": 241, "order_permutations": 482}
        assert torch.equal(torch.get_rng_state(), expected)
        for digest, epoch in (("custom", 600), (model.sha256, 1)):
            assert _serialization_order(config, digest, epoch)["mode"] == "standalone"
        config["eval"]["replay_epoch_order"] = False
        assert _serialization_order(config, model.sha256, 600)["mode"] == "standalone"
        config["eval"]["replay_epoch_order"] = True
        split = tmp_path / "one.txt"
        split.write_text("scene0651_02\n")
        config["data"]["val_split"] = str(split)
        assert _serialization_order(config, model.sha256, 600)["mode"] == "standalone"
        assert torch.equal(torch.get_rng_state(), expected)
