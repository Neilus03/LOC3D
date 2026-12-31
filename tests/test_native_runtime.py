"""Opt-in CUDA checks using pinned sources and checkpoints, never research runs."""
import gc
import json
import os
from pathlib import Path
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(os.environ.get("LOC3D_NATIVE_CHECKS") != "1" or not torch.cuda.is_available(),
                               reason="Opt-in native CUDA verification")


def cloud():
    axes = torch.arange(16, dtype=torch.float32)
    points = torch.stack(torch.meshgrid(axes, axes, axes, indexing="ij"), dim=-1).reshape(-1, 3) * .2
    generator = torch.Generator().manual_seed(42)
    features = torch.rand((len(points), 6), generator=generator)
    features[:, 3:] = torch.nn.functional.normalize(features[:, 3:], dim=1)
    return points, features


@pytest.fixture(autouse=True)
def cleanup():
    torch.set_num_threads(2)
    yield
    gc.collect()
    torch.cuda.empty_cache()


def task_config(task, name, tmp_path, frozen):
    from loc3d.runtime.config import load_config
    from loc3d.data.cli import decoder_main
    from loc3d.runtime.records import config_sha256
    config = load_config(ROOT / f"configs/tasks/{task}.yaml", expand_env=False)
    template = tmp_path / f"{task}.pt"
    decoder_main(["--task", task, "--output", str(template)])
    source = Path(os.environ.get("LOC3D_LITEPT_ROOT", Path(__import__("sys").prefix) / "share/loc3d/LitePT")).parent
    config["model"]["litept_root"] = str(source / "LitePT")
    if task == "mask3d":
        config["initialization"].update(backbone_source="scratch", backbone_checkpoint=None,
            freeze_backbone=frozen, decoder_template=str(template))
    else:
        if name == "litept":
            config["encoder_initialization"].update(kind="scratch", checkpoint=None)
        config["model"]["freeze_encoder"] = frozen
    if name != "litept":
        from loc3d.models.backbones import comparison_config
        from loc3d.runtime.config import expand_environment
        comparison_config(config, name)
        config[name] = expand_environment(config[name])
    config["_config_sha256"] = config_sha256(config)
    return config, {"litept_root": source / "LitePT", "decoder_initialization": template}


@pytest.mark.parametrize(("task", "readout", "frozen"), [
    ("mask3d", "dec0", False), ("mask3d", "dec0", True), ("mask3d", "dec0_3", True),
    ("agile3d", None, False), ("agile3d", None, True),
])
def test_task_native_forward_loss_optimizer_and_freezing(task, readout, frozen, tmp_path):
    task_step("litept", task, readout, frozen, tmp_path)


@pytest.mark.skipif(os.environ.get("LOC3D_COMPARISON_CHECKS") != "1", reason="External comparison models")
@pytest.mark.parametrize("task", ["mask3d", "agile3d"])
@pytest.mark.parametrize(("name", "frozen"), [
    ("sonata", False), ("concerto", False), ("utonia", False), ("utonia", True),
])
def test_comparison_task_step(name, frozen, task, tmp_path):
    task_step(name, task, "dec0", frozen, tmp_path)


@pytest.mark.skipif(os.environ.get("LOC3D_SPARSE_CHECKS") != "1", reason="External sparse convolutions")
@pytest.mark.parametrize(("name", "frozen", "task"), [
    ("segment3d", False, "mask3d"), ("segment3d", True, "mask3d"), ("mosaic3d", True, "mask3d"),
    ("segment3d", False, "agile3d"), ("segment3d", True, "agile3d"),
])
def test_sparse_task_step(name, frozen, task, tmp_path):
    task_step(name, task, "dec0", frozen, tmp_path)


def task_step(name, task, readout, frozen, tmp_path):
    from loc3d.tasks.agile3d.engine import state_sha256
    config, paths = task_config(task, name, tmp_path, frozen)
    points, features = cloud()
    count = len(points)
    points = points.repeat(2, 1).cuda(); features = features.repeat(2, 1).cuda()
    offsets = torch.tensor([count, count * 2], device="cuda")
    if task == "mask3d":
        from loc3d.tasks.mask3d.factory import build_model
        from loc3d.tasks.mask3d.losses.mask3d_segment_loss import Mask3DSegmentSetCriterion
        from loc3d.tasks.mask3d.data.segment_targets import build_segment_instance_targets
        config["model"]["mask_readout"] = readout
        model, _ = build_model(config, torch.device("cuda"))
        from loc3d.models.backbones import TASK_COMPARISONS
        width = TASK_COMPARISONS.get(name, 540 if readout == "dec0_3" else 72)
        assert model.decoder.mask_features_head.in_features == width
        groups = model.parameter_groups(backbone_lr=1e-4, decoder_lr=1e-4)
        optimizer = torch.optim.AdamW(groups)
        model.train()
        before = state_sha256(model.backbone.state_dict())
        segments = (torch.arange(count, device="cuda") // 8).repeat(2)
        predictions = model(points, features, segments, scene_offsets=offsets)
        truth = torch.where(torch.arange(count, device="cuda") < count // 2, 1, 2)
        targets = [build_segment_instance_targets(truth, segments[:count])] * 2
        losses = Mask3DSegmentSetCriterion()(predictions, targets)
        loss = losses["loss_total"]
    else:
        from loc3d.tasks.agile3d.model import Agile3DModel
        from loc3d.tasks.agile3d.trainer import optimizer_for
        from loc3d.evaluation.agile3d_decoder import compute_agile3d_losses
        model = Agile3DModel(config, paths).cuda().train()
        optimizer = optimizer_for(model, config)
        before = state_sha256(model.backbone.state_dict())
        grid = torch.floor(points / .05).int()
        tokens, xyz = model.encode_batch(grid, points, features, offsets)
        losses = []
        for feature, coord in zip(tokens, xyz):
            clicks = {0: [], 1: [0]}
            result = model.decode(feature, coord, clicks, {0: [], 1: [0]})
            truth = torch.zeros(len(feature), dtype=torch.long, device="cuda")
            truth[:len(feature) // 2] = 1
            losses.append(compute_agile3d_losses(result, truth, scene_xyz=coord, clicks=clicks)[0])
        loss = sum(losses)
    assert torch.isfinite(loss)
    if name == "litept":
        rope = [m for m in model.backbone.modules() if m.__class__.__name__ == "PointROPE"]
        assert rope and all(m.__class__.__module__.endswith("pointrope_cuda") for m in rope)
    loss.backward()
    decoder_gradients = [p.grad for p in model.decoder.parameters() if p.grad is not None]
    assert decoder_gradients and all(torch.isfinite(gradient).all() for gradient in decoder_gradients)
    assert sum(float(gradient.abs().sum()) for gradient in decoder_gradients) > 0
    backbone_gradients = [p.grad for p in model.backbone.parameters() if p.grad is not None]
    assert bool(backbone_gradients) != frozen
    if backbone_gradients:
        assert all(torch.isfinite(gradient).all() for gradient in backbone_gradients)
    optimizer.step()
    assert (state_sha256(model.backbone.state_dict()) == before) == frozen
    del model, optimizer, loss


@pytest.mark.parametrize("variant", ["full", "no_projection", "no_loss_normalization"])
def test_native_pretraining_objectives(variant, tmp_path):
    from loc3d.training.sampling_ablation import configure_objective
    recipe = "sam2"
    from loc3d.pretraining.model import LitePTContrastiveModel
    from loc3d.pretraining.sources import SceneSource, RawFrame
    from loc3d.pretraining.sampling import training_batch
    from loc3d.pretraining.settings import sampling_config_for_profile
    points, features = cloud()
    count = len(points)
    masks = (np.arange(count // 2), np.arange(count // 2, count))
    keys = ("sam2",) if recipe == "sam2" else ("g02", "g05", "g08")
    frames = tuple(RawFrame(granularity=key, physical_frame_id="0:0", split="train",
        visible_indices=np.arange(count), proposal_offsets=np.array([0,count//2,count]),
        proposal_point_indices=np.concatenate(masks)) for key in keys)
    scene = SceneSource(scene_id="scene_00000", manifest_path=tmp_path / "source.json", manifest_sha256="a"*64,
        points=points.numpy(), features=features.numpy(), labels_by_key={}, raw_frames=frames,
        colors=np.uint8(features[:,:3].numpy()*255), normals=features[:,3:].numpy(), crop_mode="full_scene")
    cells = tuple("2d/" + key for key in keys)
    grid_size = .02 if recipe != "hierarchy" else .05
    groups, batch, cell = None, None, None
    if recipe == "multiscale":
        cell, batch = training_batch(scene=scene, epoch=21, points=points.cuda(), device=torch.device("cuda"),
            sampling=sampling_config_for_profile("pf_hnm_512_p16_v1"), cells=cells)
    else:
        from loc3d.data.contrastive_sampler_v2 import FrameProposalCatalog, sample_multigranular_frame_group_plan
        catalogs = {"2d/" + f.granularity: (FrameProposalCatalog("2d/" + f.granularity,
            f.physical_frame_id, torch.as_tensor(f.visible_indices, device="cuda"), torch.as_tensor(f.proposal_offsets, device="cuda"),
            torch.as_tensor(f.proposal_point_indices, device="cuda")),) for f in frames}
        plan = sample_multigranular_frame_group_plan(scene_id=scene.scene_id, epoch=0, seed=42,
            points=points.cuda(), frames_by_cell=catalogs, cells=cells, total_proposal_quota=2*len(cells),
            grid_size=grid_size, require_hierarchy_routes=recipe=="hierarchy",
            require_negative_proposal_membership=True)
        groups = plan.groups
    model = LitePTContrastiveModel(litept_root=Path(os.environ["LOC3D_LITEPT_ROOT"]), grid_size=grid_size,
        token_pure_dec0=recipe != "multiscale", token_pure_cells=cells,
        multiscale_supervision=recipe == "multiscale", hierarchy_supervision=recipe == "hierarchy").cuda().train()
    configure_objective(model, variant)
    result = model(points.cuda(), features.cuda(), batch, source_cell=cell, frame_groups=groups,
        supervision_step=21, supervision_total_steps=100, hierarchy_ramp_fraction=1.)
    loss = result["loss_total"]
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in model.backbone.parameters())
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def task_fixture(task, root):
    from plyfile import PlyData, PlyElement
    from loc3d.runtime.records import file_sha256, write_json
    points, features = cloud()
    points, features = points.numpy(), features.numpy()
    count = len(points)
    labels = np.where(np.arange(count) < count//2, 1, 2).astype(np.int64)
    scans, normals, targets = root/"scans", root/"normals", root/"targets"
    scans.mkdir(); normals.mkdir(); targets.mkdir()
    rows = {}
    scenes = [f"scene000{i}_00" for i in range(3)]
    for scene in scenes:
        if task == "mask3d":
            folder = scans/scene; folder.mkdir()
            arrays = {"points":points, "colors":np.uint8(features[:,:3]*255),
                      "normals":features[:,3:]}
            for key,array in arrays.items(): np.save(folder/f"{key}.npy",array)
            write_json(folder/"scene_meta.json", {"schema":"loc3d_scannet_geometry/v1",
                "scene_id":scene,"num_points":count,"granularities":[.5],"label_files":{},
                "artifacts_sha256":{key:file_sha256(folder/f"{key}.npy") for key in arrays}})
            np.savez(targets/f"{scene}.npz",instance_ids=labels, segment_ids=np.arange(count)//8,
                instance_class_pairs=np.array([[1,4],[2,5]],dtype=np.int64))
            rows[scene] = {"cache_file":f"{scene}.npz","num_points":count,
                           "sha256":file_sha256(targets/f"{scene}.npz")}
        else:
            vertex = np.zeros(count,dtype=[("x","f4"),("y","f4"),("z","f4"),
                ("R","u1"),("G","u1"),("B","u1"),("label","i4")])
            for index,key in enumerate(("x","y","z")):vertex[key]=points[:,index]
            for index,key in enumerate(("R","G","B")):vertex[key]=np.uint8(features[:,index]*255)
            vertex["label"]=labels
            PlyData([PlyElement.describe(vertex,"vertex")]).write(scans/f"{scene}.ply")
            folder=normals/scene; folder.mkdir()
            np.save(folder/"normal.npy",features[:,3:]); np.save(folder/"coord.npy",points)
    train, val = root/"train.txt", root/"val.txt"
    if task == "mask3d":
        train.write_text("\n".join(scenes[:2])+"\n");val.write_text(scenes[2]+"\n")
        write_json(targets/"manifest.json",{"cache_version":1,"eval_benchmark":"scannet20","scenes":rows})
    else:
        train=root/"train.json";val=root/"val.json"
        write_json(train,{scene+"_obj_2":None for scene in scenes[:2]})
        write_json(val,{scenes[2]+"_obj_2":None})
    return scans,normals,targets,train,val


@pytest.fixture
def recovery_algorithms(task):
    """Isolate checkpoint restoration from CUDA reduction-order variation."""
    if task != "mask3d":
        yield
        return
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


@pytest.mark.parametrize("task", ["mask3d", "agile3d"])
def test_public_task_train_evaluate_and_resume(task, tmp_path, recovery_algorithms):
    from loc3d.tasks.cli import train_main,evaluate_main
    from loc3d.runtime.records import write_json
    config,paths=task_config(task,"litept",tmp_path,True)
    scans,normals,targets,train,val=task_fixture(task,tmp_path)
    if task == "mask3d":
        config["data"].update(scans_root=str(scans),train_split=str(train),val_split=str(val),
            scannet_gt_cache_root=str(targets),augmentations=False,preload=False,preload_workers=0)
        config["train"].update(max_epochs=2,batch_scenes_per_step=2,num_workers=0,eval_every_epochs=1,save_every_epochs=1)
        config["initialization"]["decoder_template"]=str(paths["decoder_initialization"])
        checkpoint_name,first_name="latest.pt","epoch_0001.pt"
    else:
        config["paths"].update(litept_root=str(paths["litept_root"]),scan_folder=str(scans),normal_root=str(normals),
            train_list=str(train),val_list=str(val),decoder_initialization=str(paths["decoder_initialization"]),
            single_object_root=None)
        config["protocol"].update(epochs=2,batch_size=2,val_epochs=1,lr_drop=[1],max_num_clicks=20)
        config["runtime"]["num_workers"]=0
        checkpoint_name,first_name="checkpoint.pth","checkpoint0001.pth"
    recipe=tmp_path/"recipe.json";write_json(recipe,config)
    continuous,recovered,evaluated=tmp_path/"continuous",tmp_path/"recovered",tmp_path/"evaluation"
    train_main(["--config",str(recipe),"--output",str(continuous)])
    final=torch.load(continuous/"checkpoints"/checkpoint_name,map_location="cpu",weights_only=False)
    first=continuous/"checkpoints"/first_name
    assert final["validation_completed"]
    with pytest.raises(FileExistsError):
        train_main(["--config",str(recipe),"--output",str(continuous)])
    evaluate_main(["--config",str(recipe),"--checkpoint",str(continuous/"checkpoints"/checkpoint_name),
        "--output",str(evaluated),"--protocol","mo"])
    result=json.loads(next(evaluated.glob("evaluation_epoch_*.json")).read_text())
    assert result["epoch"]==2
    train_main(["--config",str(recipe),"--resume",str(first),"--output",str(recovered)])
    resumed=torch.load(recovered/"checkpoints"/checkpoint_name,map_location="cpu",weights_only=False)
    key="model_state_dict" if task=="mask3d" else "model"
    for name,value in final[key].items():
        torch.testing.assert_close(resumed[key][name],value,rtol=1e-5,atol=1e-6)
    optimizer_key="optimizer_state_dict" if task=="mask3d" else "optimizer"
    for index,state in final[optimizer_key]["state"].items():
        for name,value in state.items():
            torch.testing.assert_close(resumed[optimizer_key]["state"][index][name],value,rtol=1e-5,atol=1e-6)
    assert json.loads((recovered/"status.json").read_text())["complete"]


@pytest.mark.parametrize("dataset, expected", [
    ("s3dis", "96407cbeed2b178687446344b270ab24b94e77c58c17c23789ca1daebfad7dab"),
    ("kitti360", "b4f788330ca04ede09364b2be2695d45aefc6d254c475f8db4515a308702e571"),
])
def test_transfer_decoder_initialization(dataset, expected):
    """Tables 4 and 14 use different initializations of the 540-D Mask3D readout."""
    from loc3d.runtime.config import load_config
    from loc3d.tasks.agile3d.engine import set_seed
    from loc3d.transfer import mask

    set_seed(42)
    config = load_config(ROOT / "configs/tasks/mask3d.yaml", expand_env=False)
    model = mask.build(config, os.environ["LOC3D_LITEPT_ROOT"], None, True, "cuda", dataset=dataset)
    assert model.decoder_state_hash() == expected
