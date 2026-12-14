"""The loc3d command. Keep argument parsing independent of CUDA extensions."""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys

from loc3d import __version__, catalog, download
from loc3d.runtime.config import preset

ROUTES = {
    "prepare": ("data.cli", "main"),
    "pretrain": ("pretraining.cli", "main"),
    "export": ("pretraining.export", "main"),
    "train": ("tasks.cli", "train_main"),
    "evaluate-task": ("tasks.cli", "evaluate_main"),
    "probe": ("probes.cli", "main"),
}


def evaluate(args):
    model = catalog()[args.model]
    output = args.output or Path("results") / model.id
    if model.task != "encoder" and not args.output:
        output = output / args.dataset / (args.protocol or "all")
    if model.task == "encoder":
        if args.protocol:
            raise ValueError("--protocol applies only to AGILE3D")
        root = args.data_root or os.environ.get("LOC3D_RETRIEVAL_ROOT")
        if not root:
            raise ValueError("Set LOC3D_RETRIEVAL_ROOT or pass --data-root. See docs/retrieval.md")
        from loc3d.retrieval import evaluate as retrieval
        result = retrieval(args.dataset, Path(root), download(model.id), output, scene=args.scene)
        print(json.dumps(result, default=str, indent=2))
        return
    if args.task or args.scene or args.data_root or args.dataset != "scannet":
        raise ValueError("Task models use ScanNet and the dataset paths in docs/tasks.md")
    if model.task == "mask3d" and args.protocol:
        raise ValueError("--protocol applies only to AGILE3D")
    from loc3d.tasks.cli import evaluate_main
    command = ["--config", str(preset(model.config)), "--checkpoint", str(download(model.id)),
               "--output", str(output)]
    if model.task == "agile3d":
        command += ["--protocol", {"multi-object": "mo", "single-object": "so", None: "all"}[args.protocol]]
    return evaluate_main(command)


def run(argv):
    default = Path(sys.prefix) / "share/loc3d/LitePT"
    if default.is_dir():
        os.environ.setdefault("LOC3D_LITEPT_ROOT", str(default))
    if argv and argv[0] in ROUTES:
        module, function = ROUTES[argv[0]]
        return getattr(importlib.import_module("loc3d." + module), function)(argv[1:])
    parser = argparse.ArgumentParser(prog="loc3d", description="Object-centric point cloud representations")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    commands.add_parser("models", help="show the three model cards")
    for name, description in zip(ROUTES, ["prepare data or dependencies", "train an encoder", "export an encoder",
                                          "fine-tune a task model", "evaluate a custom task checkpoint",
                                          "score or cluster saved descriptors"]):
        commands.add_parser(name, help=description)
    doctor = commands.add_parser("doctor", help="verify the environment and run CUDA kernels")
    doctor.add_argument("--cpu", action="store_true", help="check files and Python only")
    get = commands.add_parser("download", help="fetch and verify one model")
    get.add_argument("model", choices=list(catalog()))
    get.add_argument("--directory", type=Path)
    get.add_argument("--source", help="mirror URL or local safetensors path")
    get.add_argument("--offline", action="store_true")
    choices = [m.mode for m in catalog().values()]
    for command in ("demo", "infer"):
        p = commands.add_parser(command, help="local viewer" if command == "demo" else "save point-aligned predictions")
        p.add_argument("--mode", choices=choices, default="features")
        group = p.add_mutually_exclusive_group()
        group.add_argument("--example", choices=["room"])
        group.add_argument("--input", type=Path, help="PLY or NPZ")
        if command == "demo":
            p.add_argument("--port", type=int, default=8765)
            p.add_argument("--no-browser", action="store_true")
        else:
            p.add_argument("--output", type=Path, required=True)
            p.add_argument("--clicks", type=Path, help="JSON list of clicks in input point order")
            p.add_argument("--query", type=int, help="query point index for cosine similarity")
            p.add_argument("--threshold", type=float, default=.5)
            p.add_argument("--grid", type=float, choices=(.02, .05), help="feature grid in metres (default .05)")
    ev = commands.add_parser("evaluate", help="reproduce a published validation protocol")
    ev.add_argument("--model", required=True, choices=list(catalog()))
    ev.add_argument("--dataset", required=True, choices=("scannet", "s3dis", "scannetpp"))
    ev.add_argument("--task", choices=["retrieval"])
    ev.add_argument("--data-root", type=Path)
    ev.add_argument("--output", type=Path)
    ev.add_argument("--scene", help="single retrieval scene")
    ev.add_argument("--protocol", choices=("multi-object", "single-object"))
    args = parser.parse_args(argv)
    if args.cmd == "models":
        from dataclasses import asdict
        print(json.dumps([asdict(m) for m in catalog().values()], indent=2))
    elif args.cmd == "download":
        print(download(args.model, directory=args.directory, source=args.source, offline=args.offline))
    elif args.cmd == "doctor":
        from .doctor import check
        check(args.cpu)
    elif args.cmd == "evaluate":
        return evaluate(args)
    else:
        from loc3d import room, load_scene, Session, room_clicks, save_result
        scene = load_scene(args.input) if args.input else room()
        if args.cmd == "demo":
            from loc3d.inference.viewer import serve
            return serve(scene, args.mode, args.port, not args.no_browser)
        if (args.query is not None or args.grid is not None) and args.mode != "features":
            parser.error("--query and --grid are for features only")
        if args.clicks and args.mode != "interactive":
            parser.error("--clicks requires --mode interactive")
        clicks = []
        if args.mode == "interactive":
            if args.input and not args.clicks:
                parser.error("supply --clicks for interactive inference on a custom scene")
            clicks = json.loads(args.clicks.read_text()) if args.clicks else room_clicks()
        elif args.mode == "features" and (args.query is not None or not args.input):
            clicks = [{"point_index": args.query}] if args.query is not None else room_clicks()[:1]
        result = Session(scene, args.mode, args.grid or .05).predict(clicks, args.threshold)
        save_result(args.output, result, scene, clicks)
        print(json.dumps({k: list(v.shape) for k, v in result.items() if k != "provenance"}))


def main(argv=None):
    try:
        return run(list(sys.argv[1:] if argv is None else argv))
    except (OSError, ImportError, RuntimeError, ValueError) as error:
        if os.getenv("LOC3D_DEBUG") == "1":
            raise
        print(f"loc3d: {error}", file=sys.stderr)
        if isinstance(error, (ImportError, RuntimeError)):
            print("Check docs/installation.md. Set LOC3D_DEBUG=1 for the full traceback.", file=sys.stderr)
        return 1
