"""Regenerate human-facing tables from the packaged model cards."""
from pathlib import Path
import argparse
import json

ROOT = Path(__file__).resolve().parents[1]
models = json.loads((ROOT / "src/loc3d/resources/models.json").read_text())


def render():
    yield "| Model and training | ScanNet v2 | Weights |"
    yield "| --- | --- | --- |"
    for m in models:
        name = m["title"]
        card = f'docs/models.md#{m["id"]}'
        config = 'configs/' + m['config']
        train = f'{m["training"]} · {m["epoch"]:,} epochs'
        download = f'[{m["bytes"] / 1_000_000:.1f} MB]({m["url"]})'
        yield f'| [{name}]({card})<br>[{train}]({config}) | **{m["headline"]}** | {download} |'


def update(check):
    path = ROOT / 'README.md'
    old = path.read_text()
    start, end = '<!-- models:start -->', '<!-- models:end -->'
    before, after = old.split(start)[0], old.split(end)[1]
    new = before + start + '\n\n' + '\n'.join(render()) + '\n\n' + end + after
    if check and old != new:
        raise SystemExit('Refresh README with python scripts/model_table.py')
    if not check:
        path.write_text(new)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    update(parser.parse_args().check)
