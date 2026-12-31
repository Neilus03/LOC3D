"""Plot Figure 7 from the recorded downstream validation curves."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Physical dimensions in PDF points, at the full CVPR text width.
WIDTH, HEIGHT = 495, 125
TASKS = ("AGILE3D", "Mask3D")
Y_LABELS = ("AGILE3D IoU@5 (%)", "Mask3D AP50 (%)")
ENDS = (1100, 600)
LIMITS = ((45, 85), (0, 85))
EPOCHS = [5, 10, 15, 20, 30, 40, 50, 75, 100, 150, 200, 250]
XTICKS = [5, 20, 40, 75, 100, 150, 200, 250]
METHODS = ("LOC3D (ours)", "Scratch", "Concerto-S", "Sonata-S", "Utonia-S")

# Main curves, legend swatches and inset traces share one style per method.
# Each tuple gives color, dash lengths in points, marker and stroke weight.
STYLES = (
    ("#507525", (), "o", 1.65),
    ("#2B3039", (3.8, 1.9), "s", 1.17),
    ("#CB5322", (4.4, 1.4, 1, 1.4), "o", 1.05),
    ("#8656AA", (1.1, 1.6), "o", 1.17),
    ("#346F95", (), "o", 0.98),
)


def read_data(path):
    runs = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as data:
        for row in csv.DictReader(data):
            i = TASKS.index(row["task"])
            k = METHODS.index(row["method"])
            epoch = int(row["epoch"])
            score = float(row["value_percent"])
            if epoch in runs[i, k] or not 0 <= score <= 100:
                raise ValueError(row)
            runs[i, k][epoch] = score
    for i, end in enumerate(ENDS):
        for k in range(len(METHODS)):
            if sorted(runs[i, k]) != EPOCHS + list(range(300, end + 1, 50)):
                raise ValueError(f"Unexpected evaluation schedule for {TASKS[i]}, {METHODS[k]}")
    return runs


def stroke(k, inset=False):
    color, dashes, _, width = STYLES[k]
    if inset:
        width = 0.97 if k == 0 else 0.7
        dashes = tuple(0.7 * v for v in dashes)
    return dict(
        color=color,
        lw=width,
        ls=(0, dashes) if dashes else "-",
        solid_capstyle="round",
        dash_capstyle="butt",
    )


def symbol(k):
    color, _, marker, _ = STYLES[k]
    return dict(marker=marker, ms=(3, 2.7, 2.3, 2.3, 2.3)[k], mfc=color, mec="white", mew=0.36)


def markers(i, k):
    # Stagger markers on overlapping traces, always at real evaluations.
    if not k:
        epochs = EPOCHS
    else:
        selected = (
            ([5, 15, 30], [10, 20, 40, 100], [5, 15, 30, 50, 150], [5, 20, 75]),
            ([30, 50, 75, 150], [30, 50, 100, 200], [50, 75, 100, 150, 200, 250], [40, 75, 250]),
        )
        epochs = selected[i][k - 1]
    return [EPOCHS.index(e) for e in epochs]


def key(fig, i):
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], label=name, **stroke(k), **symbol(k)) for k, name in enumerate(METHODS)]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncols=5,
        frameon=False,
        bbox_to_anchor=((122.1 + i * 250.8) / WIDTH, 1 - 1.8 / HEIGHT),
        fontsize=6.50,
        handlelength=1.52,
        columnspacing=0.50,
        handletextpad=0.28,
        borderaxespad=0,
        borderpad=0,
    )


def setup_main(fig, i):
    pad_top, bottom = 14.3, 22.2
    ax = fig.add_axes(
        [(26.2 + i * 254) / WIDTH, bottom / HEIGHT, 206.1 / WIDTH, (HEIGHT - bottom - pad_top) / HEIGHT]
    )
    ax.set(
        xlim=(5, 250),
        ylim=LIMITS[i],
        xticks=XTICKS,
        yticks=range(45, 86, 5) if i == 0 else range(0, 81, 20),
    )
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=2.13, width=0.53, pad=1.97, direction="out", labelsize=7.03)
    ax.set_xlabel("Downstream training epochs", fontsize=8.15, labelpad=1.44)
    ax.set_ylabel(Y_LABELS[i], fontsize=7.78, labelpad=2.45)
    ax.grid(axis="y", color="#D7DBD8", lw=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    for edge in ax.spines.values():
        edge.set_color("#919A95")
        edge.set_linewidth(0.57)
    return ax


def setup_inset(ax, i):
    left = 0.594 if i else 0.581
    inset = ax.inset_axes([left, 0.112, 0.953 - left, 0.331], zorder=30)
    end = ENDS[i]
    inset.set(
        xlim=(5, end),
        ylim=LIMITS[i],
        xticks=[5, end],
        yticks=[50, 60, 70, 80] if not i else [0, 25, 50, 75],
    )
    inset.set_axisbelow(True)
    inset.tick_params(labelsize=5.64, length=1.35, pad=1.0, direction="out", width=0.43)
    inset.grid(axis="y", color="#E3E6E3", lw=0.34)
    if i == 1:
        inset.tick_params(axis="y", pad=1.45)
    for edge in inset.spines.values():
        edge.set_color("#A4AEA6")
        edge.set_linewidth(0.47)
    for tick in inset.get_xticklabels() + inset.get_yticklabels():
        tick.set_bbox(dict(fc="white", ec="none", pad=0.29))
    inset.set_title(
        f"5–{end} epochs", fontsize=6.42, pad=1.45, bbox=dict(fc="white", ec="none", pad=0.35)
    )
    return inset


def panel(fig, data, i):
    ax = setup_main(fig, i)
    inset = setup_inset(ax, i)
    ax.fill_between(
        EPOCHS,
        [data[i, 0][e] for e in EPOCHS],
        [data[i, 1][e] for e in EPOCHS],
        color="#DAEBD1",
        lw=0,
        zorder=1,
    )
    for k in reversed(range(len(METHODS))):
        values = data[i, k]
        early = [values[e] for e in EPOCHS]
        ax.plot(EPOCHS, early, clip_on=False, zorder=10 - k, **stroke(k))
        ax.plot(
            EPOCHS, early, ls="none", clip_on=False, markevery=markers(i, k), zorder=21 - k, **symbol(k)
        )
        epochs = sorted(values)
        inset.plot(epochs, [values[e] for e in epochs], zorder=9 if k == 1 else 8 - k, **stroke(k, True))
    key(fig, i)


def render(data, path):
    import matplotlib as mpl
    from matplotlib.figure import Figure

    with mpl.rc_context(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "lines.scale_dashes": False,
            "path.simplify": False,
        }
    ):
        fig = Figure(figsize=(WIDTH / 72, HEIGHT / 72))
        for i in range(2):
            panel(fig, data, i)
        fig.savefig(
            path,
            metadata={
                "Creator": "LOC3D",
                "Title": "Downstream training efficiency",
                "CreationDate": None,
            },
            format="pdf",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=HERE / "figure7.csv")
    parser.add_argument("--output", type=Path, default=Path("figure7.pdf"))
    options = parser.parse_args()
    render(read_data(options.scores), options.output)
