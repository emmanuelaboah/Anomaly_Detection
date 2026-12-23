"""Plot matched test samples and the distribution of ranking scores."""

from pathlib import Path

from matplotlib.figure import Figure

from .copod import MODELS, REVERSAL, SHIFT

INK = "#152E42"
TEXT = "#435F73"
BLUE = "#0B7082"
RUST = "#BA4821"


def comparison_figure(sample, metrics):
    """Plot one seed's test points and aggregate average precision over all seeds."""
    fig = Figure(figsize=(10, 6.8), facecolor="white")
    fig.text(0.055, 0.925, "What makes a point unusual?", size=21, weight="bold", color=INK)
    fig.text(
        0.055,
        0.87,
        "Same normal observations. Same 10% anomaly rate. Two different changes.",
        color=TEXT,
        size=12,
    )
    for i, (scenario, anomalous) in enumerate(
        (
            (SHIFT, sample.shifted),
            (REVERSAL, sample.reversed_pair),
        )
    ):
        x = 0.055 + i * 0.49
        fig.text(x, 0.792, scenario, color=INK, size=13, weight="bold")
        ax = fig.add_axes((x + 0.023, 0.385, 0.375, 0.365))
        ax.set_facecolor("#F4F8FA")
        ax.scatter(*sample.normal.T, s=8, color=BLUE, alpha=0.35, linewidth=0)
        ax.scatter(*anomalous.T, s=20, marker="x", color=RUST, alpha=0.9, linewidth=0.9)
        ax.set(xlim=(-4, 6.5), ylim=(-4, 6.5), xticks=range(-4, 7, 2), yticks=range(-4, 7, 2))
        ax.spines[:].set_visible(False)
        ax.grid(color="white", lw=1.2)
        ax.set_axisbelow(True)
        ax.tick_params(colors=TEXT, labelsize=9, length=0, pad=4)

        subset = metrics[metrics.scenario == scenario]
        for j, model in enumerate(MODELS):
            y = 0.231 - j * 0.05
            values = subset.loc[subset.model == model, "average_precision"].to_numpy()
            fig.text(x, y, model, size=10, color=INK, va="center")
            scale = fig.add_axes((x + 0.146, y - 0.019, 0.204, 0.038))
            scale.set(xlim=(-0.04, 1.04), ylim=(-1, 1))
            scale.set_axis_off()
            scale.plot([0, 1], [0, 0], lw=2, color="#D9E4E8")
            scale.plot([values.min(), values.max()], [0, 0], lw=4, color="#73B6BE")
            scale.scatter([values.mean()], [0], color=BLUE, s=60, zorder=3)
            fig.text(
                x + 0.411,
                y,
                f"{values.mean():.3f}",
                size=10,
                color=INK,
                ha="right",
                weight="bold",
                va="center",
            )
    fig.text(0.055, 0.288, "Average precision", size=11, color=INK, weight="bold")
    fig.text(0.548, 0.288, "Average precision", size=11, color=INK, weight="bold")
    fig.text(0.055, 0.049, "●  Normal", size=10, color=BLUE)
    fig.text(0.165, 0.049, "×  Anomaly", size=10, color=RUST)
    fig.text(
        0.305,
        0.049,
        "Seed 0 shown above. Teal spans show the range over 10 seeds. Dots show means.",
        size=9,
        color=TEXT,
    )
    return fig


def save_plot(fig, path="plots", tight_layout=True, fig_extension="png", resolution=400):
    """Save the active pyplot figure under the original filename convention."""
    import matplotlib.pyplot as plt

    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    if tight_layout:
        plt.tight_layout()
    plt.savefig(directory / f"{fig}.{fig_extension}", format=fig_extension, dpi=resolution)


def save_data(df, name=None, path="./dataset/swat_data/", file_extension="csv"):
    if not name:
        raise ValueError("A dataset name is required")
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    df.to_csv(directory / f"{name}.{file_extension}")
