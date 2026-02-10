from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_metrics(path: Path) -> np.ndarray:
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=float)
    if data.ndim == 0:
        data = np.atleast_1d(data)
    return data


def plot_series_with_ribbon(ax, x, mean, sem, color, label=None, linewidth=2.0):
    mask = np.isfinite(x) & np.isfinite(mean) & (x > 0)
    if np.any(mask):
        ax.plot(x[mask], mean[mask], color=color, label=label, linewidth=linewidth)
    ribbon_mask = mask & np.isfinite(sem)
    if np.any(ribbon_mask):
        ax.fill_between(
            x[ribbon_mask],
            mean[ribbon_mask] - sem[ribbon_mask],
            mean[ribbon_mask] + sem[ribbon_mask],
            color=color,
            alpha=0.2,
            linewidth=0,
        )


def aggregate_runs(paths, fields):
    runs = [load_metrics(path) for path in paths]
    for path, data in zip(paths, runs):
        missing = [field for field in fields if field not in data.dtype.names]
        if missing:
            raise ValueError(f"Missing metrics {missing} in {path}")

    epoch_values = {field: {} for field in fields}
    for data in runs:
        epochs = data["epoch"]
        for idx, epoch in enumerate(epochs):
            if not np.isfinite(epoch):
                continue
            for field in fields:
                value = data[field][idx]
                if not np.isfinite(value):
                    continue
                epoch_values[field].setdefault(epoch, []).append(value)

    epochs = np.array(sorted({epoch for field_map in epoch_values.values() for epoch in field_map}))
    means = {}
    sems = {}
    for field, field_map in epoch_values.items():
        mean = np.full(len(epochs), np.nan)
        sem = np.full(len(epochs), np.nan)
        for idx, epoch in enumerate(epochs):
            values = field_map.get(epoch, [])
            if not values:
                continue
            arr = np.array(values, dtype=float)
            mean[idx] = np.mean(arr)
            if len(arr) > 1:
                sem[idx] = np.std(arr, ddof=1) / np.sqrt(len(arr))
        means[field] = mean
        sems[field] = sem
    return epochs, means, sems


def plot_panel(
    ax_acc, ax_metric, epochs, means, sems, title, metric, colors, metric_color, x_max
):
    plot_series_with_ribbon(
        ax_acc, epochs, means["train_acc"], sems["train_acc"], colors["train"], label="Train"
    )
    plot_series_with_ribbon(
        ax_acc, epochs, means["test_acc"], sems["test_acc"], colors["test"], label="Test"
    )
    ax_acc.set_xscale("log")
    ax_acc.set_title(title)
    ax_acc.set_ylim(0.0, 1.02)

    plot_series_with_ribbon(ax_metric, epochs, means[metric], sems[metric], metric_color)
    ax_metric.set_xscale("log")
    test_acc = means["test_acc"]
    mask = np.isfinite(epochs) & np.isfinite(test_acc) & (epochs > 0)
    if np.any(mask):
        ep_valid = epochs[mask]
        acc_valid = test_acc[mask]
        order = np.argsort(ep_valid)
        ep_valid = ep_valid[order]
        acc_valid = acc_valid[order]
        cross_mask = acc_valid > 0.5
        if np.any(cross_mask):
            cross_epoch = ep_valid[cross_mask][0]
            for ax in (ax_acc, ax_metric):
                ax.axvline(
                    cross_epoch,
                    color="#7f7f7f",
                    linestyle="--",
                    linewidth=1.2,
                    alpha=0.9,
                )
                ax.axvspan(
                    cross_epoch,
                    x_max,
                    color="#b0b0b0",
                    alpha=0.9,
                    zorder=0,
                )


MODEL_PANELS = [
    {
        "title": "FFNN on MNIST",
        "paths": [
            Path("/home/goring/path_kernel/runs/antigrokking_mnist/antigrokking_20251228_194225_seed0_mnist_ts1000_a1_wd0/metrics.csv"),
        ],
    },
    {
        "title": "Transformer on modular addition",
        "paths": [
            Path("/home/goring/path_kernel/runs_final/modadd_transformer_0401_long/20260104_170510_seed0_p97_tf0.500_dm256_nl2_nh4_wd0.005/metrics.csv"),
            Path("/home/goring/path_kernel/runs_final/modadd_transformer_0401_long/20260105_041017_seed1_p97_tf0.500_dm256_nl2_nh4_wd0.005/metrics.csv"),
            Path("/home/goring/path_kernel/runs_final/modadd_transformer_0401_long/20260105_144620_seed2_p97_tf0.500_dm256_nl2_nh4_wd0.005/metrics.csv"),

        ],
    },
    {
        "title": "Resnet18 on Cifar10",
        "paths": [
            Path("/home/goring/path_kernel/runs_final/cifar10_resnet18_grokking_0401_bn_long/grokking_20260104_170539_7542_seed0_bn1_wd0.1_lstab0_lbal0_grok_alpha8_n50000/metrics.csv"),
             Path("/home/goring/path_kernel/runs_final/cifar10_resnet18_grokking_0401_bn_long/grokking_20260104_170539_8620_seed2_bn1_wd0.1_lstab0_lbal0_grok_alpha8_n50000/metrics.csv"),
              Path("/home/goring/path_kernel/runs_final/cifar10_resnet18_grokking_0401_bn_long/grokking_20260104_170540_4111_seed1_bn1_wd0.1_lstab0_lbal0_grok_alpha8_n50000/metrics.csv")
        ],
    },
]
METRIC = "gate_effective_rank" # "gate_within_class_hamming"  ##"gate_effective_rank"  #ode_bottleneck_off #G_S_train
OUT_PATH = Path("plots/fig1/fig1_5.pdf")


def main() -> None:
    if len(MODEL_PANELS) != 3:
        raise ValueError("MODEL_PANELS must contain exactly three entries.")

    data_list = []
    for panel in MODEL_PANELS:
        paths = panel["paths"]
        if not paths:
            raise ValueError("Each panel must include at least one metrics.csv path.")
        epochs, means, sems = aggregate_runs(paths, ["train_acc", "test_acc", METRIC])
        data_list.append(
            {
                "title": panel["title"],
                "epochs": epochs,
                "means": means,
                "sems": sems,
            }
        )

    blues = plt.cm.get_cmap("Blues")
    oranges = plt.cm.get_cmap("Oranges")
    colors = {"train": blues(1.0), "test": oranges(1.0)}
    metric_color = "#000000"

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(12, 6),
        sharex="col",
        constrained_layout=True,
    )

    for idx, data in enumerate(data_list):
        ax_acc = axes[0, idx]
        ax_metric = axes[1, idx]
        epochs = data["epochs"]
        x_min = np.min(epochs[epochs > 0]) if np.any(epochs > 0) else 1.0
        x_max = np.max(epochs) if len(epochs) else 1.0
        plot_panel(
            ax_acc,
            ax_metric,
            epochs,
            data["means"],
            data["sems"],
            data["title"],
            METRIC,
            colors,
            metric_color,
            x_max,
        )
        ax_acc.set_xlim(x_min, x_max)
        ax_metric.set_xlim(x_min, x_max)

    axes[0, 0].set_ylabel("Accuracy")
    axes[1, 0].set_ylabel(METRIC)
    for ax in axes[1, :]:
        ax.set_xlabel("Epoch")
    for ax in axes.ravel():
        ax.tick_params(direction="in", which="both", top=False, right=False)

    axes[0, 0].legend(loc="lower right", frameon=False)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
