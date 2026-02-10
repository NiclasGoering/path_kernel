from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_metrics(path: Path) -> np.ndarray:
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=float)
    if data.ndim == 0:
        data = np.atleast_1d(data)
    return data


def moving_stats(x, y, window):
    mask = np.isfinite(x) & np.isfinite(y)
    if not np.any(mask):
        return np.array([]), np.array([]), np.array([])
    x_valid = x[mask]
    y_valid = y[mask]
    order = np.argsort(x_valid)
    x_sorted = x_valid[order]
    y_sorted = y_valid[order]

    window = max(int(window), 1)
    kernel = np.ones(window, dtype=float)
    counts = np.convolve(np.ones_like(y_sorted), kernel, mode="same")
    sum_y = np.convolve(y_sorted, kernel, mode="same")
    sum_y2 = np.convolve(y_sorted**2, kernel, mode="same")

    mean = sum_y / counts
    var = sum_y2 / counts - mean**2
    var = np.maximum(var, 0.0)
    std = np.sqrt(var)
    return x_sorted, mean, std


def plot_series(ax, x, y, color, label=None, linewidth=2.0, linestyle="-", window=50):
    mask = np.isfinite(x) & np.isfinite(y) & (x > 0)
    if not np.any(mask):
        return
    x_s, mean, std = moving_stats(x[mask], y[mask], window)
    ax.plot(x_s, mean, color=color, label=label, linewidth=linewidth, linestyle=linestyle)
    ax.fill_between(
        x_s,
        mean - std,
        mean + std,
        color=color,
        alpha=0.2,
        linewidth=0,
    )


def main() -> None:
    # ---- configuration: replace paths/offsets/labels ----
    OUT_PATH = Path("plots/fig1/fig2.pdf")
    LOG_X = False

    # Panel 1: first entry plots train/test error; remaining entries plot test error only
    PANEL1 = {
        "title": "Panel 1",
        "train_test": {
            "path": Path("/home/goring/path_kernel/runs/modadd_mlp_single_1101_reg_barrlong/20260111_185313_seed1_p97_tf0.500_a1_wd0.05_lcos0/metrics.csv"),
            "label_train": "Train",
            "label_test": "Test",
        },
        "test_only": [
            {"path": Path("/home/goring/path_kernel/runs/modadd_mlp_single_1101_reg_barrlong/20260112_045036_seed1_p97_tf0.500_a1_wd0.05_lcos0_lcosb1/metrics.csv"), "offset": 0.0, "label": r"$\lambda=1.0$"},
            {"path": Path("/home/goring/path_kernel/runs/modadd_mlp_single_1101_reg_barrlong/20260111_185313_seed1_p97_tf0.500_a1_wd0.05_lcos0_lcosb0.01/metrics.csv"), "offset": 0.0, "label": r"$\lambda=0.01$"},

        ],
    }

    # Panel 2: train/test plus test_acc_scrambled (3 curves total)
    PANEL2 = {
        "title": "Panel 2",
        "path": Path("/home/goring/path_kernel/runs/modadd_mlp_single_0601_save/20260106_152818_seed1_p97_tf0.500_a1_wd0.05/metrics.csv"),
        "label_train": "Train",
        "label_test": "Test",
        "label_scrambled": "Test (scrambled)",
    }

    # Panel 3: first entry plots train/test error; remaining entries plot test error only
    PANEL3 = {
        "title": "Panel 3",
        "train_test": {
            "path": Path("/home/goring/path_kernel/runs/modadd_mlp_single_0601_save/20260106_152818_seed1_p97_tf0.500_a1_wd0.05/metrics.csv"),
            "label_train": "Train",
            "label_test": "Test",
        },
        "test_only": [
            {"path": Path("/home/goring/path_kernel/runs/modadd_mlp_single_0601_save/retrain_model_init_from0_to100000_20260106_164855/metrics.csv"), "offset": 0.0, "label": r"$retrain initial$"},
            {"path": Path("/home/goring/path_kernel/runs/modadd_mlp_single_0601_save/retrain_model_test_acc_0.3_from14941_to100000_20260106_165008/metrics.csv"), "offset": 0.0, "label": r"$\lambda=0.1$"},
            {"path": Path("/home/goring/path_kernel/runs/modadd_mlp_single_0601_save/retrain_model_test_acc_0.5_from16167_to100000_20260106_165155/metrics.csv"), "offset": 0.0, "label":  r"$\ell_{test}=0.5$"},
            {"path": Path("/home/goring/path_kernel/runs/modadd_mlp_single_0601_save/retrain_model_test_acc_0.15_from13646_to100000_20260106_164929/metrics.csv"), "offset": 0.0, "label":  r"$\ell_{test}=0.15$"},
        ],
    }

    # Metrics to plot for error/accuracy curves
    TRAIN_FIELD = "train_acc"
    TEST_FIELD = "test_acc"
    SCRAMBLED_FIELD = "test_acc_scrambled"

    # ---- plotting ----
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    axes[0].set_ylim(0.0, 1.0)
    axes[1].set_ylim(0.0, 1.0)
    axes[2].set_ylim(0.0, 1.0)

    blues = plt.cm.get_cmap("Blues")
    oranges = plt.cm.get_cmap("Oranges")
    grays = plt.cm.get_cmap("Greys")

    # Panel 1
    ax = axes[0]
    data = load_metrics(PANEL1["train_test"]["path"])
    plot_series(ax, data["epoch"], data[TRAIN_FIELD], blues(1.0), PANEL1["train_test"]["label_train"])
    plot_series(ax, data["epoch"], data[TEST_FIELD], oranges(1.0), PANEL1["train_test"]["label_test"])
    for idx, entry in enumerate(PANEL1["test_only"]):
        test_data = load_metrics(entry["path"])
        epochs = test_data["epoch"] + float(entry.get("offset", 0.0))
        color = grays(0.25 + 0.5 * (idx / max(1, len(PANEL1["test_only"]) - 1)))
        plot_series(ax, epochs, test_data[TEST_FIELD], color, entry.get("label"))
    ax.set_title(PANEL1["title"])
    ax.set_xlabel("Epoch")
    ax.set_ylabel(TEST_FIELD)
    ax.legend(frameon=False)
    if LOG_X:
        ax.set_xscale("log")

    # Panel 2
    ax = axes[1]
    data = load_metrics(PANEL2["path"])
    plot_series(ax, data["epoch"], data[TRAIN_FIELD], blues(1.0), PANEL2["label_train"])
    plot_series(ax, data["epoch"], data[TEST_FIELD], oranges(1.0), PANEL2["label_test"])
    plot_series(ax, data["epoch"], data[SCRAMBLED_FIELD], grays(0.7), PANEL2["label_scrambled"])
    ax.set_title(PANEL2["title"])
    ax.set_xlabel("Epoch")
    ax.set_ylabel(TEST_FIELD)
    ax.legend(frameon=False)
    if LOG_X:
        ax.set_xscale("log")

    # Panel 3
    ax = axes[2]
    data = load_metrics(PANEL3["train_test"]["path"])
    plot_series(ax, data["epoch"], data[TRAIN_FIELD], blues(1.0), PANEL3["train_test"]["label_train"])
    plot_series(ax, data["epoch"], data[TEST_FIELD], oranges(1.0), PANEL3["train_test"]["label_test"])
    for idx, entry in enumerate(PANEL3["test_only"]):
        test_data = load_metrics(entry["path"])
        epochs = test_data["epoch"] + float(entry.get("offset", 0.0))
        color = grays(0.25 + 0.5 * (idx / max(1, len(PANEL3["test_only"]) - 1)))
        plot_series(ax, epochs, test_data[TEST_FIELD], color, entry.get("label"))
    ax.set_title(PANEL3["title"])
    ax.set_xlabel("Epoch")
    ax.set_ylabel(TEST_FIELD)
    ax.legend(frameon=False)
    if LOG_X:
        ax.set_xscale("log")

    for ax in axes.ravel():
        ax.tick_params(direction="in", which="both", top=False, right=False)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
