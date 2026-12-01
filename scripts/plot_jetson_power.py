#!/usr/bin/env python3
"""Plot Jetson power distributions from evaluated results."""

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
PRECISIONS = ("fp32", "fp16")
RATES = (1.0, 2.0, 3.0)
BIN_WIDTH_W = 0.25


def power_data(frame: pd.DataFrame) -> pd.DataFrame:
    """Select and validate two-thread Jetson power samples."""
    data = frame[
        (frame["hardware"] == "jetson")
        & (frame["source"] == "hardware")
        & (frame["metric"] == "power_mw")
        & (frame["n_threads"] == 2)
        & frame["precision"].isin(PRECISIONS)
        & frame["rate"].isin(RATES)
    ].copy()
    for precision in PRECISIONS:
        for rate in RATES:
            samples = data[(data["precision"] == precision) & (data["rate"] == rate)]
            label = f"{precision} rate={rate:g}"
            if (
                samples.empty
                or samples["config"].isna().any()
                or samples["config"].eq("").any()
                or samples["config"].nunique() != 1
            ):
                raise ValueError(f"{label}: expected exactly one configuration with power samples")
            if samples["value"].isna().any() or not samples["value"].map(math.isfinite).all():
                raise ValueError(f"{label}: power samples must be finite")
            if (samples["value"] < 0).any():
                raise ValueError(f"{label}: power samples must be non-negative")
    data["power_w"] = data["value"] / 1000
    return data


def plot_power_distribution(frame: pd.DataFrame, output_dir: Path) -> list[Path]:
    """Plot independently normalized, overlaid replay-rate histograms per precision."""
    data = power_data(frame)
    lower = math.floor(data["power_w"].min() / BIN_WIDTH_W) * BIN_WIDTH_W
    upper = math.ceil(data["power_w"].max() / BIN_WIDTH_W) * BIN_WIDTH_W
    bins = np.arange(lower, max(upper, lower + BIN_WIDTH_W) + BIN_WIDTH_W / 2, BIN_WIDTH_W)

    sns.set_theme(style="darkgrid")
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True, sharey=True)
    colors = sns.color_palette("deep", len(RATES))
    for axis, precision in zip(axes, PRECISIONS, strict=True):
        for rate, color in zip(RATES, colors, strict=True):
            samples = data[(data["precision"] == precision) & (data["rate"] == rate)]
            weights = np.full(len(samples), 100.0 / len(samples))
            axis.hist(
                samples["power_w"], bins=bins, weights=weights, histtype="stepfilled",
                alpha=0.25, color=color, label=f"{rate:g}x",
            )
            axis.hist(samples["power_w"], bins=bins, weights=weights, histtype="step", color=color, linewidth=1.2)
        axis.set(title=precision.upper(), xlabel="Power draw [W]")
    axes[0].set_ylabel("Samples per bin [%]")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, title="Replay rate", loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=3)
    figure.suptitle("Jetson power distribution (2 threads; all sequences)")
    figure.tight_layout(rect=(0, 0, 1, 0.8))
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [output_dir / f"jetson_power_distribution_2_threads.{extension}" for extension in ("svg", "png")]
    for path in paths:
        figure.savefig(path, bbox_inches="tight", dpi=200)
    plt.close(figure)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path, help="Evaluated results Parquet file")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "figures")
    args = parser.parse_args()
    try:
        frame = pd.read_parquet(
            args.parquet,
            filters=[
                ("hardware", "=", "jetson"), ("source", "=", "hardware"),
                ("metric", "=", "power_mw"), ("n_threads", "=", 2),
            ],
        )
        for path in plot_power_distribution(frame, args.output_dir):
            print(f"Wrote {path}")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
