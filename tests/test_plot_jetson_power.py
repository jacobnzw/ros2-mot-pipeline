from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib.axes import Axes
from pytest_mock import MockerFixture

from scripts import plot_jetson_power


def example_power() -> pd.DataFrame:
    rows = []
    for precision in ("fp32", "fp16"):
        for rate in (1.0, 2.0, 3.0):
            for value in (9000, 10000, 11000)[:int(rate)]:
                rows.append({
                    "hardware": "jetson", "source": "hardware", "metric": "power_mw", "n_threads": 2,
                    "precision": precision, "rate": rate, "config": f"{precision}-{rate}", "value": value,
                })
    rows.append({**rows[0], "hardware": "rtx3090", "value": 50000})
    rows.append({**rows[0], "n_threads": 4, "value": 50000})
    return pd.DataFrame(rows)


class TestPlotJetsonPower:
    def test_histograms_compare_rates_normalized_per_configuration(
        self, tmp_path: Path, mocker: MockerFixture
    ) -> None:
        frame = example_power()
        selected = plot_jetson_power.power_data(frame)
        assert len(selected) == 12
        assert set(selected["power_w"]) == {9, 10, 11}
        hist = mocker.patch.object(Axes, "hist", autospec=True, side_effect=Axes.hist)
        paths = plot_jetson_power.plot_power_distribution(frame, tmp_path)
        assert {path.name for path in paths} == {
            "jetson_power_distribution_2_threads.svg", "jetson_power_distribution_2_threads.png",
        }
        assert all(path.stat().st_size > 0 for path in paths)
        assert hist.call_count == 12
        for index, call in enumerate(hist.call_args_list[::2]):
            weights = call.kwargs["weights"]
            assert len(weights) == (index % 3) + 1
            assert sum(weights) == pytest.approx(100)
            assert call.kwargs["label"] == f"{index % 3 + 1}x"
            np.testing.assert_array_equal(call.kwargs["bins"], hist.call_args_list[0].kwargs["bins"])
        axes = [hist.call_args_list[0].args[0], hist.call_args_list[6].args[0]]
        assert [axis.get_title() for axis in axes] == ["FP32", "FP16"]

    def test_rejects_missing_ambiguous_or_invalid_samples(self) -> None:
        frame = example_power()
        target = (frame["precision"] == "fp16") & (frame["rate"] == 3)
        with pytest.raises(ValueError, match="fp16 rate=3: expected exactly one configuration"):
            plot_jetson_power.power_data(frame[~target])
        duplicate = frame[target].head(1).copy()
        duplicate["config"] = "other"
        with pytest.raises(ValueError, match="expected exactly one configuration"):
            plot_jetson_power.power_data(pd.concat([frame, duplicate], ignore_index=True))
        invalid = frame.copy()
        invalid.loc[invalid[target].index[0], "value"] = float("nan")
        with pytest.raises(ValueError, match="power samples must be finite"):
            plot_jetson_power.power_data(invalid)
        invalid.loc[invalid[target].index[0], "value"] = -1
        with pytest.raises(ValueError, match="power samples must be non-negative"):
            plot_jetson_power.power_data(invalid)

    def test_constant_power_produces_a_valid_histogram(self, tmp_path: Path) -> None:
        frame = example_power()
        frame["value"] = 10000
        paths = plot_jetson_power.plot_power_distribution(frame, tmp_path)
        assert all(path.stat().st_size > 0 for path in paths)
