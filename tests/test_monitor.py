import argparse

import pytest

from scripts.monitor import FIELDS, build_parser, get_jetson_stats, hardware_label, make_sample_row, positive_float


class TestMonitor:
    def test_parser_requires_hardware_with_common_output_name(self) -> None:
        args = build_parser().parse_args(["--config", "baseline", "--hardware", "rtx3090"])

        assert args.hardware == "rtx3090"
        assert args.out_name == "device_metrics"
        assert args.freq == 1.0
        with pytest.raises(SystemExit):
            build_parser().parse_args(["--config", "baseline"])

    def test_frequency_must_be_finite_and_positive(self) -> None:
        assert positive_float("0.5") == 0.5
        for value in ("0", "-1", "nan", "inf", "invalid"):
            with pytest.raises(argparse.ArgumentTypeError):
                positive_float(value)

    def test_parser_accepts_detected_gpu_name_and_rejects_invalid_labels(self) -> None:
        label = "rtx4090"
        args = build_parser().parse_args(["--config", "baseline", "--hardware", label])
        assert args.hardware == label
        row = make_sample_row("baseline", args.hardware, {}, timestamp_ms=1)
        assert row["hardware"] == label
        for value in ("", " ", "pc", "RTX3090", "rtx 3090", "gpu\nother"):
            with pytest.raises(argparse.ArgumentTypeError):
                hardware_label(value)

    def test_jetson_stats_fit_the_shared_csv_schema(self) -> None:
        metrics = get_jetson_stats(
            {
                "cpu_temp": 42.0,
                "cpu_usage": 20.0,
                "gpu_temp": 40.0,
                "gpu_usage": 15.0,
                "emc_usage": 10.0,
                "ram_used": 2048,
                "ram_total": 8192,
                "swap_used": 0,
                "power": 12000,
                "fan_rpm": 900,
            }
        )

        assert set(metrics) | {"timestamp_ms", "config", "hardware"} == set(FIELDS)
        assert metrics["gpu_usage_pct"] == 15.0
        assert metrics["power_mw"] == 12000
        assert metrics["gpu_mem_used_mb"] is None
        assert metrics["aux_temp_c"] is None

    def test_sample_row_uses_nan_for_missing_metrics_and_includes_vm_labels(self) -> None:
        metrics: dict[str, float | str | None] = {field: None for field in FIELDS[1:-2]}
        metrics["cpu_temp_c"] = 42.0
        row = make_sample_row(
            "nightly",
            "jetson",
            metrics,
            timestamp_ms=1_798_876_800_000,
        )

        assert list(row) == FIELDS
        assert row["gpu_mem_used_mb"] == "nan"
        assert row["cpu_temp_c"] == 42.0
        assert row["config"] == "nightly"
        assert row["hardware"] == "jetson"
