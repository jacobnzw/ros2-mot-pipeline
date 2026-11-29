import argparse

import pytest

from scripts.eval.run_grid import config_basename, run_grid


class TestRunGrid:
    def test_config_basename_must_be_a_single_directory_name(self) -> None:
        assert config_basename("experiment") == "experiment"
        for value in ("", ".", "..", "runs/experiment", r"runs\experiment"):
            with pytest.raises(argparse.ArgumentTypeError):
                config_basename(value)

    def test_runs_all_design_axis_combinations(self, mocker) -> None:
        run = mocker.patch("scripts.eval.run_grid.subprocess.run")
        run.return_value.returncode = 0

        assert run_grid("experiment") == 0

        expected = []
        for precision in ("fp32", "fp16"):
            for n_threads in (1, 2, 4):
                for rate in (1.0, 2.0, 3.0):
                    config = f"experiment_{precision}_t{n_threads}_r{rate}"
                    expected.append(
                        mocker.call(
                            [
                                "uv",
                                "run",
                                mocker.ANY,
                                "--precision",
                                precision,
                                "--n-threads",
                                str(n_threads),
                                "--rate",
                                str(rate),
                                "--config",
                                config,
                            ],
                            cwd=mocker.ANY,
                            check=False,
                        )
                    )

        assert run.call_args_list == expected

    def test_stops_and_propagates_a_failed_configuration(self, mocker) -> None:
        run = mocker.patch("scripts.eval.run_grid.subprocess.run")
        run.return_value.returncode = 7

        assert run_grid("experiment") == 7
        run.assert_called_once()
