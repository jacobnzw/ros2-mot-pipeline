import argparse
import contextlib
import io
import tempfile
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from scripts.eval.run_kitti_sequences import (
    count_mcap_frames,
    create_trackeval_gt,
    detect_hardware,
    discover_sequences,
    identify_hardware,
    launch_command,
    main,
    parse_sequences,
    positive_float,
    positive_int,
    start_monitor,
    write_metadata,
)


class TestRunKittiSequences:
    def test_identifies_jetson_and_gpu_names(self) -> None:
        assert identify_hardware("NVIDIA Jetson AGX Orin Developer Kit", None) == "jetson"
        assert identify_hardware(None, "NVIDIA GeForce RTX 3090\n") == "rtx3090"
        assert identify_hardware(None, "NVIDIA GeForce RTX 4090\n") == "rtx4090"
        assert identify_hardware(None, "NVIDIA A100-SXM4-80GB\n") == "a100-sxm4-80gb"
        assert identify_hardware(None, "GeForce RTX 3090") == "rtx3090"
        with pytest.raises(ValueError, match="unidentified GPU"):
            identify_hardware(None, " \n")
        with pytest.raises(ValueError, match="unidentified GPU"):
            identify_hardware(None, "NVIDIA GeForce")
        with pytest.raises(ValueError, match="single GPU"):
            identify_hardware(None, "GPU 0\nGPU 1\n")

    def test_detects_gpu_zero_without_trailing_newline(self, mocker) -> None:
        with (
            nullcontext(mocker.patch("pathlib.Path.read_text", side_effect=OSError)),
            nullcontext(mocker.patch("pathlib.Path.is_file", return_value=False)),
            nullcontext(mocker.patch("scripts.eval.run_kitti_sequences.subprocess.run")) as run,
        ):
            run.return_value = SimpleNamespace(returncode=0, stdout="NVIDIA GeForce RTX 4090\n")
            assert detect_hardware() == "rtx4090"
        assert "--id=0" in run.call_args.args[0]

    def test_discovers_sorted_sequences_and_requires_mcaps(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("0019", "0001"):
                sequence = root / name
                sequence.mkdir()
                (sequence / f"{name}.mcap").touch()

            assert [path.name for path in discover_sequences(root)] == ["0001", "0019"]

            (root / "0019" / "0019.mcap").unlink()
            with pytest.raises(ValueError, match="Missing MCAP"):
                discover_sequences(root)

    def test_selects_requested_sequences_in_argument_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("0019", "0001", "0020"):
                sequence = root / name
                sequence.mkdir()
                (sequence / f"{name}.mcap").touch()

            selected = discover_sequences(root, ["0020", "0001"])

        assert [path.name for path in selected] == ["0020", "0001"]

    def test_only_requires_mcaps_for_selected_sequences(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("0019", "0020"):
                (root / name).mkdir()
            (root / "0019" / "0019.mcap").touch()

            assert [path.name for path in discover_sequences(root, ["0019"])] == ["0019"]
            with pytest.raises(ValueError, match="Unknown sequence"):
                discover_sequences(root, ["9999"])

    def test_sequence_parser_rejects_empty_and_duplicate_entries(self) -> None:
        assert parse_sequences("0019, 0020") == ["0019", "0020"]
        with pytest.raises(argparse.ArgumentTypeError, match="non-empty"):
            parse_sequences("0019,,0020")
        with pytest.raises(argparse.ArgumentTypeError, match="must not be repeated"):
            parse_sequences("0019,0019")

    def test_playback_rate_must_be_finite_and_positive(self) -> None:
        assert positive_float("1.5") == 1.5
        for value in ("0", "-1", "nan", "inf", "not-a-number"):
            with pytest.raises(argparse.ArgumentTypeError):
                positive_float(value)

    def test_writes_metadata_with_expected_fields(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metadata = root / "metadata.yaml"
            kitti_root = Path("/dataset/mcaps")
            kitti_gt = Path("/dataset/training/label_02")
            trackeval_gt = root / "runs" / "nightly-run" / "eval"
            trackeval_seqmap = trackeval_gt / "evaluate_tracking.seqmap.training"
            write_metadata(
                metadata,
                kitti_root,
                kitti_gt,
                trackeval_gt,
                trackeval_seqmap,
                4,
                3,
                "rtx3090",
                "fp16",
                "nightly-run",
                1.5,
                ["0020", "0001"],
            )

            assert yaml.safe_load(metadata.read_text(encoding="utf-8")) == {
                "n_threads": 4,
                "q_depth": 3,
                "hardware": "rtx3090",
                "precision": "fp16",
                "rate": 1.5,
                "sequences": ["0020", "0001"],
                "config": "nightly-run",
                "config_dir": "runs/nightly-run",
                "kitti_gt": str(kitti_gt),
                "kitti_root": str(kitti_root),
                "trackeval_gt": str(trackeval_gt.resolve()),
                "trackeval_seqmap": str(trackeval_seqmap.resolve()),
            }

    def test_builds_ros_launch_command_with_all_run_arguments(self) -> None:
        assert launch_command("0019", Path("/dataset/mcaps"), 4, "fp16", "nightly", 1.5, True, 3) == [
            "ros2",
            "launch",
            "launch/detector_test.launch.py",
            "n_threads:=4",
            "q_depth:=3",
            "seq:=0019",
            "label:=nightly",
            "precision:=fp16",
            "kitti_root:=/dataset/mcaps",
            "rate:=1.5",
            "loop:=true",
        ]

    def test_builds_ros_launch_command_without_loop_by_default(self) -> None:
        command = launch_command("0019", Path("/dataset/mcaps"), 1, "fp32", "baseline", 1.0)

        assert "loop:=false" in command
        assert "q_depth:=1" in command

    def test_queue_depth_must_be_positive(self) -> None:
        assert positive_int("3") == 3
        for value in ("0", "-1", "not-an-integer"):
            with pytest.raises(argparse.ArgumentTypeError):
                positive_int(value)

    def test_starts_the_unified_monitor_for_detected_hardware(self, mocker) -> None:
        for hardware in ("jetson", "rtx4090"):
            with nullcontext(mocker.patch("scripts.eval.run_kitti_sequences.subprocess.Popen")) as popen:
                start_monitor(hardware, "nightly")
                assert popen.call_args.args[0] == [
                    "uv",
                    "run",
                    "scripts/monitor.py",
                    "--hardware",
                    hardware,
                    "--config",
                    "nightly",
                ]

    def test_metadata_quotes_yaml_special_characters(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            metadata = Path(directory) / "metadata.yaml"
            write_metadata(
                metadata,
                Path("/dataset/mcaps"),
                Path("/dataset/training/label_02"),
                Path("/runs/nightly/eval"),
                Path("/runs/nightly/eval/evaluate_tracking.seqmap.training"),
                1,
                1,
                "jetson",
                "fp16",
                'baseline: "nightly"',
                1.0,
                ["0019"],
            )

            assert yaml.safe_load(metadata.read_text(encoding="utf-8"))["config"] == 'baseline: "nightly"'

    def test_counts_image_messages_in_mcap(self, mocker) -> None:
        reader = mocker.Mock()
        reader.__enter__ = mocker.Mock(return_value=reader)
        reader.__exit__ = mocker.Mock(return_value=False)
        reader.connections = [
            SimpleNamespace(topic="/camera/image_raw/compressed", msgtype="sensor_msgs/msg/CompressedImage"),
            SimpleNamespace(topic="/tf", msgtype="tf2_msgs/msg/TFMessage"),
        ]
        reader.messages.return_value = iter((object(), object(), object()))

        with nullcontext(mocker.patch("scripts.eval.run_kitti_sequences.Reader", return_value=reader)):
            assert count_mcap_frames(Path("/dataset/0001.mcap")) == 3

        reader.messages.assert_called_once_with(connections=[reader.connections[0]])

    def test_creates_run_specific_trackeval_gt_and_seqmap(self, mocker) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            label_dir = root / "dataset" / "label_02"
            label_dir.mkdir(parents=True)
            sequences = []
            for name in ("0001", "0019"):
                sequence_dir = root / "mcaps" / name
                sequence_dir.mkdir(parents=True)
                (sequence_dir / f"{name}.mcap").touch()
                sequences.append(sequence_dir)

            eval_folder = root / "runs" / "nightly" / "eval"
            with nullcontext(
                mocker.patch(
                    "scripts.eval.run_kitti_sequences.count_mcap_frames",
                    side_effect=[447, 1059],
                )
            ):
                seqmap_path = create_trackeval_gt(eval_folder, label_dir, sequences)

            assert seqmap_path == eval_folder / "evaluate_tracking.seqmap.training"
            assert (eval_folder / "label_02").is_symlink()
            assert (eval_folder / "label_02").resolve() == label_dir
            assert seqmap_path.read_text(encoding="utf-8") == (
                "0001 image_02/0001 000000 447\n0019 image_02/0019 000000 1059\n"
            )


class TestRepeatSequence:
    def _setup(self, mocker) -> None:
        module = "scripts.eval.run_kitti_sequences"
        self.sequences = [Path("/dataset/0001"), Path("/dataset/0019")]
        self.discover = mocker.patch(f"{module}.discover_sequences", return_value=self.sequences)
        mocker.patch(f"{module}.detect_hardware", return_value="jetson")
        mocker.patch(f"{module}.create_trackeval_gt", return_value=Path("/eval/seqmap"))
        mocker.patch(f"{module}.write_metadata")
        self.monitor = mocker.Mock()
        self.start_monitor = mocker.patch(f"{module}.start_monitor", return_value=self.monitor)
        self.stop_monitor = mocker.patch(f"{module}.stop_monitor")
        self.launch_run = mocker.patch(f"{module}.subprocess.run", return_value=SimpleNamespace(returncode=0))
        mocker.patch("builtins.print")
        self.arguments = [
            "run_kitti_sequences.py",
            "--kitti-root",
            "/dataset",
            "--n-threads",
            "4",
            "--precision",
            "fp16",
            "--config",
            "test",
        ]

    def test_runs_each_sequence_in_order_for_default_and_repeat_count(self, mocker) -> None:
        self._setup(mocker)
        repository_root = Path(__file__).resolve().parents[1]
        commands = [
            launch_command(sequence.name, Path("/dataset"), 4, "fp16", "test", 1.0) for sequence in self.sequences
        ]

        for repeat_arguments, count in (([], 1), (["--repeat", "1"], 1), (["--repeat", "3"], 3)):
            self.launch_run.reset_mock()
            self.stop_monitor.reset_mock()
            with nullcontext(mocker.patch("sys.argv", self.arguments + repeat_arguments)):
                assert main() == 0
            assert self.launch_run.call_args_list == [
                mocker.call(command, cwd=repository_root, check=False) for command in commands for _ in range(count)
            ]
            self.stop_monitor.assert_called_once_with(self.monitor)

    def test_rejects_invalid_repeat_counts_before_starting(self, mocker) -> None:
        self._setup(mocker)
        for value in ("0", "-1", "1.5", "invalid"):
            with nullcontext(mocker.patch("sys.argv", self.arguments + ["--repeat", value])):
                with contextlib.redirect_stderr(io.StringIO()), pytest.raises(SystemExit) as error:
                    main()
                assert error.value.code == 2
        self.discover.assert_not_called()
        self.start_monitor.assert_not_called()
        self.launch_run.assert_not_called()

    def test_failed_repeat_stops_remaining_runs_and_monitor(self, mocker) -> None:
        self._setup(mocker)
        self.launch_run.side_effect = [
            SimpleNamespace(returncode=0),
            SimpleNamespace(returncode=0),
            SimpleNamespace(returncode=0),
            SimpleNamespace(returncode=7),
        ]
        with nullcontext(mocker.patch("sys.argv", self.arguments + ["--repeat", "3"])):
            assert main() == 7
        assert self.launch_run.call_count == 4
        assert [
            next(arg for arg in invocation.args[0] if arg.startswith("seq:="))
            for invocation in self.launch_run.call_args_list
        ] == ["seq:=0001", "seq:=0001", "seq:=0001", "seq:=0019"]
        self.stop_monitor.assert_called_once_with(self.monitor)
