import json
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from dvlt.data.preparation.catalog import DATASETS, get_dataset
from dvlt.scripts import prepare_dataset as cli


def test_catalogue_exactly_covers_formal_sources_and_benchmarks():
    config = Path(__file__).parents[2] / "src/dvlt/config/experiments/data/final_mix.yaml"
    data = OmegaConf.load(config)
    assert [d.dataset_id for d in DATASETS if d.family != "benchmark"] == list(data.train_datasets)
    assert [d.dataset_id for d in DATASETS if d.family == "wai"] == list(data.test_datasets)
    assert [d.source_name for d in DATASETS if d.family == "benchmark"] == ["eth3d", "scannetppv2", "tav2_wb"]


@pytest.mark.parametrize("dataset", [d.dataset_id for d in DATASETS])
def test_planning_is_readonly_and_has_no_network_or_process_calls(dataset, tmp_path, monkeypatch, capsys):
    def unexpected(*args, **kwargs):
        raise AssertionError("plan must not execute")

    monkeypatch.setattr(cli.subprocess, "run", unexpected)
    assert (
        cli.main(
            [
                "plan",
                "--dataset",
                dataset,
                "--raw-root",
                str(tmp_path / "raw"),
                "--output-root",
                str(tmp_path / "processed"),
            ]
        )
        == 0
    )
    plan = json.loads(capsys.readouterr().out)
    assert plan["dataset_id"] == dataset
    assert plan["preprocessing"]
    assert list(tmp_path.iterdir()) == []


def test_scannet_extraction_is_a_separate_stage(tmp_path):
    args = cli.parser().parse_args(
        [
            "plan",
            "--dataset",
            "scannet_stream3r",
            "--raw-root",
            str(tmp_path / "raw"),
            "--output-root",
            str(tmp_path / "processed"),
        ]
    )
    extract, convert = cli.preprocessing_commands(get_dataset(args.dataset), args)
    staging = extract["argv"][extract["argv"].index("--output-root") + 1]
    assert staging == convert["argv"][convert["argv"].index("--raw-root") + 1]
    assert staging != str(tmp_path / "processed")


def test_unreal_recipe_uses_explicit_pixel_and_depth_options(tmp_path):
    args = cli.parser().parse_args(["plan", "--dataset", "unrealstereo4k_wai", "--scene", "00003"])
    lowres = cli.preprocessing_commands(get_dataset(args.dataset), args)[-1]["argv"]
    assert lowres[lowres.index("--max-width") + 1] == "1024"
    assert lowres[lowres.index("--depth-exr-type") + 1] == "half"
    assert "--scene-ids" in lowres and "--no-pixel-center-intrinsics" not in lowres


def test_raw_and_output_must_not_overlap(tmp_path):
    for out in [tmp_path, tmp_path / "child", tmp_path.parent]:
        with pytest.raises(ValueError, match="separate"):
            cli._check_roots(tmp_path, out)


def test_mapfree_has_no_guessed_group_threshold():
    args = cli.parser().parse_args(["plan", "--dataset", "mapfree_stream3r", "--stage", "metadata"])
    command = cli.preprocessing_commands(get_dataset(args.dataset), args)[0]["argv"]
    assert "--min-group-size" not in command


def test_unknown_stage_rejected():
    args = cli.parser().parse_args(["plan", "--dataset", "ase_wai", "--stage", "render"])
    with pytest.raises(ValueError, match="Supported stages"):
        cli.preprocessing_commands(get_dataset(args.dataset), args)


def test_wai_default_is_frozen_union_not_available_directory(tmp_path):
    args = cli.parser().parse_args(
        [
            "preprocess",
            "--dataset",
            "paralleldomain4d_wai",
            "--stage",
            "convert",
            "--output-root",
            str(tmp_path / "processed"),
        ]
    )
    spec = get_dataset(args.dataset)
    command = cli.preprocessing_commands(spec, args)[0]["argv"]
    assert "--selection-file" in command
    cli._prepare_wai_selection(spec, args)
    assert cli._wai_selection_path(spec, args).read_text().splitlines() == cli._wai_selection(spec)
    assert len(cli._wai_selection(spec)) == 857


def test_wai_changed_selection_rejected(tmp_path):
    path = tmp_path / "selection.txt"
    path.write_text("only_the_downloaded_scene\n")
    args = cli.parser().parse_args(["preprocess", "--dataset", "ase_wai", "--selection-file", str(path)])
    with pytest.raises(ValueError, match="frozen"):
        cli._prepare_wai_selection(get_dataset(args.dataset), args)


def test_scene_download_cannot_silently_fetch_entire_archive():
    args = cli.parser().parse_args(["download", "--dataset", "blendedmvs_wai", "--scene", "one"])
    with pytest.raises(ValueError, match="cannot select"):
        cli.download_plan(get_dataset(args.dataset), args)


def test_native_download_goes_to_raw_not_processed(tmp_path):
    args = cli.parser().parse_args(
        [
            "download",
            "--dataset",
            "omniworld_stream3r",
            "--raw-root",
            str(tmp_path / "raw"),
            "--output-root",
            str(tmp_path / "processed"),
            "--scene",
            "scene1",
            "--revision",
            "abc",
        ]
    )
    command = cli.download_plan(get_dataset(args.dataset), args)["argv"]
    assert command[command.index("--output-root") + 1] == str(tmp_path / "raw")
    assert "--raw-root" not in command
    assert command[command.index("--revision") + 1] == "abc"
    assert command[command.index("--scene") + 1] == "scene1"


def test_verify_unreal_defaults_to_formal_lowres(monkeypatch):
    monkeypatch.setenv("DVLT_MAPANYTHING_UNREALSTEREO4K_ROOT", "/formal/lowres")
    args = cli.parser().parse_args(["verify", "--dataset", "unrealstereo4k_wai"])
    assert cli._output(get_dataset(args.dataset), args) == Path("/formal/lowres")
    args.action = "preprocess"
    assert cli._output(get_dataset(args.dataset), args) != Path("/formal/lowres")


@pytest.mark.parametrize("dataset", [d.dataset_id for d in DATASETS if d.family != "benchmark"])
def test_generated_commands_parse_with_the_installed_preprocessor_interfaces(dataset, tmp_path):
    import sys

    sys.path.insert(0, str(Path(__file__).parents[2] / "third_party/cut3r-preparation"))
    from cut3r_preparation.prepare import parser as cut_parser
    from wai_processing.prepare import parser as wai_parser

    args = cli.parser().parse_args(
        [
            "preprocess",
            "--dataset",
            dataset,
            "--raw-root",
            str(tmp_path / "raw"),
            "--output-root",
            str(tmp_path / "out"),
            "--python",
            sys.executable,
        ]
    )
    for command in cli.preprocessing_commands(get_dataset(dataset), args):
        argv = command.get("argv")
        if not argv:
            continue
        if argv[2] == "wai_processing.prepare":
            assert wai_parser().parse_args(argv[3:]).dataset == get_dataset(dataset).source_name
        elif argv[2] == "cut3r_preparation.prepare":
            assert cut_parser().parse_args(argv[3:]).dataset == get_dataset(dataset).source_name


def test_hub_interruption_retains_identity_and_rejects_different_revision(tmp_path, monkeypatch):
    import huggingface_hub

    class Api:
        def dataset_info(self, repo, revision):
            return type("Info", (), {"sha": revision})()

    def interrupted(**kwargs):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", interrupted)
    args = cli.parser().parse_args(
        ["download", "--dataset", "eth3d_benchmark", "--raw-root", str(tmp_path), "--revision", "a" * 40]
    )
    spec = get_dataset(args.dataset)
    with pytest.raises(RuntimeError, match="interrupted"):
        cli._download(spec, args, cli.download_plan(spec, args))
    assert (tmp_path / ".preparation/hub.json").exists()
    assert not (tmp_path / ".preparation/hub.complete.json").exists()
    args.revision = "b" * 40
    with pytest.raises(ValueError, match="another Hub"):
        cli._download(spec, args, cli.download_plan(spec, args))


def test_failed_verification_returns_nonzero(monkeypatch, capsys):
    from dvlt.data.preparation import verify

    monkeypatch.setattr(verify, "verify_dataset", lambda *args, **kwargs: {"ok": False, "errors": ["missing depth"]})
    assert cli.main(["verify", "--dataset", "ase_wai"]) == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False


def test_benchmark_extraction_requires_every_selected_archive_before_writing(tmp_path):
    from dvlt.data.preparation.protocol import load_selection

    names = load_selection("eth3d_benchmark", "test")[:2]
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / (names[0] + ".zip")).touch()
    args = cli.parser().parse_args(
        [
            "preprocess",
            "--dataset",
            "eth3d_benchmark",
            "--stage",
            "extract",
            "--raw-root",
            str(raw),
            "--output-root",
            str(tmp_path / "out"),
            "--scene",
            names[0],
            "--scene",
            names[1],
        ]
    )
    spec = get_dataset(args.dataset)
    with pytest.raises(FileNotFoundError, match="Missing selected"):
        cli._run_preprocessing(spec, args, cli.preprocessing_commands(spec, args))
    assert not (tmp_path / "out").exists()


def test_benchmark_download_rejects_unknown_scene():
    args = cli.parser().parse_args(["download", "--dataset", "eth3d_benchmark", "--scene", "unknown"])
    with pytest.raises(ValueError, match="frozen test"):
        cli.download_plan(get_dataset(args.dataset), args)


def test_metadata_execution_rejects_placeholder_paths(monkeypatch):
    monkeypatch.delenv("WAI_META", raising=False)
    args = cli.parser().parse_args(["preprocess", "--dataset", "ase_wai", "--stage", "metadata"])
    spec = get_dataset(args.dataset)
    with pytest.raises(ValueError, match="explicit data paths"):
        cli._run_preprocessing(spec, args, cli.preprocessing_commands(spec, args))


def test_report_cannot_overwrite_input_or_existing_content(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    original = raw / "scene_meta.json"
    original.write_text('{"input": true}')
    args = cli.parser().parse_args(["plan", "--dataset", "ase_wai", "--raw-root", str(raw), "--report", str(original)])
    with pytest.raises(ValueError, match="outside"):
        cli._write_report(args, {"other": 1})
    assert original.read_text() == '{"input": true}'
    args.report = tmp_path / "report.json"
    cli._write_report(args, {"a": 1})
    cli._write_report(args, {"a": 1})
    with pytest.raises(FileExistsError, match="differs"):
        cli._write_report(args, {"a": 2})


@pytest.mark.parametrize("dataset", ["eth3d_benchmark", "ase_wai"])
def test_empty_hub_result_is_not_a_complete_download(tmp_path, monkeypatch, dataset):
    import huggingface_hub

    class Api:
        def dataset_info(self, repo, revision):
            return type("Info", (), {"sha": revision})()

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kwargs: str(tmp_path))
    extra = ["--stage", "metadata"] if dataset == "ase_wai" else []
    args = cli.parser().parse_args(["download", "--dataset", dataset, "--raw-root", str(tmp_path), *extra])
    spec = get_dataset(args.dataset)
    with pytest.raises(FileNotFoundError, match="did not provide"):
        cli._download(spec, args, cli.download_plan(spec, args))
    assert not (tmp_path / ".preparation/hub.complete.json").exists()
