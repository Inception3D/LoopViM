from pathlib import Path

from dvlt.engine.trainer import resolve_resume_checkpoint


def test_resolve_resume_checkpoint_supports_latest_name_and_explicit_path(tmp_path: Path):
    output = tmp_path / "run"
    output.mkdir()
    (output / "checkpoint-20").mkdir()
    (output / "checkpoint-100").mkdir()

    assert resolve_resume_checkpoint(output, "latest") == str(output / "checkpoint-100")
    assert resolve_resume_checkpoint(output, "checkpoint-20") == str(output / "checkpoint-20")

    external = tmp_path / "external" / "checkpoint-8000"
    assert resolve_resume_checkpoint(output, str(external)) == str(external)


def test_resolve_latest_returns_none_for_missing_or_empty_output(tmp_path: Path):
    assert resolve_resume_checkpoint(tmp_path / "missing", "latest") is None
    empty = tmp_path / "empty"
    empty.mkdir()
    assert resolve_resume_checkpoint(empty, "latest") is None
