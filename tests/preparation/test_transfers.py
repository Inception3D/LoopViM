import hashlib
import io
import json
import tarfile
import zipfile

import pytest

from dvlt.data.preparation import transfers


def test_archive_repeat_and_unchanged_inputs(tmp_path):
    archive = tmp_path / "scene.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("scene/images/frame.bin", b"rgb fixture")
    before = archive.read_bytes()
    output = tmp_path / "output"
    assert transfers.extract_archive(archive, output)["reused"] is False
    assert transfers.extract_archive(archive, output)["reused"] is True
    assert archive.read_bytes() == before
    (output / "scene/images/frame.bin").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        transfers.extract_archive(archive, output)


@pytest.mark.parametrize("member", ["../outside", "/absolute", "x/../../outside", "..\\outside"])
def test_archive_rejects_escaping_paths(tmp_path, member):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr(member, "bad")
    with pytest.raises(ValueError):
        transfers.extract_archive(archive, tmp_path / "output")


def test_tar_links_rejected(tmp_path):
    archive = tmp_path / "bad.tar"
    with tarfile.open(archive, "w") as stream:
        member = tarfile.TarInfo("link")
        member.type = tarfile.SYMTYPE
        member.linkname = "../outside"
        stream.addfile(member)
    with pytest.raises(ValueError, match="links"):
        transfers.extract_archive(archive, tmp_path / "output")


def test_existing_unrelated_output_never_overwritten(tmp_path):
    archive = tmp_path / "one.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("existing", "new data")
    output = tmp_path / "output"
    output.mkdir()
    (output / "existing").write_text("keep")
    with pytest.raises(FileExistsError):
        transfers.extract_archive(archive, output)
    assert (output / "existing").read_text() == "keep"


class Response(io.BytesIO):
    def __init__(self, data, status=200, headers=None):
        super().__init__(data)
        self.status = status
        self.headers = {"Content-Length": str(len(data)), "ETag": '"fixture"', **(headers or {})}


def test_download_sha_and_reuse_without_network(tmp_path, monkeypatch):
    url = "https://example.invalid/asset"
    payload = b"complete fixture"
    expected = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(transfers.urllib.request, "urlopen", lambda *a, **k: Response(payload))
    target = tmp_path / "asset.bin"
    assert transfers.download_file(url, target, sha256=expected)["reused"] is False
    monkeypatch.setattr(transfers.urllib.request, "urlopen", lambda *a, **k: pytest.fail("should reuse"))
    assert transfers.download_file(url, target)["reused"] is True
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        transfers.download_file(url, target, sha256="0" * 64)
    assert target.read_bytes() == payload
    target.with_name("asset.bin.download.json").unlink()
    assert transfers.download_file(url, target, sha256=expected.upper())["reused"] is True


def test_checksum_failure_does_not_publish(tmp_path, monkeypatch):
    monkeypatch.setattr(transfers.urllib.request, "urlopen", lambda *a, **k: Response(b"wrong"))
    target = tmp_path / "asset.bin"
    with pytest.raises(ValueError, match="SHA256"):
        transfers.download_file("https://example.invalid/asset", target, sha256="0" * 64)
    assert not target.exists()


def test_range_resume_checks_entity_and_offset(tmp_path, monkeypatch):
    url = "https://example.invalid/asset"
    target = tmp_path / "asset.bin"
    target.with_name("asset.bin.part").write_bytes(b"first")
    target.with_name("asset.bin.part.json").write_text(
        json.dumps({"url_identity": hashlib.sha256(url.encode()).hexdigest(), "validator": '"fixture"'})
    )

    def fetch(request, timeout):
        assert request.headers["Range"] == "bytes=5-"
        return Response(b"second", 206, {"Content-Range": "bytes 5-10/11"})

    monkeypatch.setattr(transfers.urllib.request, "urlopen", fetch)
    transfers.download_file(url, target)
    assert target.read_bytes() == b"firstsecond"


def test_concurrent_download_to_same_artifact_is_rejected_before_network(tmp_path):
    import fcntl

    target = tmp_path / "archive.zip"
    with (tmp_path / "archive.zip.download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(ValueError, match="Another process"):
            transfers.download_file("https://example.invalid/archive.zip", target)
    assert not target.exists()


def test_parallel_archives_cannot_overwrite_conflicting_member(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    archives = []
    for name, content in (("a.zip", "first"), ("b.zip", "second")):
        archive = tmp_path / name
        with zipfile.ZipFile(archive, "w") as stream:
            stream.writestr("frame.txt", content)
        archives.append(archive)
    output = tmp_path / "out"
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(transfers.extract_archive, archive, output) for archive in archives]
        failures = [future.exception() for future in futures]
    assert sum(error is None for error in failures) == 1
    assert sum(isinstance(error, FileExistsError) for error in failures) == 1
    assert (output / "frame.txt").read_text() in {"first", "second"}
    assert len(list((output / ".preparation").glob("archive-*.json"))) == 1
