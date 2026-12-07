from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from dvlt.model import base
from dvlt.model.loopvim.model import LoopViM


def test_load_pretrained_keeps_local_checkpoint(tmp_path, tiny_model_kwargs):
    module = LoopViM(**tiny_model_kwargs)
    weights = tmp_path / "model.safetensors"
    save_file(module.model.state_dict(), weights)
    for source in (weights, tmp_path):
        assert module.load_pretrained(str(source.resolve()), strict=True) == ([], [])
        assert weights.is_file()


@pytest.mark.parametrize("outcome", ["success", "partial_download", "invalid_checkpoint"])
def test_url_checkpoint_cleanup(monkeypatch, tiny_model_kwargs, outcome):
    module = LoopViM(**tiny_model_kwargs)
    downloads = []

    def download(url, destination):
        path = Path(destination)
        downloads.append(path)
        if outcome == "success":
            torch.save(module.model.state_dict(), path)
        else:
            torch.save({"unexpected_key": torch.zeros(1)}, path)
            if outcome == "partial_download":
                raise OSError("interrupted download")

    monkeypatch.setattr(base, "download_file_from_url", download)
    url = "https://example.org/model.pt"
    if outcome == "success":
        assert module.load_pretrained(url, strict=True) == ([], [])
    elif outcome == "partial_download":
        with pytest.raises(ValueError, match="interrupted download"):
            module.load_pretrained(url, strict=True)
    else:
        with pytest.raises(RuntimeError, match="Missing key"):
            module.load_pretrained(url, strict=True)
    assert len(downloads) == 1
    assert not downloads[0].exists()
