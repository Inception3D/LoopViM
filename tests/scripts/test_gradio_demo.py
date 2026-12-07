"""CPU-only checks of the public Demo callbacks and input/export pipeline."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import logging
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from dvlt.scripts import gradio_demo as demo
from dvlt.util.model_registry import DEFAULT_DEMO_MODELS, ModelEntry, compose_experiment


def test_offline_same_name_inputs_reuse_their_own_directory(tmp_path):
    root = tmp_path / "out"
    root.mkdir()
    paths = [tmp_path / "office" / "images", tmp_path / "library" / "images", tmp_path / "library" / "images.mp4"]

    def claim(path):
        return demo._offline_sequence_dir(root, path, "images")

    with ThreadPoolExecutor(max_workers=3) as pool:
        dirs = list(pool.map(claim, paths))
    assert len(set(dirs)) == 3
    assert root / "images" in dirs
    assert [claim(path) for path in reversed(paths)] == dirs[::-1]


def test_offline_preserves_outputs_with_unknown_input(tmp_path):
    legacy = tmp_path / "images"
    legacy.mkdir()
    old_glb = legacy / "model.glb"
    old_glb.write_bytes(b"previous export")
    path = tmp_path / "office" / "images"
    current = demo._offline_sequence_dir(tmp_path, path, "images")
    assert current != legacy
    assert demo._offline_sequence_dir(tmp_path, path, "images") == current
    assert old_glb.read_bytes() == b"previous export"


def test_default_model_and_catalog(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(demo, "logger", logging.getLogger(__name__))
    monkeypatch.setattr(demo, "Accelerator", lambda **kwargs: SimpleNamespace(device="cpu", mixed_precision="no"))
    monkeypatch.setattr(demo, "_clear_stale_distributed_env_for_demo", lambda: None)
    monkeypatch.setattr(demo, "_prepare_gradio_temp_dir", lambda root: tmp_path)
    monkeypatch.setattr(ModelEntry, "ensure_loaded", lambda self, accelerator: seen.update(loaded=self.config_name))
    monkeypatch.setattr(
        demo, "build_app", lambda *args, **kwargs: seen.update(kwargs) or SimpleNamespace(launch=lambda **args: None)
    )
    demo.main.__wrapped__(
        SimpleNamespace(trainer=SimpleNamespace(mixed_precision="no")),
        max_points=1000,
        conf_threshold=50,
        server_port=7861,
        share=False,
    )
    assert seen["default_label"] == "loopvim-stage4-conv-final"
    assert seen["loaded"] == "loopvim-stage4-conv-final"
    assert list(seen["registry"]) == [name for name, _ in DEFAULT_DEMO_MODELS]


@pytest.mark.parametrize("custom", [False, True])
def test_offline_video_final_preset_and_render_settings(monkeypatch, tmp_path, custom):
    name = "loopvim-stage4-conv-final"
    core = SimpleNamespace()

    def predict(batch, accelerator):
        assert (core.memory_capacity, core.recurrent_depth, core.memory_init_seed) == (64, 24, 0)
        return {}

    entry = ModelEntry(
        name, name, config=compose_experiment(name), model=SimpleNamespace(model=core, predict=predict),
        img_size=28, patch_size=14,
    )
    image = tmp_path / "portrait.png"
    Image.new("RGB", (28, 56)).save(image)
    yaml_path = tmp_path / "render.yaml"
    yaml_path.write_text("scene:\n  mask_sky: false\n  max_points: 700\nvideo:\n  timeline: sampled\n")
    captures = []
    mask = np.ones((1, 28, 14), dtype=bool)
    monkeypatch.setattr(demo, "logger", logging.getLogger(__name__))
    monkeypatch.setattr(demo, "_cached_non_sky_masks_for_render", lambda *args: mask)
    monkeypatch.setattr(demo.RenderSequence, "from_predictions", lambda *args, **kw: kw["non_sky_masks"])
    monkeypatch.setattr(demo, "render_offline_video", lambda seq, path, cfg, **kw: captures.append((seq, cfg)))
    demo._run_offline(
        SimpleNamespace(device=torch.device("cpu"), autocast=nullcontext), {name: entry}, [name], [image],
        tmp_path / "output", max_points=1000 if custom else 500000, conf_threshold=19 if custom else 10,
        overwrite=False, frustum_scale=0.04 if custom else 0.03, video_only=True,
        render_config=yaml_path if custom else None,
    )
    assert len(captures) == 1
    sky, cfg = captures[0]
    assert sky is (None if custom else mask)
    assert cfg.scene.mask_sky == (not custom)
    assert cfg.scene.max_points == (700 if custom else 500000)
    assert cfg.scene.confidence_percentile == (19 if custom else 10)
    assert cfg.video.camera_frustum_scale == (0.04 if custom else 0.03)
    assert cfg.video.timeline == ("sampled" if custom else "source")
    assert cfg.video.fps == 30


def test_ui_load_reference_and_inference_controls(monkeypatch, tmp_path):
    config = compose_experiment("loopvim-stage4-conv-final")
    module = SimpleNamespace(recurrent_depth=None)

    def predict(batch, accelerator):
        assert batch["images"].shape == (1, 2, 3, 56, 28)
        return {}

    wrapper = SimpleNamespace(model=module, recurrent_depth=None, predict=predict)
    entry = ModelEntry("Final", "loopvim-stage4-conv-final", config=config, model=wrapper, img_size=56, patch_size=14)
    accelerator = SimpleNamespace(device=torch.device("cpu"), autocast=nullcontext)
    app = demo.build_app(accelerator, {"Final": entry}, "Final", render_output_root=tmp_path, gradio_temp_dir=tmp_path)
    callbacks = {fn.fn.__name__: fn for fn in app.fns.values() if fn.fn}
    controls = {c.get("props", {}).get("label"): c for c in app.config["components"]}
    assert controls["Reasoning Effort"]["props"]["value"] == "xhigh"
    assert controls["Recurrent Depth (R)"]["type"] == "dropdown"
    assert controls["Recurrent Depth (R)"]["props"]["value"] == 24
    assert controls["Memory Capacity (C)"]["type"] == "dropdown"
    assert controls["Memory Capacity (C)"]["props"]["value"] == 64
    assert controls["Sampling Seed"]["props"]["value"] == 0
    labels = [component.get("props", {}).get("label", "") for component in app.config["components"]]
    assert "Recurrent Depth (R)" in labels
    assert "Memory Capacity (C)" in labels
    assert not any("Keyframe" in str(label) for label in labels)
    assert not any("Attention" in str(label) or "Temporal" in str(label) for label in labels)
    paths = []
    for index in range(2):
        path = tmp_path / f"{index}.png"
        Image.new("RGB", (35, 70), color=(index * 100, 0, 0)).save(path)
        paths.append(str(path))
    load = callbacks["_load_files"]
    loaded = load.fn(paths, 2)
    assert len(loaded) == len(load.outputs)
    assert len(loaded[0]) == 2
    callbacks["_on_select"].fn(SimpleNamespace(index=1))
    reference = callbacks["_set_reference"]
    reordered = reference.fn()
    assert len(reordered) == len(reference.outputs)
    assert np.asarray(reordered[0][0][0])[0, 0, 0] == 100
    monkeypatch.setattr(demo, "build_pointcloud", lambda *args: (np.zeros((1, 3)), np.zeros((1, 3))))
    monkeypatch.setattr(demo, "_cameras_to_glb_inputs", lambda *args: (None, None, (28, 28)))
    monkeypatch.setattr(demo, "pointcloud_to_glb", lambda *args, **kwargs: "scene.glb")
    monkeypatch.setattr(demo, "pointcloud_to_rrd", lambda *args, **kwargs: "scene.rrd")
    monkeypatch.setattr(demo, "depth_gallery", lambda *args: [])
    run = callbacks["_run"]
    assert len(run.inputs) == 6
    outputs = run.fn(1000, 50, 1, 24, 128, 7)
    assert len(outputs) == len(run.outputs)
    assert outputs[:2] == ("scene.glb", "scene.rrd")
    assert module.recurrent_depth == 24
    assert module.memory_capacity == 128
    assert module.memory_init_seed == 7
    presets = {
        "low": (16, 16),
        "med": (32, 16),
        "high": (64, 16),
        "xhigh": (64, 24),
        "max": (128, 24),
        "ultra": (128, 32),
    }
    for name, (capacity, depth) in presets.items():
        selection = callbacks["_on_effort_change"].fn(name)
        assert selection == (depth, capacity, None, None, None)
        assert len(selection) == len(callbacks["_on_effort_change"].outputs)
        with pytest.raises(demo.gr.Error, match="Run inference first"):
            callbacks["_update_viz"].fn(1000, 50, 1)
        run.fn(1000, 50, 1, *selection[:2], 7)
        assert (module.memory_capacity, module.recurrent_depth, module.memory_init_seed) == (capacity, depth, 7)
        assert callbacks["_on_memory_controls_change"].fn(depth, capacity) == (name, None, None, None)
    assert callbacks["_on_memory_controls_change"].fn(8, 128) == ("custom", None, None, None)
    custom = callbacks["_on_effort_change"].fn("custom")
    assert "value" not in custom[0] and "value" not in custom[1]
    run.fn(1000, 50, 1, "20", 32, 7)
    assert (module.memory_capacity, module.recurrent_depth) == (32, 20)
    assert config.model.recurrent_depth == 16
    assert config.model.memory_capacity == 64
    monkeypatch.setattr(demo, "build_pointcloud", lambda *args: (np.empty((0, 3)), np.empty((0, 3))))
    with pytest.warns(UserWarning, match="No valid 3D points"):
        assert callbacks["_update_viz"].fn(1000, 10, 3) == (None, None)
    dependencies = app.config["dependencies"]
    for name in ("_on_effort_change", "_on_memory_controls_change"):
        dependency = next(d for d in dependencies if d["api_name"] == name)
        assert all(event == "input" for _, event in dependency["targets"])
    assert len(callbacks["_clear"].fn()) == 3
    with pytest.raises(ValueError):
        demo._parse_memory_init_seed(-1)
    app.close()


def test_model_switch_resets_demo_presets_and_preserves_baselines(monkeypatch, tmp_path):
    entries = {
        name: ModelEntry(name, name, config=compose_experiment(name), model=SimpleNamespace())
        for name in ("loopvim-stage2-linear-final", "loopvim-stage4-conv-final", "dvlt", "vggt")
    }
    entries["dvlt"].config.model.inference_steps = 8
    monkeypatch.setattr(ModelEntry, "ensure_loaded", lambda *args: None)
    monkeypatch.setattr(ModelEntry, "unload", lambda *args: None)
    app = demo.build_app(
        SimpleNamespace(device=torch.device("cpu")),
        entries,
        "loopvim-stage4-conv-final",
        render_output_root=tmp_path,
        gradio_temp_dir=tmp_path,
    )
    callbacks = {fn.fn.__name__: fn for fn in app.fns.values() if fn.fn}
    change = callbacks["_on_model_change"]
    for name in ("dvlt", "vggt", "loopvim-stage2-linear-final", "loopvim-stage4-conv-final"):
        result = change.fn(name)
        assert len(result) == len(change.outputs)
        updates = {c.label: value for c, value in zip(change.outputs, result, strict=True) if hasattr(c, "label")}
        is_loopvim = name.startswith("loopvim-")
        assert updates["Reasoning Effort"]["visible"] == is_loopvim
        assert updates["Memory Capacity (C)"]["visible"] == is_loopvim
        assert updates["Sampling Seed"]["visible"] == is_loopvim
        if is_loopvim:
            assert updates["Reasoning Effort"]["value"] == "xhigh"
            assert updates["Recurrent Depth (R)"]["value"] == 24
            assert updates["Memory Capacity (C)"]["value"] == 64
        elif name == "dvlt":
            assert updates["Recurrent Depth (R)"] == demo.gr.update(value=8, visible=True)
            assert "value" not in callbacks["_on_memory_controls_change"].fn(8, 64)[0]
        else:
            assert not updates["Recurrent Depth (R)"]["visible"]
    app.close()


@pytest.mark.parametrize("value", [True, None, -1, 0, 65, 16.5, "invalid"])
def test_recurrent_depth_rejects_invalid_custom_dropdown_values(value):
    with pytest.raises(ValueError, match="integer between 1 and 64"):
        demo._parse_recurrent_depth(value)


@pytest.mark.parametrize("name", ["loopvim-stage2-linear-final", "loopvim-stage4-conv-final", "dvlt"])
def test_recurrent_models_preserve_preprocessing_and_runtime_controls(name):
    entry = ModelEntry(name, name, config=compose_experiment(name))
    assert demo._preprocess_profile(entry) == "preserve"
    assert demo._preprocess_profile(entry, "dvlt_landscape") == "dvlt_landscape"
    assert demo._preprocess_profile(entry, "validation_crop") == "validation_crop"
    assert demo._preprocess_profile(entry, "preserve") == "preserve"
    assert demo._supports_recurrent_depth(entry)
    assert demo._supports_memory_controls(entry) == name.startswith("loopvim-")
    assert demo._configured_recurrent_depth(entry) == 16


def test_baseline_controls_are_independent_of_ui_labels():
    baseline = ModelEntry("LoopViM", "dvlt", config=compose_experiment("dvlt"))
    baseline.config.model.inference_steps = 8
    assert demo._configured_recurrent_depth(baseline) == 8
    assert not demo._supports_memory_controls(baseline)
    other = ModelEntry("DVLT", "vggt", config=compose_experiment("vggt"))
    assert demo._preprocess_profile(other) == "preserve"
    assert not demo._supports_recurrent_depth(other)


@pytest.mark.parametrize("value", [True, None, -1, 17, 32.5, "invalid"])
def test_memory_capacity_control_rejects_invalid_values(value):
    with pytest.raises(ValueError, match="Memory capacity"):
        demo._parse_memory_capacity(value)
