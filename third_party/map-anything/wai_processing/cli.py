"""YAML and key=value overrides for standalone processing stages."""

import sys
import json
from pathlib import Path
from omegaconf import OmegaConf


def read_selection(path):
    text = Path(path).read_text()
    names = json.loads(text) if text.lstrip().startswith("[") else text.splitlines()
    if not isinstance(names, list) or not names or any(not isinstance(name, str) or not name for name in names):
        raise ValueError("A scene selection must be a nonempty JSON array or one scene ID per line")
    if len(set(names)) != len(names) or any(Path(name).name != name or name in {".", ".."} for name in names):
        raise ValueError("Scene selections require unique, relative single-component names")
    return names


def argconf_parse(default_config=None):
    args = list(sys.argv[1:])
    if args and "=" not in args[0]:
        config = Path(args.pop(0))
    elif default_config is not None:
        config = Path(default_config)
    else:
        raise ValueError("Supply a YAML configuration before key=value overrides")
    if any("=" not in arg for arg in args):
        raise ValueError("Stage overrides must use key=value")
    cfg = OmegaConf.merge(OmegaConf.load(config), OmegaConf.from_dotlist(args))
    if cfg.get("scene_selection_file"):
        filters = OmegaConf.to_container(cfg.get("scene_filters", OmegaConf.create([])), resolve=True)
        cfg.scene_filters = filters + [read_selection(cfg.scene_selection_file)]
    return cfg
