"""Non-destructive directory assembly for extracted dataset volumes."""

import os
from pathlib import Path


def link_preserving_source(source, destination):
    source, destination = Path(source).resolve(), Path(destination)
    if not source.exists():
        raise FileNotFoundError(source)
    if destination.is_symlink() and destination.resolve() == source:
        return
    if source.is_dir() and destination.is_dir() and not destination.is_symlink():
        for child in sorted(source.iterdir()):
            link_preserving_source(child, destination / child.name)
        return
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Dataset assembly conflict: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.symlink_to(
        os.path.relpath(source, destination.parent.resolve()),
        target_is_directory=source.is_dir(),
    )
