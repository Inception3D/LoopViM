# Copyright (c) Meta Platforms, Inc. and affiliates.
# Licensed under the Apache License, Version 2.0; see LICENSE.
"""Atomic stage records and per-scene POSIX advisory locks."""

import fcntl
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile


class SceneProcessLock:
    def __init__(self, scene_root, timeout=1800, check_interval=1):
        self.root = Path(scene_root)
        self.timeout = timeout
        self.check_interval = check_interval
        self.stream = None

    def __enter__(self):
        self.root.mkdir(parents=True, exist_ok=True)
        self.stream = (self.root / "_scene.lock").open("a")
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                return self
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    self.stream.close()
                    raise TimeoutError(f"Scene is already being processed: {self.root}")
                time.sleep(self.check_interval)

    def __exit__(self, *exc):
        fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)
        self.stream.close()


def set_processing_state(scene_root, process_name, state, message=""):
    root = Path(scene_root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "_process_log.json"
    with (root / "_process_log.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        record = json.loads(path.read_text()) if path.exists() else {}
        record[process_name] = {
            "state": state,
            "message": message,
            "date": datetime.now(timezone.utc).isoformat(),
        }
        with NamedTemporaryFile(mode="w", dir=root, prefix=".process-", delete=False) as stream:
            json.dump(record, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
            temporary = Path(stream.name)
        temporary.replace(path)
