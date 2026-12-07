#!/usr/bin/env bash
# Build release metadata and deterministic validation samples from prepared data.
set -euo pipefail

RELEASE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$RELEASE_ROOT"
exec "${PYTHON:-python}" -m dvlt.scripts.prepare_data "$@"
