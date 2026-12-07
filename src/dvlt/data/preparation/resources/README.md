# Dataset selections

These files contain the ordered scene and frame identifiers consumed by the
released data readers. They contain no images, depth maps, credentials or local
paths. `manifest.json` records each file's SHA-256, count and reader-compatible
destination name. The lists must not be intersected with locally available data
or regenerated using a different random split.

WAI train/validation lists and the three benchmark test lists come from the
[MapAnything dataset metadata](https://github.com/facebookresearch/map-anything).
The WAI dataset metadata is associated with the MapAnything preparation protocol;
retain the upstream dataset attribution and obtain each dataset under its own
terms. The CO3D and WildRGBD lists select processed sequences and ordered frames
for the [CUT3R](https://github.com/CUT3R/CUT3R) / [R3](https://github.com/KevinXu02/R3)
data readers. Dataset selections do not grant access to the corresponding data.

Text scene lists preserve NPY element order. Selected-sequence JSON preserves
per-sequence frame order; the readers sort category and sequence names. The
materialization helper writes the filenames expected by those readers without
changing an existing matching file, and rejects an existing different selection.
