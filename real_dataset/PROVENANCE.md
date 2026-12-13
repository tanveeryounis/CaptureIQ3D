# Real Dataset Validation Provenance

## Dataset

- Repository: `incremental-sfm-datasets`
- Sequence: Nantah Memorial P42
- Source: https://github.com/chuo-v/incremental-sfm-datasets
- Sequence: https://github.com/chuo-v/incremental-sfm-datasets/tree/main/nantah-memorial-P42
- Licence: Creative Commons CC0-1.0 Universal
- Licence file: `LICENSE.txt` in this directory

## Validation subset

The validation used the first 12 sequential frames (`0000.jpg` through
`0011.jpg`) from the 42-frame published sequence. The complete sequence
contains 42 real photographic frames, so this run is a bounded subset validation,
not a complete 42-frame reconstruction benchmark.

## Evidence limitations

- The run measured feature extraction, pair matching, RANSAC verification,
  graph connectivity, subset selection and exports.
- It does not claim camera-pose recovery or successful SfM/MVS reconstruction.
- Reported numbers are measured feature-match results, not fabricated
  reconstruction metrics.
