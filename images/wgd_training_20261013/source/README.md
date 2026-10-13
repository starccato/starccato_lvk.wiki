# Direct Gaussian-window training

This is an isolated development experiment. It compares full time, Meyer,
Gaussian and compact time VAEs with one small local Gaussian decoder and
exact training-only PCA4/8/16/32. All outputs share the same physical source
space and declared hybrid reconstruction metric. See [PROTOCOL.md](PROTOCOL.md)
for the frozen design and scientific limits.

Run from the `starccato_lvk` repository using the existing environment. The
transform package is read from the local updated checkout; no package files
are edited. Change that path if reproducing on another machine.

```bash
export UV_CACHE_DIR=/private/tmp/starccato_uv_cache
export MPLCONFIGDIR=/private/tmp/starccato_mpl
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/Users/avi/Documents/projects/wdm/wdm_transform/src
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

uv run --no-sync python studies/wgd_training_20261013/controls.py
uv run --no-sync python studies/wgd_training_20261013/model_controls.py
uv run --no-sync python studies/wgd_training_20261013/run.py prepare
uv run --no-sync python studies/wgd_training_20261013/run.py train
uv run --no-sync python studies/wgd_training_20261013/run.py freeze
uv run --no-sync python studies/wgd_training_20261013/assess.py
uv run --no-sync python studies/wgd_training_20261013/scoring.py
uv run --no-sync python studies/wgd_training_20261013/audit.py --stage final
uv run --no-sync python studies/wgd_training_20261013/summarize.py
uv run --no-sync python studies/wgd_training_20261013/export.py
```

- Training can be partitioned with `--worker 0 --workers 3`, then workers 1
  and 2. Their model directories are disjoint. Run scoring after all training
  workers finish so CPU contention does not enter the benchmark.
- Preparation hashes the source code, selected inputs and transform package.
  All 60 checkpoints and 12 PCA artifacts are frozen before development
  reconstruction assessment. Changed core inputs require a preserved attempt
  and a new output directory.
- Training uses 1,065 sources and 177 checkpoint-validation sources. The 194
  development assessment sources have historical exposure. The sealed final
  waveform pool and evaluation strain remain unopened.
- The independent final audit replays native conditioning, selected
  checkpoints, exact PCA optima, per-source metrics, deployment bytes and
  checkpoint-to-cache score parity. It also times one isolated Gaussian
  inverse scorer candidate on 4,096 draws; those timings are labelled
  separately from the full 65,536-draw comparison.
- `out_wgd_training_20261013/` holds checkpoints, waveform coordinates,
  deployment arrays, per-source metrics and scoring caches locally. The wiki
  bundle contains only scalar results, plots, source, protocol and checksums.
- Scoring timings refer to fixed-amplitude synthetic Gaussian scores, with
  arrival/PSD setup and caches counted separately. They do not establish
  evidence validity, detection sensitivity or signal/glitch separation.

The model package, production likelihood and manuscript are outside this
experiment's edits.
