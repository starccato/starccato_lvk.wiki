# Signed physical Gaussian WDG deployment

The local export is in `out_wdg_glitch_bank_20261013/wdg_codec/`.
Start with `manifest.json`, `checks.json`, `provenance.json` and
`storage_accounting.json`. Independent replay passed in `independent_replay.json`;
`completion.json` links the audited snapshot. The original manifest records
the pending status at export time and remains unchanged. Read its packing
text with `packing_clarification.json`. Original fit and physical deployment
artifacts remain unchanged.

- Two original banks: `banks/globalPCA8_f64.npz` and
  `banks/localWDGPCA8_f64.npz`, with retained `_f32` candidates.
- Twenty shape generators: under `generators/<bank>_shape/`, exact training
  PCA ranks 4/8/16/32 and time/Meyer/Gaussian VAE beta 1, dimension 8, seeds 0/1. Both output
  coefficient storage precisions are retained.
- Each prior archive contains the same **97 training indices**, original
  event IDs, uniform weights 1/97 and original complete-frame hRSS. The 25
  validation templates are excluded. Sign augmentation does not duplicate
  the deployed prior index.
- `training_alignment.npz` retains training detector, epochs, crop indices,
  peak sign and native fractional catalog offset. Provenance links the frozen
  conditioning/gain/source hashes and blip class. No new shift or taper is
  applied during this codec export.

## Load and generate

Run from the nested `starccato_lvk` repository using its existing environment:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
UV_CACHE_DIR=/private/tmp/wgd-review-uv \
PYTHONPATH=/Users/avi/Documents/projects/wdm/wdm_transform/src \
uv run --no-sync python
```

```python
from pathlib import Path
import sys
sys.path.insert(0, str(Path('studies/wdg_glitch_bank_20261013').resolve()))
import wdg_codec as codec

folder = Path('out_wdg_glitch_bank_20261013/wdg_codec')
bank_path = folder / 'banks/globalPCA8_f64.npz'
bank = codec.load_archive(bank_path)
physical_bank = codec.synthesis(codec.decode_coefficients(bank_path))
teacher_shapes = physical_bank / bank['original_complete_frame_hRSS'][:, None]

generator = folder / 'generators/globalPCA8_shape/gaussian_beta1_d8_s0_f64.npz'
index = codec.load_archive(generator)
shape_coefficients = codec.decode_coefficients(generator)  # all 97 stored codes
shape_estimates = codec.synthesis(shape_coefficients)
physical_probe = codec.SIGMA_H * shape_estimates
event_ids = index['event_ids']
weights = index['uniform_weights']
```

`decode_coefficients(generator, codes)` also accepts a 2D array of coordinates
or latent codes. Arbitrary codes were used only for timing controls; a
continuous latent prior has not been validated. The concrete deployed prior
is the frozen 97-point empirical index with external signed amplitude.

## Coordinates and units

- Physical frames have 2048 samples at 4096 Hz. Raw bank coefficients have
  strain units; stored original hRSS has strain sqrt(s) units.
- Shape targets were divided by their complete-frame teacher hRSS before
  training. Their coefficients have units s^-1/2. Surrogate predictions are
  estimates of these shapes: **do not normalize after decoding**. Multiply
  by external hRSS amplitude to obtain physical strain.
- The Gaussian transform uses 64 time bins, 32 frequency intervals,
  nu 0.5 and support 16. Packed rows contain 64×31 signed interior coefficients,
  then 32 unique DC and 32 unique Nyquist coefficients, with unique edges
  multiplied by sqrt(2). All are divided by sqrt(2048).
  Edge storage slots j=0..31 correspond to physical time centers 2j, or
  0, 2, …, 62. The original export metadata and source are preserved; the
  clarification sidecar links old/new wording hashes and unchanged archives.
- “Independent” describes the removal of redundant Wilson edge coordinates;
  it does not assert statistical independence. Full Nyquist and the complete
  real 2048-dimensional frame are retained. The Gaussian finite Gram inverse
  is included in synthesis.
- Generator final affines/bases are pretransformed: latent decoding produces
  WDG coefficients directly. Hidden layers and empirical codes are unchanged
  float32 arrays; final affine, inverse and score checks use float64 arithmetic.

## Actual storage and conditional cost

Payload includes model/coefficient arrays, empirical codes where needed,
97 IDs, uniform weights and original norms. Compressed archive size varies
with weights; exact per-file sizes and hashes are in the manifest. Shared
alignment adds 27,345 payload bytes, compressed to 8,958 bytes.

| Archive | f32 coefficient payload | f64 coefficient payload | Optional f64 score cache |
|---|---:|---:|---:|
| Original 97-frame bank | 801,220 B | 1,595,844 B | — |
| Shape PCA 4 | 49,108 B | 90,068 B | 168 B |
| Shape PCA 8 | 83,428 B | 157,156 B | 584 B |
| Shape PCA 16 | 152,068 B | 291,332 B | 2,184 B |
| Shape PCA 32 | 289,348 B | 559,684 B | 8,456 B |
| Shape VAE 8 | 551,780 B | 1,084,260 B | 33,288 B |

The existing physical float32 deployment payloads are 553,380 B for VAE 8,
145,472 B for PCA 16 and 282,752 B for PCA 32. They use float32 output parameters
and omit the added identity/weight/norm metadata. They are a separate cost
measurement from the new float64 WDG archives.

VAE compressed archives span 514,608–525,032 B for f32 coefficients and
1,036,159–1,038,444 B for f64 coefficients. On this local CPU, 4096 direct f64
coefficient outputs took about 1–3 ms after compilation. Conditional score
caches use the final transformed rows and actual Gaussian inverse at setup;
cached scoring needs no per-draw inverse or shared dense 2048-square map.
The common primary physical reference operator occupies 16,318,464 B in f64;
the 502-coordinate secondary operator occupies 8,224,768 B. Those reference
operators are shared optional setup costs, separate from archive and cache.
This does not claim the globally smallest codec or fastest implementation.

## Numerical and scientific scope

All 44 archives passed the unchanged 0.01-nat gate under four deterministic
Normal probes in primary 30–1024 Hz and secondary 300–800 Hz stationary Fourier
coordinates from the first training PSD. Shape checks use the fixed physical
probe hRSS `1e-21*sqrt(407/4096)`.

| Maximum score discrepancy | f64 coefficients | f32 coefficients |
|---|---:|---:|
| Raw bank synthesis vs original physical bank | 3.34e-7 nat | 0.001814 nat |
| Direct shape generator vs f64 physical deployment | 1.10e-8 nat | 7.51e-5 nat |
| Direct shape generator vs exact published f32 finite templates | 0.000192 nat | 0.000246 nat |

The f64 conditional cache replay discrepancy was below 4e-12 nat. The published
finite-template comparison uses the exact stored float32 waveform promoted
to float64, without normalization. These checks establish coordinate and
arithmetic fidelity at the declared probe scale; they do not establish
real-noise calibration or evidence superiority.

Independent replay checked all 44 archives using separate NumPy packing and
synthesis. It also compared all 20 f64 shape generators against the exact
published finite banks on all 25 historically exposed validation observations,
97 indices and 33 arrivals using the frozen native 4 s crop covariance.
The maximum logBF change across 500 comparisons was **5.10e-5 nat**, below
0.01 nat. That native comparison covered f64 generator archives; f32 candidates
were checked under the declared stationary probes.

Banks are noisy/reference-denoised point estimates. Extraction uncertainty
is not propagated or marginalized. About half the long 4 s denoiser synthesis
energy lies outside the retained .5 s frame; the codec preserves that existing
limitation. It supplies no clean glitch truth and no repaired extraction.
