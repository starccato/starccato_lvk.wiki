# WGD signal and blip views

- First three H1 calibration assignments from the existing frozen compressed-bank plan; their paired development CCSN sources. No visual selection, data fetch, new fit or sealed evaluation access.
- Gaussian Wilson transform: 0.5 s at 4096 Hz, nt64/nf32, nu0.5/support16. Cell spacing is7.8125 ms ×64 Hz.
- `time_signed_energy`: one clean physical CCSN versus one observed blip with noise, shown in time, signed coordinates and coefficient power. Sources retain the training source taper/Nyquist/fractional-grid treatment; observed detector frames receive mean subtraction and a Tukey0.2 window. No PSD weighting or Fourier band cut.
- `gallery`: three sources and three observed blips in full-band WGD power. Same settings and shared colour scale. This illustrates physical coefficients before training mean/scale, with a uniform per-frame display rescaling.
- `reference_weighted`: the first source, that source added to ordinary calibration noise, and the first blip. Common fixed archived H1 PSD and300–800 Hz Fourier selection. The injected source has nominal Fourier PSD norm20; this is a specified amplitude, not a calibrated real-noise SNR or a catalogue-SNR comparison.
- Each complete0.5 s displayed vector has unit L2 norm. The plotted time crop retains different energy fractions; these are reported. Equal display norm removes loudness differences, not differences in noise content.
- Unique DC/Nyquist sites occupy even physical rows; duplicate public edge entries are not displayed twice. The signed maps retain reconstruction information; power maps discard sign. Log-colour floors affect display only.
- The original double-data-taper attempt is preserved locally in `initial_double_data_taper/`. Corrected weighted detector inputs receive one common data window.

From the existing nested `starccato_lvk` environment:

```bash
UV_CACHE_DIR=/private/tmp/starccato_uv_cache \
MPLCONFIGDIR=/private/tmp/starccato_mpl \
PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=/Users/avi/Documents/projects/wdm/wdm_transform/src \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
uv run --no-sync python studies/wgd_views_20261013/plot_examples.py
```

`out_wgd_views_20261013/provenance.json` records input/source/package hashes,
conditioning, normalization, transform gates and output hashes. Numerical
display arrays and original strain stay local; the wiki receives figures,
source, provenance and checksums only. These examples establish no population
classification or search sensitivity result.
