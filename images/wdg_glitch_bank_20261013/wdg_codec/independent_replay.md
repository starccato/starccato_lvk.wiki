# Independent signed-WDG codec replay

- **Status:** PASS. Original archives and models preserved.
- **Coverage:** all44 archives; signed independent packing and fullNyquist; training-only97indices and normalized weights; unchanged physical alignment.
- **Direct f64 model versus exact published finite model:** all25real validation observations,97indices and33discrete arrivals, with the frozen native4s crop covariance.
- **Maximum native logBF change:** 5.0949515753018204e-05 nat; gate0.01nat.
- **Maximum stationary Normal probe discrepancy:** 0.0018137815657930263 nat.
- **Precision:** float32 hidden arithmetic remains; final affine/published waveform rounding are separate from coordinate-transform parity.
- **Limitations:** observed-peak selection, deficient glitch coverage, estimated/noisy teacher bank and omitted extraction uncertainty remain. No search/FAR or continuous-VAE-prior validation.
