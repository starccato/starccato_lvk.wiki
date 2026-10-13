"""Matched time/signed-WDM views of existing development examples only.

No downloads, model fits, heldout outcome selection, or sealed final evaluation.
Both displays use the first already-frozen calibration assignment and the same
reference PSD, spectral band, analysis window, and complete weighted norm.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/starccato_mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import jax
import numpy as np
from scipy.signal.windows import tukey
from wdm_transform import TimeSeries
import wdm_transform

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "out_wdm_bayesian_20261010"
FS, N, NT = 4096, 16384, 256
FLOW, FMAX = 300., 800.
VIEW_SECONDS = .25
INJECTED_REFERENCE_SNR = 20.
HISTORY = Path("/Users/avi/.codex/visualizations/2026/07/18/019f72ad-ec01-7b72-898f-d1531d144a78")
sys.path.insert(0, str(REPO / "studies/wdm_bank_20261010"))
from parity_probe import pack

jax.config.update("jax_enable_x64", True)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plan_path = REPO / "out_compressed_bank_20261010/plan.json"
    plan = read_json(plan_path)
    assignment = plan["assignments"][0]
    event = assignment["episode"]["event"]
    if assignment["cohort"] != "calibration" or event["split"] != "calibration":
        raise ValueError("Example must be the previously frozen first calibration assignment")
    archive_path = REPO.parent / assignment["episode"]["path"]
    if sha(archive_path) != assignment["episode"]["sha256"]:
        raise ValueError("Archived calibration input changed")
    source_path = REPO / "out_faithful_pca_vae/waveforms_evidence_validation.npz"
    if sha(source_path) != plan["heldout_sha256"]:
        raise ValueError("Frozen development source changed")
    waveform_row = assignment["waveform"]["row"]
    with np.load(source_path, allow_pickle=False) as arrays:
        signal_shape = np.asarray(arrays["x"][waveform_row], float)
        source_time = np.asarray(arrays["time"], float)
        source_name = str(arrays["names"][waveform_row])
    if source_name != assignment["waveform"]["name"]:
        raise ValueError("Predeclared waveform name/index mismatch")
    with np.load(archive_path, allow_pickle=False) as arrays:
        full_glitch = np.asarray(arrays["glitch_H1_full"], float)
        glitch_start = float(arrays["glitch_H1_t0"])
        glitch_gps = float(arrays["glitch_H1_gps"])
        reference_psd = np.asarray(arrays["noise_H1_psd"], float)
        reference_noise_gps = float(arrays["noise_H1_gps"])
        full_noise = np.asarray(arrays["noise_H1_full"], float)
        noise_start = float(arrays["noise_H1_t0"])
    if event["host"] != "H1" or glitch_gps != event["gps"]:
        raise ValueError("Unexpected example detector/time")
    center = int(np.rint((glitch_gps-glitch_start)*FS))
    glitch = full_glitch[center-N//2:center+N//2]
    if len(glitch) != N:
        raise ValueError("Incomplete archived four-second segment")
    glitch_center_offset = glitch_start + center/FS-glitch_gps
    noise_center = int(np.rint((reference_noise_gps-noise_start)*FS))
    noise = full_noise[noise_center-N//2:noise_center+N//2]
    if len(noise) != N:
        raise ValueError("Incomplete archived calibration-noise segment")
    time = (np.arange(N)-N//2)/FS
    frequency = np.fft.rfftfreq(N, 1/FS)
    psd = np.interp(frequency, np.fft.rfftfreq(16384, 1/FS), reference_psd)
    band = (frequency >= FLOW) & (frequency <= FMAX)
    if np.any(~np.isfinite(psd[band])) or np.any(psd[band] <= 0):
        raise ValueError("Invalid calibration PSD")
    gain = np.zeros_like(psd)
    gain[band] = np.sqrt(np.median(psd[band])/psd[band])
    # Preserve the source model's existing Tukey boundary treatment, then
    # apply the same four-second processing to both displayed vectors.
    signal = np.zeros(N)
    source_start = N//2+int(np.floor(source_time[0]*FS))
    source_offset = source_time[0]-(source_start-N//2)/FS
    signal[source_start:source_start+len(signal_shape)] = signal_shape*tukey(len(signal_shape), .2)
    signal = np.fft.irfft(np.fft.rfft(signal)*np.exp(-2j*np.pi*frequency*source_offset), n=N)
    window = tukey(N, .2)
    weighted_vectors = [np.fft.irfft(np.fft.rfft((values-values.mean())*window)*gain,n=N)
        for values in (signal, noise, glitch)]
    # The nominal reference-PSD signal norm is the usual one-sided Fourier
    # quadratic form. It is a declared injection amplitude, not a validated
    # real-noise likelihood or an estimate of the observed glitch SNR.
    unit_to_reference_norm = np.sqrt(2/(FS*np.median(psd[band])))
    injection_factor = INJECTED_REFERENCE_SNR/(np.linalg.norm(weighted_vectors[0])*unit_to_reference_norm)
    injected_source = injection_factor*weighted_vectors[0]
    injected_reference_norm = float(np.linalg.norm(injected_source)*unit_to_reference_norm)
    nominal_signal_fd = injection_factor*np.fft.rfft((signal-signal.mean())*window)
    fourier_source_norm = float(np.sqrt(4/(N*FS)*np.sum(np.abs(nominal_signal_fd[band])**2/psd[band])))
    if not np.isclose(fourier_source_norm,INJECTED_REFERENCE_SNR,rtol=1e-12):
        raise ValueError("Declared injection reference norm did not replay")
    display_vectors = [weighted_vectors[0],weighted_vectors[1]+injected_source,weighted_vectors[2]]
    processed, normalizations = [], []
    for weighted in display_vectors:
        norm = float(np.linalg.norm(weighted))
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("Degenerate processed example")
        processed.append(weighted/norm)
        normalizations.append(norm)
    processed = np.asarray(processed)
    time_mask = np.abs(time) <= VIEW_SECONDS
    displayed_energy = np.sum(processed[:, time_mask]**2, axis=1)
    transform = TimeSeries(processed, dt=1/FS, backend="jax").to_wdm(nt=NT)
    coeffs = np.asarray(transform.coeffs)/np.sqrt(N)
    coordinates = pack(np.asarray(transform.coeffs))/np.sqrt(N)
    reconstructed = np.asarray(transform.to_time_series().data)
    roundtrip = float(np.linalg.norm(reconstructed-processed)/np.linalg.norm(processed))
    norm_error = float(np.max(np.abs(np.sum(coordinates**2, axis=1)-np.sum(processed**2, axis=1))))
    if roundtrip > 1e-10 or norm_error > 1e-10:
        raise ValueError("Display transform failed reconstruction/energy parity")
    wdm_time = np.asarray(transform.time_grid)-N/(2*FS)
    wdm_frequency = np.asarray(transform.freq_grid)
    tmask = np.abs(wdm_time) <= VIEW_SECONDS
    fmask = (wdm_frequency >= 192) & (wdm_frequency <= 928)
    images = coeffs[:, tmask][:, :, fmask]
    signed_limit = float(np.max(np.abs(images)))
    energy_limit = signed_limit**2
    # A common finite display floor affects the colors, not coefficients.
    energy_floor = energy_limit*1e-5
    labels = [f"Intrinsic CCSN: {source_name}\nDevelopment source; no detector noise",
              f"Same CCSN + calibration noise\nInjected source reference norm {INJECTED_REFERENCE_SNR:.0f}",
              f"Archived H1 blip: GPS {glitch_gps:.5f}\nReal detector strain includes noise"]
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10,
        "pdf.fonttype":42, "axes.spines.top":False, "axes.spines.right":False})
    fig, axes = plt.subplots(3,3,figsize=(14.5,9),sharex=True,
        gridspec_kw={"height_ratios":[.8,1,1]})
    fig.subplots_adjust(left=.065,right=.89,bottom=.14,top=.84,wspace=.12,hspace=.20)
    time_limit = float(np.max(np.abs(processed[:,time_mask])))*1.07
    signed_mappable = energy_mappable = None
    for column in (0,1,2):
        ax = axes[0,column]
        ax.plot(time[time_mask],processed[column,time_mask],color=("#2f6b9a","#547c55","#bc6934")[column],lw=.8)
        ax.set_title(labels[column],fontsize=9)
        ax.set_ylim(-time_limit,time_limit);ax.grid(color="#dedfe2",lw=.5)
        for row in (1,2):
            ax = axes[row,column]
            values = images[column].T
            if row == 1:
                signed_mappable = ax.pcolormesh(wdm_time[tmask],wdm_frequency[fmask],values,
                    shading="nearest",cmap="RdBu_r",vmin=-signed_limit,vmax=signed_limit,rasterized=True)
            else:
                energy_mappable = ax.pcolormesh(wdm_time[tmask],wdm_frequency[fmask],np.maximum(values**2,energy_floor),
                    shading="nearest",cmap="magma",norm=LogNorm(vmin=energy_floor,vmax=energy_limit),rasterized=True)
            for boundary in (FLOW,FMAX):ax.axhline(boundary,color="#808080",ls=":",lw=.7)
            ax.set_ylim(192,928)
        axes[2,column].set_xlabel("Time from source center / glitch trigger [s]")
        for ax in axes[:,column]:
            ax.set_xlim(-VIEW_SECONDS,VIEW_SECONDS);ax.axvline(0,color="#777777",lw=.65,alpha=.7)
    axes[0,0].set_ylabel("Weighted time amplitude")
    axes[1,0].set_ylabel("Signed WDM\nFrequency center [Hz]")
    axes[2,0].set_ylabel("WDM energy\nFrequency center [Hz]")
    cax=fig.add_axes((.905,.401,.012,.218));fig.colorbar(signed_mappable,cax=cax,label="Signed coefficient / unit total norm")
    cax=fig.add_axes((.905,.14,.012,.218));fig.colorbar(energy_mappable,cax=cax,label="Coefficient² / total weighted norm²")
    fig.suptitle("The same data in time and WDM — simulated CCSN and real blip",fontsize=14,y=.98)
    fig.text(.065,.92,"Matched 300–800 Hz fixed reference-PSD weighting; each complete 4 s vector has unit display norm.",fontsize=10)
    fig.text(.065,.885,f"Central ±0.25 s retains {100*displayed_energy[0]:.1f}% / {100*displayed_energy[1]:.1f}% / {100*displayed_energy[2]:.1f}% of norm². Both right columns include real detector noise.",fontsize=9)
    fig.text(.065,.08,"WDM: Δt = 15.625 ms, Δf = 32 Hz. Dotted lines mark the Fourier band; WDM windows extend beyond their center frequencies.",fontsize=8.5)
    fig.text(.065,.045,"Injection amplitude uses a nominal Fourier PSD norm; real-noise whitening is unvalidated. Energy drops sign. One example gives no classification/search result.",fontsize=8.5)
    fig.savefig(OUT/"time_wdm_examples.png",dpi=180)
    fig.savefig(OUT/"time_wdm_examples.pdf")
    plt.close(fig)
    # Analysis arrays remain local and are not copied to wiki assets.
    arrays_path=OUT/"time_wdm_examples_local.npz"
    np.savez(arrays_path,time=time,processed=processed,wdm_time=wdm_time,wdm_frequency=wdm_frequency,coeffs=coeffs,gain=gain)
    files = {"plan":plan_path,"source_evidence_validation":source_path,"calibration_archive":archive_path,
        "packing_helper":REPO/"studies/wdm_bank_20261010/parity_probe.py","plot_script":Path(__file__)}
    historical_files = {name:HISTORY/name for name in ("build_wdm_comparison.py","wdm-comparison-preview.png","wdm-ccsne-vs-glitch.html","wdm_ccsne_glitch_data/e0/manifest.json")}
    provenance = dict(status="Illustrative development examples; no classification or search validation",
        selection="First already-frozen calibration assignment and its paired waveform; no visual/outcome selection",
        source=dict(kind="Intrinsic simulated CCSN source shape",name=source_name,row=waveform_row,role="evidence_validation / historical development",eos=assignment["waveform"]["eos"],noise_added=False),
        injected_source=dict(source_name=source_name,noise_detector="H1",noise_gps=reference_noise_gps,noise_split="calibration",declared_reference_norm=INJECTED_REFERENCE_SNR,replayed_time_reference_norm=injected_reference_norm,replayed_fourier_reference_norm=fourier_source_norm,reference_norm_definition="rho² = 4/(N*fs) sum_band |rFFT((h-mean(h))*Tukey)|² / PSD; fixed-periodic Fourier quadratic form, not validated real-noise covariance",injection_factor=injection_factor,noise_reference_norm=float(np.linalg.norm(weighted_vectors[1])*unit_to_reference_norm)),
        glitch=dict(kind="Actual archived detector strain, including noise",detector="H1",gps=glitch_gps,catalog_snr=event["catalog_snr"],split="calibration",event_id=event["id"],gravityspy_id=event["gravityspy_id"],rounding_center_offset_s=glitch_center_offset),
        reference_psd=dict(archive_key="noise_H1_psd",detector="H1",gps=reference_noise_gps,same_reference_as_direct_wdm_vae=True),
        processing=dict(n=N,fs=FS,nt=NT,nf=N//NT,band_hz=[FLOW,FMAX],full_window="Tukey alpha0.2 after mean removal",source_boundary_window="Existing 407-sample source Tukey alpha0.2 before fractional-grid embedding",reference_gain="sqrt(median_band_PSD/PSD) in Fourier band; zero outside",normalization="Separate complete 4 s L2 band-weighted norms; unit energy for each display; this is not equal measured signal SNR",normalization_factors=normalizations,frequency_view_hz=[192,928],time_view_s=[-VIEW_SECONDS,VIEW_SECONDS],displayed_time_energy_fraction=displayed_energy.tolist(),energy_color_floor=energy_floor,signed_color_limit=signed_limit),
        validation=dict(time_unit_norms=np.sum(processed**2,axis=1).tolist(),packed_unit_norms=np.sum(coordinates**2,axis=1).tolist(),wdm_roundtrip_relative_error=roundtrip,packed_energy_absolute_error=norm_error),
        limitations=["One selected waveform and one catalogued blip do not establish class separation or population performance.","The left signal is intrinsic and noise-free; the middle adds real ordinary calibration strain; the right blip is observed detector strain and includes noise.","Equal weighted norm is a display normalization, not a claim of equal astrophysical/detector signal SNR. The middle source uses a declared nominal reference-PSD norm20; the blip catalogue SNR23.19 has a different definition.","Signed WDM is an invertible change of coordinates. Power images lose sign, and displaying a time/frequency subset omits coordinates.","Reference weighting uses one archived calibration PSD and a periodic four-second Fourier analysis; real-noise covariance/likelihood adequacy is not validated by this plot.","Current WDM-VAE and earlier time-domain VAE trials differ in metric/support/architecture/objective; this figure is not a controlled domain-performance comparison."],
        no_sealed_evaluation=True,no_new_data_fetch=True,no_model_training=True,
        packages={p:importlib.metadata.version(p) for p in ("numpy","scipy","jax","matplotlib","wdm-transform")},
        wdm_package_source_sha256={p:sha(Path(wdm_transform.__file__).parent/p) for p in ("windows.py","signal_processing.py","datatypes/series.py","datatypes/wdm.py","backends/jax_backend.py","transforms/__init__.py","transforms/xp_backend.py","transforms/jax_backend.py")},
        input_hashes={k:dict(path=str(p),sha256=sha(p)) for k,p in files.items()},
        historical_artifacts={k:dict(path=str(p),sha256=sha(p)) for k,p in historical_files.items() if p.exists()},
        output_hashes={name:sha(OUT/name) for name in ("time_wdm_examples.png","time_wdm_examples.pdf","time_wdm_examples_local.npz")})
    (OUT/"time_wdm_examples.json").write_text(json.dumps(provenance,indent=2,allow_nan=False)+"\n")
    (OUT/"README_examples.md").write_text("\n".join([
        "# Time and WDM examples", "", "- **Purpose:** show the same processed vector in time, signed WDM and WDM energy coordinates.",
        f"- **Signal:** intrinsic `{source_name}`, frozen evidence-validation row {waveform_row}; no added detector noise.",
        f"- **Signal in noise:** the same intrinsic waveform added to archived H1 calibration-noise strain. Injected source nominal reference-PSD norm {INJECTED_REFERENCE_SNR:.0f} before final display normalization; this is not a validated real-noise SNR estimate.",
        f"- **Blip:** archived H1 calibration strain at GPS {glitch_gps:.5f}; catalogue SNR {event['catalog_snr']:.2f}; includes detector noise.",
        "- **Matching:** one calibration PSD, 300–800 Hz, same 4 s analysis processing and equal complete band-weighted norm. Equal norm removes loudness, not the difference in noise content.",
        f"- **Displayed crop:** central ±0.25 s contains {100*displayed_energy[0]:.1f}% / {100*displayed_energy[1]:.1f}% / {100*displayed_energy[2]:.1f}% of complete weighted energy (intrinsic / signal in noise / blip in noise).",
        "- **Selection:** the first already-frozen calibration assignment and its paired source. No visual outcome selection.",
        "- **Transform:** WDM nt256/nf64; 15.625 ms / 32 Hz. Signed coordinates reconstruct the processed time signal; energy alone discards sign.",
        "- **Scope:** one example per class, one PSD; no class-separation, prior, covariance or search claim. WDM itself adds no information to a complete invertible representation.",
        "- **Model comparison:** current direct-WDM VAE beats matched latent-rank PCA in some reconstruction summaries, but stronger PCA gives better fidelity at lower storage. Previous time-domain VAEs used a different metric/architecture/objective, so the existing trials do not isolate a wavelet-domain benefit.",
        "", "![Time and signed WDM views](time_wdm_examples.png)", "",
        "- `time_wdm_examples.json`: exact source/PSD identities, checks, processing and artifact hashes.",
        "- `time_wdm_examples_local.npz`: local numerical replay arrays; do not publish as wiki assets.",
        f"- [Earlier July18 figure]({HISTORY/'wdm-comparison-preview.png'}): injection SNR20.6 versus blip catalogue SNR181.5; the old visual is affected by that amplitude difference.", ""]))
    print(json.dumps(dict(png=str(OUT/"time_wdm_examples.png"),validation=provenance["validation"],source=source_name,event=event["id"]),indent=2))


if __name__ == "__main__":
    main()
