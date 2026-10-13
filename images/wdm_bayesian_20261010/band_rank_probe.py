"""Rank of the actual WDM-VAE576 support after its declared Fourier band cut.

This reads only fixed mask/gain/band metadata, never waveform values. A
positive PSD gain changes covariance eigenvalues but cannot restore degrees
of freedom removed by the 300--800Hz projection.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time

import jax
import numpy as np
from wdm_transform import TimeSeries

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO/'studies/wdm_bank_20261010'))
from parity_probe import pack

OUT=REPO/'out_wdm_bayesian_20261010'
VAE=REPO/'out_wdm_vae_20261010'
N,FS,NT=2048,4096,64
jax.config.update('jax_enable_x64',True)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')


def main():
    started=time.monotonic()
    preparation=json.loads((VAE/'prepare.json').read_text())
    features=VAE/'features.npz'
    if sha(features)!=preparation['features_sha256']:
        raise ValueError('Actual frozen feature metadata changed')
    with np.load(features) as f:
        # Do not request any waveform/train/checkpoint/evidence arrays.
        mask=f['mask'].copy();band=f['band'].copy();gain=f['exact_gain'].copy()
    bins=np.flatnonzero(band)
    if len(mask)!=576 or len(bins)!=251 or bins[0]<=0 or bins[-1]>=N//2:
        raise ValueError('Probe expects the actual fixed576 support and251 interior positive bins')
    OUT.mkdir(exist_ok=True)
    np.savez(OUT/'band_rank_inputs.npz',mask=mask,band=band,positive_bins=bins,reference_gain=gain)
    input_manifest=dict(
        status='Frozen actual training-only metadata before basis calculation',
        scope='White-Gaussian rank/covariance geometry for actual fixed analysis band and WDM support; no waveform values, detector strain, heldout selection or training',
        n=N,fs=FS,nt=NT,nf=N//NT,coordinates=len(mask),positive_bins=len(bins),
        input_sha256=sha(OUT/'band_rank_inputs.npz'),code_sha256=sha(__file__),
        source_features_sha256=sha(features),source_preparation_sha256=sha(VAE/'prepare.json'),
        packing_helper_sha256=sha(REPO/'studies/wdm_bank_20261010/parity_probe.py'),
        versions={p:importlib.metadata.version(p) for p in ('wdm-transform','jax','numpy')},
    )
    write(OUT/'band_rank_input_manifest.json',input_manifest)
    sample=np.arange(N)
    phase=2*np.pi*bins[:,None]*sample[None,:]/N
    basis=np.sqrt(2/N)*np.concatenate([np.cos(phase),np.sin(phase)],axis=0)
    time_gram=basis@basis.T
    full=np.asarray(pack(TimeSeries(basis,dt=1/FS,backend='jax').to_wdm(nt=NT).coeffs))/np.sqrt(N)
    operator=full[:,mask]
    _,singular,vh=np.linalg.svd(operator,full_matrices=False)
    rank=int(np.sum(singular>singular.max()*max(operator.shape)*np.finfo(float).eps))
    covariance=operator.T@operator
    marginal=np.diag(covariance)
    standard=np.sqrt(marginal)
    correlation=covariance/standard[:,None]/standard[None,:]
    outside=np.ones(N,dtype=bool);outside[mask]=False
    covariance_eigenvalues=np.linalg.eigvalsh(covariance)
    weighted_operator=operator*np.tile(gain[bins],2)[:,None]
    weighted_singular=np.linalg.svd(weighted_operator,compute_uv=False)
    weighted_rank=int(np.sum(weighted_singular>weighted_singular.max()*max(weighted_operator.shape)*np.finfo(float).eps))
    rng=np.random.default_rng(2026101059)
    native_draws=rng.normal(size=(128,len(basis)))
    wdm_draws=native_draws@operator
    exact_dd=np.sum(native_draws**2,axis=1)
    independent=wdm_draws@vh.T/singular[None,:]
    range_dd=np.sum(independent**2,axis=1)
    diagonal_dd=np.sum(wdm_draws**2/marginal[None,:],axis=1)
    pseudo_logdet=float(2*np.log(singular).sum())
    result=dict(
        scope=input_manifest['scope'],input_manifest_sha256=sha(OUT/'band_rank_input_manifest.json'),
        time_basis='502 independent orthonormal real cosine/sine vectors from251 retained positive Fourier bins; no DC/Nyquist is in this band',
        operator_shape=list(operator.shape),selected_wdm_coordinates=len(mask),retained_independent_real_dimensions=len(basis),operator_rank=rank,
        dependent_wdm_directions=len(mask)-rank,reference_gain_weighted_operator_rank=weighted_rank,
        time_basis_orthogonality_max_error=float(np.max(abs(time_gram-np.eye(len(basis))))),
        support_mask_omitted_basis_energy_maximum=float(np.max(np.sum(full[:,outside]**2,axis=1))),
        operator_nonzero_singular_value_range=[float(singular.min()),float(singular.max())],
        covariance_eigenvalue_range=[float(covariance_eigenvalues.min()),float(covariance_eigenvalues.max())],
        covariance_numerical_zero_eigenvalues=int(np.sum(abs(covariance_eigenvalues)<1e-10)),
        covariance_pseudologdet=pseudo_logdet,
        marginal_variance_range=[float(marginal.min()),float(marginal.max())],
        maximum_absolute_offdiagonal_correlation=float(np.max(abs(correlation-np.eye(len(mask))))),
        exact_white_band_expected_dd=len(basis),diagonal_exact_marginal_expected_dd=len(mask),
        simulation=dict(draws=128,exact_mean_dd=float(exact_dd.mean()),range_whitened_mean_dd=float(range_dd.mean()),diagonal_mean_dd=float(diagonal_dd.mean()),range_vs_native_dd_max_error=float(np.max(abs(range_dd-exact_dd))),
                        normalized_range_log_likelihood_example=float(-.5*(rank*np.log(2*np.pi)+pseudo_logdet+range_dd[0]))),
        density_measure='The576-coordinate covariance is singular: no normalized Lebesgue density inR576. A Gaussian density can be defined on its502-dimensional range, using an orthonormal range basis and pseudodeterminant, or directly on retained independent Fourier coordinates.',
        diagonal_warning='Treating all576 active WDM entries as independent Gaussian detector-noise samples double-counts constrained coordinates. Exact marginal variances do not restore independence; expected diagonal chi-square sum is576 while the true independent rank is502.',
        training_distinction='The directVAE used a declared576-feature reconstruction-error penalty. That is a compression training objective, not a calibrated detector-data likelihood or astrophysical latent prior.',
        psd_gain_note='The actual positive reference gain preserves rank502. Under its idealreferencePSD whitening, the covariance inselected coordinates is the whiteband projector; the same constraints remain.',
        band_edge_note='Sharp band truncation differs from a full orthogonal coordinate change. Dropped Fourier noise directions and the retained-subspace measure must be explicit; fullspace likelihood formulas cannot silently use576 as the independent dimension.',
        numerical_passed=bool(rank==502 and weighted_rank==502 and np.max(abs(time_gram-np.eye(len(basis))))<1e-10 and np.max(np.sum(full[:,outside]**2,axis=1))<1e-10 and np.max(abs(range_dd-exact_dd))<1e-8),
        seconds=time.monotonic()-started,
    )
    write(OUT/'band_rank_probe.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
