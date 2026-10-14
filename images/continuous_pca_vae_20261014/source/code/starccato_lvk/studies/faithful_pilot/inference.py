"""NumPyro targets with normalized waveform priors and common noise model."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from scipy.signal.windows import tukey


def interpolate(table, first, spacing, time):
    x = time/spacing-first
    index = jnp.floor(x).astype(int)
    f = x-index
    return (-f*(f-1)*(f-2)*table[index-1]+3*(f+1)*(f-1)*(f-2)*table[index]
            -3*(f+1)*f*(f-2)*table[index+1]+(f+1)*f*(f-1)*table[index+2])/6


def gaussian_integral(b, gram):
    k = jnp.eye(len(b)-1)+gram[1:, 1:]
    v = b[1:]-gram[1:, 0]
    return b[0]-.5*gram[0, 0]+.5*v@jnp.linalg.solve(k, v)-.5*jnp.linalg.slogdet(k)[1]


def build_target(projections, response, cfg, linear=None, decoder=None, latent_dimension=None,
                 detector=None, common_amplitude=False, sampled_gaussian=False,
                 reduce_amplitude_symmetry=True):
    """PCA coefficients may integrate exactly; no normalized/uniform shortcut.

    decoder accepts a single latent vector and returns the un-tapered shape.
    For the analytic PCA branch, eta is sampled from its noise-only posterior:
    E_{eta|d,N}[E_z L(d|z,eta)/L(d|eta,N)] = Z_model/Z_noise.
    For sampled waveform shapes, eta integrates conjugately at each waveform.
    """
    if (linear is None) == (decoder is None):
        raise ValueError("Specify exactly one waveform prior")
    coherent = detector is None
    names = ["H1", "L1"] if coherent else [detector]
    analytic = linear is not None and linear.prior == "normal" and not common_amplitude and not sampled_gaussian
    dimension = linear.dimension if linear is not None else latent_dimension
    if not dimension:
        raise ValueError("Missing latent dimension")
    prepared = {}
    for name in names:
        p = projections[name]
        prepared[name] = dict(root=jnp.asarray(p.root), table=jnp.asarray(p.table), first=p.first,
                              spacing=p.spacing, dd=p.segment.dd, bins=len(p.segment.data))
        if analytic:
            prepared[name]["columns"] = jnp.asarray(np.column_stack([linear.mean, linear.basis]).T @ p.root)
    lower, upper = cfg["time_prior"]
    for name in names:
        p = projections[name]
        delay = response[name]["delay"]
        lo = (p.first+1)*p.spacing
        hi = (p.first+len(p.table)-3)*p.spacing
        if lower+delay < lo or upper+delay > hi:
            raise ValueError("Prior time support outside guarded projection grid")
    mean = jnp.asarray(linear.mean) if linear is not None else None
    basis = jnp.asarray(linear.basis) if linear is not None else None
    window = jnp.asarray(tukey(cfg["waveform_samples"], cfg["template_tukey_alpha"]))
    def model():
        # (a, psi) and (-a, psi + pi/2) are identical coherent plus-only
        # waveforms. HalfNormal integrates out that redundant discrete branch.
        amplitude_prior = (dist.HalfNormal(1.) if coherent and reduce_amplitude_symmetry
                           else dist.Normal(0., 1.))
        amplitude = numpyro.sample("amplitude", amplitude_prior)
        time = numpyro.sample("time", dist.Uniform(lower, upper))
        psi = numpyro.sample("psi", dist.Uniform(0., jnp.pi)) if coherent else 0.
        if not analytic:
            prior = (dist.Uniform(jnp.asarray(linear.lower), jnp.asarray(linear.upper))
                     if linear is not None and linear.prior == "uniform"
                     else dist.Normal(jnp.zeros(dimension), jnp.ones(dimension)))
            z = numpyro.sample("latent", prior.to_event(1))
            raw = mean+basis@z if linear is not None else decoder(z)
            if common_amplitude:
                raw = raw/jnp.sqrt(jnp.sum((raw*window)**2)/cfg["fs"])*jnp.sqrt(cfg["waveform_samples"]/cfg["fs"])
        total = 0.
        b_total, gram_total = jnp.zeros(dimension+1), jnp.zeros((dimension+1, dimension+1))
        for name in names:
            p, r = prepared[name], response[name]
            factor = r["plus_zero"]*jnp.cos(2*psi)+r["plus_quarter"]*jnp.sin(2*psi) if coherent else 1.
            a = amplitude*factor
            products = interpolate(p["table"], p["first"], p["spacing"], time+r["delay"])
            shape = cfg["noise_scale_prior"]["shape"]+p["bins"]
            rate = cfg["noise_scale_prior"]["scale"]+.5*p["dd"]
            if analytic:
                eta = numpyro.sample("eta_"+name, dist.InverseGamma(shape, rate))
                columns = p["columns"]
                b_total = b_total+a*(columns@products)/eta
                gram_total = gram_total+a*a*(columns@columns.T)/eta
            else:
                q = raw@p["root"]
                delta = a*jnp.dot(q, products)-.5*a*a*jnp.dot(q, q)
                total = total-shape*jnp.log1p(-delta/rate)
        if analytic:
            total = gaussian_integral(b_total, gram_total)
        numpyro.factor("noise_relative_log_likelihood", total)
    return model, dict(analytic_gaussian_coefficients=analytic, common_physical_amplitude=common_amplitude,
                       coherent=coherent, detectors=names, dimension=dimension,
                       amplitude_prior="half_normal" if coherent and reduce_amplitude_symmetry else "normal",
                       noise_scale_treatment="noise-posterior importance identity" if analytic else "exact conjugate marginal")
