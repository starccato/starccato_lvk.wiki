"""Direct observation-coordinate controls for the frozen continuous targets.

The reference never reads Target.products or its truncated Gram eigenfactor.
It projects each generated native component through the supplied, complete
conditioned observation columns.  These controls establish target arithmetic,
not adequacy of the real-noise model or accuracy of latent evidence sampling.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import itertools
import json
from pathlib import Path
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp
from scipy.signal.windows import tukey

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "out_wgd_inference_20261012"
DOMAINS = ("fourier", "gaussian")
GATE = 1e-8
BATCH = 256
FS, FRAME_N = 4096, 2048
PRIOR_COUNT, POSTERIOR_COUNT, TAIL_COUNT = 128, 128, 32


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _array_sha(value):
    a = np.ascontiguousarray(value)
    h = hashlib.sha256(str((a.dtype.str, a.shape)).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def _write(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _hrss_squared(native):
    """Complete embedded local taper with the frame Nyquist removed once.

    Integer source insertion changes the sign of the Nyquist sum but not its
    square. Fractional delay preserves the norm once that mode is removed.
    This is before detector response, data mean removal, taper, or band cuts.
    """
    p = np.asarray(native, dtype=float) * tukey(native.shape[-1], .2)
    return (np.sum(p * p, axis=-1) - (p @ ((-1.) ** np.arange(p.shape[-1]))) ** 2 / FRAME_N) / FS


def _points(target, posterior_z):
    label = json.dumps([target.name, target.role, [m.name for m in target.models]], separators=(",", ":"))
    seed = int.from_bytes(hashlib.sha256(label.encode()).digest()[:4], "little")
    rng = np.random.default_rng(seed)
    prior = rng.normal(size=(PRIOR_COUNT, target.dimension))
    directions = rng.normal(size=(TAIL_COUNT, target.dimension))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    # Predeclared broad radial tails, independent of likelihood values.
    tails = directions * np.linspace(3., 8., TAIL_COUNT)[:, None] * np.sqrt(target.dimension)
    common = {"prior": prior, "radial_tails": tails}
    by_domain = {}
    for domain in DOMAINS:
        groups = dict(common)
        source = posterior_z.get(domain) if isinstance(posterior_z, dict) else posterior_z
        if source is not None and len(source):
            source = np.asarray(source, dtype=float)
            if source.ndim != 2 or source.shape[1] != target.dimension:
                raise ValueError("Posterior coordinates have the wrong latent dimension")
            # Deterministic evenly spaced resamples, without score selection.
            rows = np.linspace(0, len(source) - 1, min(POSTERIOR_COUNT, len(source)), dtype=int)
            groups["posterior"] = source[rows]
        by_domain[domain] = groups
    return seed, by_domain


def _target_values_and_raw(target, z, domain):
    """Instrument the actual evaluate method; no reference products in JAX.

    Returning the generated values together with the target avoids attributing
    float32 decoder compiler-rounding differences to the eigenfactor audit.
    The ordinary production loglike is checked separately against this graph.
    """
    instrumented = jax.jit(lambda x: (target._evaluate(x, domain), target._raw(x)))
    values, raw = [], [[] for _ in target.models]
    for first in range(0, len(z), BATCH):
        chunk = z[first:first + BATCH]
        count = len(chunk)
        chunk = np.pad(chunk, ((0, BATCH - count), (0, 0)))
        result, generated = instrumented(jnp.asarray(chunk))
        values.append(tuple(np.asarray(a)[:count] for a in result))
        for k, a in enumerate(generated):
            raw[k].append(np.asarray(a)[:count])
    return tuple(np.concatenate([v[k] for v in values]) for k in range(5)), [np.concatenate(r) for r in raw]


def _direct(columns, observed, raw):
    """Original observation-space products, with every additive cross term."""
    slices, first = [], 0
    for r in raw:
        slices.append(slice(first, first + r.shape[-1]))
        first += r.shape[-1]
    if columns.shape[1] != first:
        raise ValueError("Coordinate columns differ from generated native widths")
    templates = np.stack([r @ columns[:, s].T for r, s in zip(raw, slices)], axis=-1)
    b = np.einsum("brk,r->bk", templates, observed)
    gram = np.einsum("bri,brj->bij", templates, templates)
    precision = gram + np.eye(len(raw))[None, :, :]
    chol = np.linalg.cholesky(precision)
    covariance = np.linalg.solve(precision, np.broadcast_to(np.eye(len(raw)), precision.shape))
    mean = np.einsum("bij,bj->bi", covariance, b)
    log_b = .5 * np.sum(b * mean, axis=-1) - np.log(np.diagonal(chol, axis1=-2, axis2=-1)).sum(-1)
    return (log_b, mean, covariance, b, gram), templates


def _amplitude_quadrature(observed, templates, mean, covariance, order=9):
    """Integrate the normalized prior using a joint conditional coordinate map.

    This evaluates d-Ha itself, rather than b/Gram or the analytic marginal.
    For two components the full joint Gaussian map includes their correlation.
    Gauss-Hermite integrates u~N(0,I), a=mu+chol(cov)u; log|da/du| and both
    normalized densities are explicit. An exact Gaussian integrand becomes
    constant after this map, providing a bounded, non-underresolved integral.
    """
    k = len(mean)
    if k not in (1, 2):
        raise ValueError("This bounded control supports one or two amplitudes")
    nodes, weights = np.polynomial.hermite.hermgauss(order)
    indices = np.array(list(itertools.product(range(order), repeat=k)))
    u = np.sqrt(2.) * nodes[indices]
    log_weight = np.log(weights[indices] / np.sqrt(np.pi)).sum(-1)
    transform = np.linalg.cholesky(covariance)
    a = mean[None, :] + u @ transform.T
    residual = observed[None, :] - a @ templates.T
    ratio = .5 * (observed @ observed - np.sum(residual * residual, axis=1))
    log_prior = -.5 * (np.sum(a * a, axis=1) + k * np.log(2 * np.pi))
    log_standard = -.5 * (np.sum(u * u, axis=1) + k * np.log(2 * np.pi))
    log_jacobian = np.log(np.diag(transform)).sum()
    integrand = ratio + log_prior + log_jacobian - log_standard
    log_b = float(logsumexp(log_weight + integrand))
    normalized = np.exp(log_weight + integrand - log_b)
    qmean = normalized @ a
    centered = a - qmean
    qcov = centered.T @ (centered * normalized[:, None])
    return dict(log_bayes_factor=log_b, posterior_mean_max_error=float(np.max(abs(qmean - mean))),
                posterior_covariance_max_error=float(np.max(abs(qcov - covariance))),
                transformed_integrand_range=float(np.ptp(integrand)), nodes=len(u))


def audit_target(target, coordinates, data, posterior_z=None):
    """Return strict JSON-ready controls of one constructed Target.

    ``coordinates`` and ``data`` are the same per-domain/per-detector lists
    passed to Target. ``posterior_z`` may be its saved {domain: latent array}
    or one common array. No posterior population is claimed when absent.
    """
    start = time.perf_counter()
    seed, groups_by_domain = _points(target, posterior_z)
    record = dict(target=target.name, role=target.role, models=[m.name for m in target.models],
        target_fingerprint=target.fingerprint, latent_dimension=target.dimension,
        seed=seed, error_gate=GATE, code_sha256=_sha(__file__),
        target_code_sha256=_sha(inspect.getfile(type(target))),
        model_artifact_records=[m.artifact_record for m in target.models],
        runtime=dict(python=sys.version, executable=sys.executable, jax=jax.__version__, numpy=np.__version__,
                     jax_backend=jax.default_backend(), jax_x64_enabled=bool(jax.config.jax_enable_x64)),
        reference="Direct complete observation columns; no Target.products or truncated eigenfactor",
        amplitude_prior="Independent dimensionless signed Normal(0,1), with coordinates already scaled by sigma_h",
        physical_normalization="Unit complete source h_rss after local Tukey .2 and full-frame Nyquist removal",
        posterior_waveform_convention="Target.posterior returns untapered native arrays; apply local taper and full-frame Nyquist projection before treating them as physical embedded strain",
        domains={})
    maxima = {k: 0. for k in ("log_bayes_factor", "production_graph", "amplitude_mean", "amplitude_covariance",
                              "b", "gram", "source_unit_hrss_squared", "amplitude_quadrature", "quadrature_mean", "quadrature_covariance")}
    diagnostic_rows = np.r_[np.linspace(0,PRIOR_COUNT-1,4,dtype=int),
                            PRIOR_COUNT+np.linspace(0,TAIL_COUNT-1,4,dtype=int)]
    diagnostic_points = np.concatenate(list(groups_by_domain["fourier"].values()))[diagnostic_rows]
    eager_raw = []
    latent_first = 0
    for model in target.models:
        latent_slice = slice(latent_first,latent_first+model.latent_dimension)
        native = np.asarray(model.generate(jnp.asarray(diagnostic_points[:,latent_slice])),dtype=float)
        energy = _hrss_squared(native)
        eager_raw.append(native / np.sqrt(np.maximum(energy,1e-30))[:,None])
        latent_first += model.latent_dimension
    compiler_maximum = 0.
    for domain in DOMAINS:
        columns = np.concatenate(coordinates[domain], axis=0).astype(float)
        observed = np.concatenate(data[domain]).astype(float)
        groups = groups_by_domain[domain]
        z = np.concatenate(list(groups.values()))
        evaluated, raw = _target_values_and_raw(target, z, domain)
        direct, templates = _direct(columns, observed, raw)
        production = target.loglike(z, domain=domain)
        eager_direct, _ = _direct(columns,observed,eager_raw)
        compiler_error = float(np.max(abs(eager_direct[0]-production[diagnostic_rows])))
        compiler_maximum = max(compiler_maximum,compiler_error)
        norm_errors = [abs(_hrss_squared(r) - 1.) for r in raw]
        domain_record = dict(coordinates_sha256=_array_sha(columns), data_sha256=_array_sha(observed),
            data_dimension=len(observed), additive_components=len(raw), groups={}, quadrature=[])
        domain_record["eager_generator_diagnostic"] = dict(count=len(diagnostic_rows),
            latent_sha256=_array_sha(diagnostic_points), log_bayes_factor_max_difference=compiler_error,
            normalized_wave_relative_max_difference=float(max(np.max(abs(a-b[diagnostic_rows]))/np.max(abs(b[diagnostic_rows]))
                for a,b in zip(eager_raw,raw))),
            reference="Separate eager frozen generator, independent NumPy physical normalization, complete original coordinates",
            interpretation="Includes float32 eager versus compiled decoder arithmetic; separate from the 1e-8 same-graph eigenfactor control",
            inference_accuracy_target_nats=.01, below_inference_accuracy_target=bool(compiler_error<.01))
        first = 0
        for group, points in groups.items():
            s = slice(first, first + len(points)); first += len(points)
            errors = dict(log_bayes_factor=float(np.max(abs(evaluated[0][s] - direct[0][s]))),
                production_graph=float(np.max(abs(production[s] - evaluated[0][s]))),
                amplitude_mean=float(np.max(abs(evaluated[1][s] - direct[1][s]))),
                amplitude_covariance=float(np.max(abs(evaluated[2][s] - direct[2][s]))),
                b=float(np.max(abs(evaluated[3][s] - direct[3][s]))),
                gram=float(np.max(abs(evaluated[4][s] - direct[4][s]))),
                source_unit_hrss_squared=float(max(np.max(e[s]) for e in norm_errors)))
            for key, value in errors.items(): maxima[key] = max(maxima[key], value)
            domain_record["groups"][group] = dict(count=len(points), latent_sha256=_array_sha(points),
                latent_radius_range=[float(np.min(np.linalg.norm(points, axis=1))), float(np.max(np.linalg.norm(points, axis=1)))],
                max_errors=errors, passed=bool(max(errors.values()) <= GATE))
            # Four deterministic points from each population; no score selection.
            for local in np.linspace(0, len(points)-1, min(4, len(points)), dtype=int):
                index = s.start + int(local)
                quad = _amplitude_quadrature(observed, templates[index], direct[1][index], direct[2][index])
                error = abs(quad["log_bayes_factor"] - direct[0][index])
                quad.update(group=group, local_index=int(local), analytic_max_error=float(error),
                    amplitude_components=len(raw), analytic_log_bayes_factor=float(direct[0][index]))
                maxima["amplitude_quadrature"] = max(maxima["amplitude_quadrature"], error)
                maxima["quadrature_mean"] = max(maxima["quadrature_mean"], quad["posterior_mean_max_error"])
                maxima["quadrature_covariance"] = max(maxima["quadrature_covariance"], quad["posterior_covariance_max_error"])
                domain_record["quadrature"].append(quad)
        domain_record["source_hrss_squared_ranges"] = [dict(model=m.name, native_samples=r.shape[1],
            min=float(_hrss_squared(r).min()), max=float(_hrss_squared(r).max())) for m,r in zip(target.models,raw)]
        if len(raw) == 2:
            domain_record["joint_amplitude_cross_gram_abs_max"] = float(abs(direct[4][:,0,1]).max())
            scale = np.sqrt(direct[4][:,0,0] * direct[4][:,1,1])
            domain_record["joint_amplitude_cross_correlation_abs_max"] = float(np.max(abs(direct[4][:,0,1]) / np.maximum(scale,1e-300)))
        record["domains"][domain] = domain_record
    record.update(max_errors=maxima, posterior_population_checked=all("posterior" in g for g in groups_by_domain.values()),
        eager_compiler_log_bayes_factor_max_difference=compiler_maximum,
        passed=bool(max(maxima.values()) <= GATE), seconds=time.perf_counter()-start)
    return record


def audit_matrix(case_filter=None, model_filter=None, include_incomplete=False):
    """Audit current matrix artifacts only, without changing inference files."""
    from model_adapters import load_models
    from run import make_target, target_arrays, target_specs
    from importance import _identity, Config
    models = list(load_models().values())
    cases_file, prepared_file = OUT/"cases.json", OUT/"prepared.npz"
    cases = json.loads(cases_file.read_text())["cases"]
    records, missing = [], []
    started = time.perf_counter()
    with np.load(prepared_file, allow_pickle=False) as arrays:
        for case in cases:
            if case_filter and case_filter not in case["name"]: continue
            for label, role, host, selected in target_specs(case, models):
                if model_filter and model_filter not in label: continue
                directory = OUT/"inference"/case["name"]/label
                posterior_file = directory/"posterior_latents.npz"
                if not (directory/"complete.json").exists() and not include_incomplete:
                    missing.append(dict(case=case["name"],model=label,reason="Current matrix target is incomplete")); continue
                posterior = None
                if posterior_file.exists():
                    with np.load(posterior_file, allow_pickle=False) as saved:
                        posterior = {d:np.asarray(saved[d]).copy() for d in DOMAINS}
                coords, data = target_arrays(case, arrays, role, host)
                target = make_target(case, selected, arrays, role, host)
                if (directory/"complete.json").exists():
                    result_identity = json.loads((directory/"result.json").read_text())["identity"]
                    if result_identity != _identity(target,case["name"],label,Config()):
                        raise ValueError("Completed matrix result has changed source/input identity: " + str(directory))
                path = OUT/"target_controls"/case["name"]/(label+".json")
                current = dict(case=case["name"], model=label,
                    posterior_file=str(posterior_file) if posterior is not None else None,
                    posterior_sha256=_sha(posterior_file) if posterior is not None else None,
                    complete_sha256=_sha(directory/"complete.json") if (directory/"complete.json").exists() else None,
                    result_sha256=_sha(directory/"result.json") if (directory/"result.json").exists() else None)
                previous = json.loads(path.read_text()) if path.exists() else None
                cache_reused = bool(previous and previous.get('code_sha256')==_sha(__file__) and
                    previous.get('target_code_sha256')==_sha(inspect.getfile(type(target))) and
                    previous.get('target_fingerprint')==target.fingerprint and
                    all(previous.get(k)==v for k,v in current.items()))
                if cache_reused: result=previous
                else:
                    result=audit_target(target,coords,data,posterior)
                    result.update(current)
                    _write(path,result)
                records.append(dict(case=case["name"],model=label,path=str(path),sha256=_sha(path),
                    passed=result["passed"],posterior_population_checked=result["posterior_population_checked"],
                    eager_compiler_log_bayes_factor_max_difference=result["eager_compiler_log_bayes_factor_max_difference"],
                    max_errors=result["max_errors"],seconds=result["seconds"],cache_reused=cache_reused))
                print("AUDITED",case["name"],label,result["passed"],max(result["max_errors"].values()),flush=True)
                del target; jax.clear_caches()
    maxima = {key:max(r["max_errors"][key] for r in records) for key in records[0]["max_errors"]} if records else {}
    aggregate = dict(records=records,missing=missing,total_audited=len(records),error_gate=GATE,max_errors=maxima,
        eager_compiler_log_bayes_factor_max_difference=max((r["eager_compiler_log_bayes_factor_max_difference"] for r in records),default=0.),
        passed=bool(records and not missing and all(r["passed"] and r["posterior_population_checked"] for r in records)),
        scope="Current completed matrix targets only; no latent sampling-accuracy or detector-noise adequacy claim",
        code_sha256=_sha(__file__),cases_sha256=_sha(cases_file),prepared_sha256=_sha(prepared_file),
        seconds=time.perf_counter()-started)
    suffix = "_subset" if case_filter or model_filter or include_incomplete else ""
    _write(OUT/("target_controls"+suffix+".json"),aggregate)
    return aggregate


def _optimized_pca(model, coordinates, data):
    """Benchmark-only exact normalized-PCA target in d+1 affine coordinates.

    This retains the draw-dependent physical h_rss normalization. It is not a
    conjugate shortcut for the shape-latent evidence integral.
    """
    d=model.latent_dimension
    latent=np.r_[np.zeros((1,d)),np.eye(d)]
    generated=np.asarray(model.generate(jnp.asarray(latent)),dtype=float)
    native=np.c_[generated[0],(generated[1:]-generated[0]).T]
    tapered=native*tukey(model.data_dim,.2)[:,None]
    nyquist=((-1.)**np.arange(model.data_dim))@tapered
    energy=(tapered.T@tapered-np.outer(nyquist,nyquist)/FRAME_N)/FS
    functions={}
    for domain in DOMAINS:
        observed=np.concatenate(data[domain]).astype(float)
        projected=np.concatenate(coordinates[domain],axis=0).astype(float)@native
        gram=jnp.asarray(projected.T@projected)
        b=jnp.asarray(projected.T@observed)
        energy_jax=jnp.asarray(energy)
        def evaluate(z, gram=gram, b=b, energy_jax=energy_jax):
            coefficients=jnp.c_[jnp.ones(len(z)),z]
            norm=jnp.maximum(jnp.einsum('bi,ij,bj->b',coefficients,energy_jax,coefficients),1e-30)
            projection=(coefficients@b)/jnp.sqrt(norm)
            q=jnp.einsum('bi,ij,bj->b',coefficients,gram,coefficients)/norm
            return .5*projection*projection/(1+q)-.5*jnp.log1p(q)
        compiled=jax.jit(evaluate)
        def batched(z,compiled=compiled):
            return np.concatenate([np.asarray(compiled(jnp.asarray(z[first:first+BATCH])))
                                   for first in range(0,len(z),BATCH)])
        functions[domain]=batched
    return functions


def benchmark_targets(case_filter=None, draws=65536, repeats=3):
    """Actual cached adapter and exact optimized-PCA likelihood timing only."""
    from model_adapters import load_models
    from run import make_target,target_arrays
    selected_names=('pca_gaussian_d8','pca_gaussian_d32','vae_d4_seed0','vae_d8_seed0',
                    'grouped_o3a_pca8','grouped_o3a_vae5')
    models=load_models(selected_names)
    cases=json.loads((OUT/'cases.json').read_text())['cases']
    case=next(c for c in cases if (case_filter in c['name'] if case_filter else c['kind']=='noise'))
    seed=1621012
    common=np.random.default_rng(seed).normal(size=(draws,max(m.latent_dimension for m in models.values())))
    rows=[]
    with np.load(OUT/'prepared.npz',allow_pickle=False) as arrays:
        for model in models.values():
            host=case['host'] if model.role=='glitch' else None
            coords,data=target_arrays(case,arrays,model.role,host)
            start=time.perf_counter();target=make_target(case,[model],arrays,model.role,host)
            target_construction=time.perf_counter()-start
            z=common[:,:model.latent_dimension].copy()
            record=dict(model=model.name,role=model.role,case=case['name'],host=host,
                latent_dimension=model.latent_dimension,draws=draws,latent_sha256=_array_sha(z),
                target_fingerprint=target.fingerprint,target_construction_seconds=target_construction,
                common_adapter={},optimized_pca=None)
            actual={}
            for domain in DOMAINS:
                start=time.perf_counter();target.loglike(z[:BATCH],domain)
                compile_seconds=time.perf_counter()-start
                target.loglike(z[:BATCH],domain)
                seconds=[]
                for _ in range(repeats):
                    start=time.perf_counter();values=target.loglike(z,domain);seconds.append(time.perf_counter()-start)
                actual[domain]=values
                record['common_adapter'][domain]=dict(first_compile_call_seconds=compile_seconds,
                    warm_seconds=seconds,median_warm_seconds=float(np.median(seconds)),
                    evaluations_per_second=float(draws/np.median(seconds)))
            record['domain_max_log_bayes_factor_difference']=float(np.max(abs(actual['fourier']-actual['gaussian'])))
            if model.family=='pca_gaussian' and model.role=='signal':
                start=time.perf_counter();optimized=_optimized_pca(model,coords,data)
                record['optimized_pca']=dict(construction_seconds=time.perf_counter()-start,
                    formula='Exact affine (d+1) b/Gram and complete taper/Nyquist energy quadratic; per-draw physical normalization retained',domains={})
                for domain in DOMAINS:
                    start=time.perf_counter();optimized[domain](z[:BATCH])
                    compile_seconds=time.perf_counter()-start
                    optimized[domain](z[:BATCH]);seconds=[]
                    for _ in range(repeats):
                        start=time.perf_counter();values=optimized[domain](z);seconds.append(time.perf_counter()-start)
                    error=float(np.max(abs(values-actual[domain])))
                    record['optimized_pca']['domains'][domain]=dict(first_compile_call_seconds=compile_seconds,
                        warm_seconds=seconds,median_warm_seconds=float(np.median(seconds)),
                        evaluations_per_second=float(draws/np.median(seconds)),
                        main_target_max_log_bayes_factor_difference=error,matched_target_gate=GATE,passed=bool(error<GATE))
            rows.append(record)
            print('BENCHMARKED',model.name,{d:record['common_adapter'][d]['median_warm_seconds'] for d in DOMAINS},flush=True)
            del target;jax.clear_caches()
    report=dict(records=rows,seed=seed,draws=draws,repeats=repeats,internal_batch=BATCH,
        scope='Cached likelihood only; adapter/optional exact PCA optimization timings. No training, shape integration, evidence accuracy, or whole search-speed claim',
        timing_context='Local CPU; concurrent workspace activity is not controlled. Repeat spread is retained; first compile call and target construction are separate.',
        runtime=dict(python=sys.version,executable=sys.executable,jax=jax.__version__,numpy=np.__version__,jax_backend=jax.default_backend()),
        code_sha256=_sha(__file__),target_code_sha256=_sha(HERE/'targets.py'),prepared_sha256=_sha(OUT/'prepared.npz'),
        passed=bool(all(r['domain_max_log_bayes_factor_difference']<GATE for r in rows) and
                    all(d['passed'] for r in rows if r['optimized_pca'] for d in r['optimized_pca']['domains'].values())))
    _write(OUT/'target_timing.json',report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case")
    parser.add_argument("--model")
    parser.add_argument("--include-incomplete",action="store_true")
    parser.add_argument("--benchmark",action="store_true")
    args=parser.parse_args()
    if args.benchmark: benchmark_targets(args.case)
    else: audit_matrix(args.case,args.model,args.include_incomplete)
