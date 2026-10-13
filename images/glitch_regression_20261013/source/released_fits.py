"""Prior-free continuous released-decoder shape-capacity diagnostics.

The signed amplitude is profiled analytically and all33 fixed native arrivals
are compared. This is bounded nonconvex optimization, not Bayesian evidence,
a continuous-prior validation, denoiser fitting or a population comparison.
"""
from __future__ import annotations

import csv
import hashlib
import inspect
import json
from pathlib import Path
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.stats import chi2

HERE = Path(__file__).resolve().parent
LVK = HERE.parents[1]
OUT = LVK / "out_glitch_regression_20261013/released"
BASE = LVK / "out_wdg_glitch_bank_20261013"
sys.path.insert(0, str(LVK / "studies/wdg_glitch_bank_20261013"))
import bank_scoring as scoring
from starccato_jax.vae import StarccatoVAE
from starccato_jax.vae.core import model as core_model

jax.config.update("jax_enable_x64", True)
SEED, STARTS, MAXITER, WALL_CAP = 20261013, 8, 150, 300.
MODELS = ("released_o2_gengli", "released_o3_pca8")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def csvwrite(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_functions(model):
    def waveform(z):
        return model.generate(z[None, :].astype(jnp.float32))[0].astype(jnp.float64)

    def scores(z, grams, products, dd):
        h = waveform(z)
        q = jnp.einsum("i,tij,j->t", h, grams, h)
        b = products @ h
        return b * b / jnp.maximum(q * dd, 1e-300), q, b

    def objective(z, grams, products, dd):
        return -jnp.max(scores(z, grams, products, dd)[0])

    def fixed_objective(z, gram, product, dd):
        h = waveform(z)
        return -(product @ h) ** 2 / jnp.maximum((h @ gram @ h) * dd, 1e-300)

    return (jax.jit(waveform), jax.jit(scores), jax.jit(jax.value_and_grad(objective)),
            jax.jit(jax.value_and_grad(fixed_objective)))


def main():
    began = time.perf_counter()
    freeze_path, archive_path = OUT / "released_input_freeze.json", OUT / "released_training_shapes.npz"
    provenance_path = OUT / "released_input_provenance.json"
    freeze = json.loads(freeze_path.read_text())
    provenance = json.loads(provenance_path.read_text())
    if sha(archive_path) != provenance["archive_sha256"] or sha(freeze_path) != provenance["freeze_sha256"]:
        raise ValueError("Released finite inputs changed")
    records = {r["tag"]: r for r in freeze["models"]}
    inputs = [freeze_path, archive_path, provenance_path, BASE / "prepared.npz",
        BASE / "calibration_noise.npz", BASE / "data_manifest.json", Path(__file__),
        Path(inspect.getfile(scoring)), Path(inspect.getfile(core_model)),
        Path(inspect.getfile(StarccatoVAE))]
    for name in MODELS:
        path = Path(records[name]["model_path"])
        if sha(path) != records[name]["model_sha256"]:
            raise ValueError("Released decoder model changed")
        inputs.append(path)
    input_hashes = {str(p): sha(p) for p in inputs}
    with np.load(BASE / "prepared.npz", allow_pickle=False) as f:
        selected = np.flatnonzero(f["roles"] == "validation")
        if len(selected) != 25:
            raise ValueError("Expected25 existing development validation observations")
        data = {k: np.asarray(f[k])[selected] for k in ("raw_frame", "psd_short", "psd_long", "event_ids")}
    manifest = json.loads((BASE / "data_manifest.json").read_text())
    if sha(BASE / "prepared.npz") != manifest["prepared_sha256"] or sha(BASE / "calibration_noise.npz") != manifest["calibration_noise_sha256"]:
        raise ValueError("Prepared source data changed")
    with np.load(BASE / "calibration_noise.npz", allow_pickle=False) as f:
        psd0, long0, noise_id = np.asarray(f["psd_short"])[0], np.asarray(f["psd_long"])[0], str(f["ids"][0])
    grid = (np.arange(scoring.N) - scoring.N // 2) / scoring.FS
    pulse = np.exp(-.5 * (grid / .008) ** 2) * np.cos(2 * np.pi * 450 * grid + np.pi / 3)
    pulse /= np.sqrt(np.sum(pulse * pulse) / scoring.FS)
    pulse = scoring.zero_shift(pulse * scoring.SIGMA_H, scoring.GLITCH_SHIFT)
    cases = [dict(case="clean_450Hz_pulse", role="analytic_clean_truth", raw=pulse,
                  psd=psd0, psd_long=long0, psd_id=noise_id)]
    cases += [dict(case="observed_" + str(event), role="historically_exposed_validation_noisy_blip",
                   raw=raw, psd=psd, psd_long=long, psd_id=str(event))
              for event, raw, psd, long in zip(data["event_ids"], data["raw_frame"], data["psd_short"], data["psd_long"])]
    plan = dict(status="Fixed capacity-diagnostic plan before continuous fit outcomes",
        source_hashes=input_hashes, models=list(MODELS), case_order=[c["case"] for c in cases],
        preprocessing="Original2048raw crop; demean,Tukeyalpha.2,300–800 inclusive; native4s PSD crop Toeplitz covariance",
        generator="Released original float32 parameters/z/decoder; intrinsic zero-mean unitRMS; promote generated512 tofloat64; center-pad andfixedsqrt8 only",
        shape_prior="No shape prior in objective; finite97 and Normal latent norm recorded for diagnostics only",
        objective="Max over33arrivals of b(z,t)^2/[q(z,t)*dd], squared absolute normalized overlap",
        amplitude="Unrestricted signed amplitude profiled exactly: Ahat=b/q; DeltaLnLprofile=b^2/(2q); report physicalsigma_H*Ahat",
        arrival_grid_native_samples=scoring.SHIFTS.tolist(), no_continuous_time=True,
        starts=dict(count=STARTS, rule=["zero", "encoder mean of standardized central512 observation",
            "published finite97 best-overlap encoded latent", "five shared deterministic Normal(0,I) draws"], seed=SEED),
        optimizer=dict(method="L-BFGS-B", latent_bounds=None, maxiter=MAXITER, maxfun=500,
            maxls=40, ftol=1e-10, gtol=3e-6, nonsmooth_arrival="All33 exact scores evaluated; optimizing their maximum is a nonconvex lower bound, not a global optimum guarantee"),
        controls=dict(cached_vs_direct_relative_gate=1e-8, profile_loglikelihood_absolute_gate=.01,
            finite_difference_steps=[.001, .002], float32_gradient_reference="Report both finite differences at fixed arrival; no1e-8 finite-difference aspiration"),
        global_elapsed_cap_seconds=WALL_CAP, partial_results_policy="Keep all completed cases/starts and explicit skipped roster if cap is reached",
        scope=["One clean analytic pulse under first calibration PSD", "All25 noisy development validation observations if within fixed elapsed cap",
            "No model training,evidence integration,search/FAR or final/evaluation reads", "Reused O3 development exposure may overlap released O3 training"])
    planpath = OUT / "continuous_fit_plan.json"
    if planpath.exists():
        if json.loads(planpath.read_text()) != plan:
            raise ValueError("Existing fixed continuous plan differs")
    else:
        write(planpath, plan)
    with np.load(archive_path, allow_pickle=False) as f:
        empirical = {name: np.asarray(f[name])[:, 768:1280] / np.sqrt(8.) for name in MODELS}
        codes = {name: np.asarray(f[name + "__latents"], dtype=float) for name in MODELS}
    models = {name: StarccatoVAE(model_dir=str(Path(records[name]["model_path"]).parent)) for name in MODELS}
    functions = {name: make_functions(models[name]) for name in MODELS}
    prior_starts = np.random.default_rng(SEED).normal(size=(5, 5))
    rows, starts_rows, controls, predictions, times = [], [], [], {}, {}
    skipped = []
    rows_operator = scoring.observation_matrix()
    for case in cases:
        if time.perf_counter() - began > WALL_CAP:
            skipped.extend((case["case"], name) for name in MODELS)
            continue
        setup = time.perf_counter()
        chol, weights, covariance = scoring.metric(case["psd"], case["psd_long"])
        obs = scoring.white(scoring.raw_features(case["raw"]), chol, weights)[0]
        dd = float(obs @ obs)
        fullop = solve_triangular(chol, rows_operator * weights[:, None], lower=True)
        operators = np.stack([fullop[:, 768 + shift:1280 + shift] * (np.sqrt(8.) * scoring.SIGMA_H)
                              for shift in scoring.SHIFTS])
        grams = operators.transpose(0, 2, 1) @ operators
        products = operators.transpose(0, 2, 1) @ obs
        arrays = (jnp.asarray(grams), jnp.asarray(products), jnp.asarray(dd))
        times[case["case"]] = dict(covariance_and_product_setup_seconds=time.perf_counter() - setup,
                                  covariance_sha256=covariance["covariance_sha256"])
        core = case["raw"][768:1280]
        core = ((core - core.mean()) / core.std()).astype(np.float32)
        for name in MODELS:
            if time.perf_counter() - began > WALL_CAP:
                skipped.append((case["case"], name))
                continue
            started = time.perf_counter()
            waveform, score, value_gradient, fixed_gradient = functions[name]
            finite_q = np.einsum("ni,tij,nj->nt", empirical[name], grams, empirical[name], optimize=True)
            finite_b = empirical[name] @ products.T
            finite_overlaps = np.sqrt(finite_b ** 2 / np.maximum(finite_q * dd, 1e-300))
            best_index, best_arrival = np.unravel_index(np.argmax(finite_overlaps), finite_overlaps.shape)
            encoder = np.asarray(models[name].encode_mean(jnp.asarray(core[None, :])))[0].astype(float)
            starts = np.r_[np.zeros((1, 5)), encoder[None, :], codes[name][best_index][None, :], prior_starts]
            initial_candidate = None
            final_candidate = None
            function_calls = 0
            compile_began = time.perf_counter()
            value_gradient(jnp.zeros(5), *arrays)[0].block_until_ready()
            compile_or_first_warm_seconds = time.perf_counter() - compile_began
            def objective(z):
                nonlocal function_calls
                function_calls += 1
                val, grad = value_gradient(jnp.asarray(z), *arrays)
                return float(val), np.asarray(grad, dtype=float)
            for start_index, z0 in enumerate(starts):
                initial_value = float(value_gradient(jnp.asarray(z0), *arrays)[0])
                candidate = (initial_value, z0.copy(), start_index, "initial", False)
                if initial_candidate is None or candidate[0] < initial_candidate[0]:
                    initial_candidate = candidate
                opt = minimize(
                    objective, z0, jac=True, method="L-BFGS-B", options=dict(maxiter=MAXITER,
                        maxfun=500, maxls=40, ftol=1e-10, gtol=3e-6))
                candidate = (float(opt.fun), np.asarray(opt.x), start_index, "optimized", bool(opt.success))
                if final_candidate is None or candidate[0] < final_candidate[0]:
                    final_candidate = candidate
                starts_rows.append(dict(case=case["case"], model=name, start=start_index,
                    initial_absolute_overlap=float(np.sqrt(max(-initial_value, 0))),
                    final_absolute_overlap=float(np.sqrt(max(-float(opt.fun), 0))),
                    success=bool(opt.success), message=str(opt.message), iterations=int(opt.nit),
                    function_evaluations=int(opt.nfev), final_latent_norm=float(np.linalg.norm(opt.x))))
            best = min(initial_candidate, final_candidate, key=lambda x: x[0])
            z, selected_start, selected_phase, selected_success = best[1:]
            overlap2, q, b = [np.asarray(v) for v in score(jnp.asarray(z), *arrays)]
            arrival = int(np.argmax(overlap2))
            h = np.asarray(waveform(jnp.asarray(z)))
            direct_template = scoring.zero_shift(np.pad(h * np.sqrt(8.), (768, 768)) * scoring.SIGMA_H,
                                                  int(scoring.SHIFTS[arrival]))
            direct_y = scoring.white(scoring.raw_features(direct_template), chol, weights)[0]
            direct_q, direct_b = float(direct_y @ direct_y), float(direct_y @ obs)
            profile, direct_profile = .5 * b[arrival] ** 2 / q[arrival], .5 * direct_b ** 2 / direct_q
            relative = max(abs(direct_q - q[arrival]) / max(abs(direct_q), 1e-100),
                           abs(direct_b - b[arrival]) / max(np.sqrt(direct_q * dd), 1e-100))
            ctrl = dict(case=case["case"], model=name, direct_q=direct_q, cached_q=float(q[arrival]),
                direct_b=direct_b, cached_b=float(b[arrival]), direct_relative_error=float(relative),
                profile_loglikelihood_error=float(abs(profile - direct_profile)))
            if case["case"] == "clean_450Hz_pulse":
                checkz = prior_starts[0]
                checkscore = np.asarray(score(jnp.asarray(checkz), *arrays)[0])
                fixed_arrival = int(np.argmax(checkscore))
                _, grad = fixed_gradient(jnp.asarray(checkz), arrays[0][fixed_arrival], arrays[1][fixed_arrival], arrays[2])
                refs = []
                for step in plan["controls"]["finite_difference_steps"]:
                    finite = []
                    for axis in range(5):
                        plus, minus = checkz.copy(), checkz.copy()
                        plus[axis] += step; minus[axis] -= step
                        fp = float(fixed_gradient(jnp.asarray(plus), arrays[0][fixed_arrival], arrays[1][fixed_arrival], arrays[2])[0])
                        fm = float(fixed_gradient(jnp.asarray(minus), arrays[0][fixed_arrival], arrays[1][fixed_arrival], arrays[2])[0])
                        finite.append((fp - fm) / (2 * step))
                    refs.append(dict(step=step, relative_norm_error=float(np.linalg.norm(np.asarray(finite) - grad) /
                        max(np.linalg.norm(grad), 1e-12)), maximum_absolute_error=float(np.max(abs(np.asarray(finite) - grad)))))
                ctrl["fixed_arrival_native_jax_gradient_finite_difference"] = refs
            ctrl["passed"] = bool(relative <= 1e-8 and abs(profile - direct_profile) <= .01)
            controls.append(ctrl)
            # The marginal amplitude term is conditional on the selected z,t.
            # It is neither profiled likelihood nor an integrated latent/time evidence.
            rows.append(dict(case=case["case"], role=case["role"], model=name,
                best_found_absolute_overlap=float(np.sqrt(max(overlap2[arrival], 0))),
                published_finite97_best_absolute_overlap=float(finite_overlaps[best_index, best_arrival]),
                best_initial_absolute_overlap=float(np.sqrt(max(-initial_candidate[0], 0))),
                selected_shift_samples=int(scoring.SHIFTS[arrival]), selected_start=int(selected_start),
                selected_phase=selected_phase, selected_optimizer_success=selected_success,
                converged_starts=sum(r["success"] for r in starts_rows[-STARTS:]), starts=STARTS,
                latent_norm=float(np.linalg.norm(z)), latent_standard_normal_radius_survival=float(chi2.sf(z @ z, 5)),
                data_norm=dd, template_norm_q=float(q[arrival]), data_template_product_b=float(b[arrival]),
                signed_amplitude_mle_sigma=float(b[arrival] / q[arrival]),
                signed_amplitude_mle_hrss=float(scoring.SIGMA_H * b[arrival] / q[arrival]),
                profile_loglikelihood_ratio=float(profile),
                conditional_amplitude_marginal_logBF=float(scoring.amplitude_terms(b[arrival], q[arrival])),
                direct_control_passed=ctrl["passed"], objective_function_calls=function_calls,
                compile_or_first_warm_seconds=compile_or_first_warm_seconds, elapsed_seconds=time.perf_counter() - started))
            predictions[name + "__" + case["case"] + "__latent"] = z
            predictions[name + "__" + case["case"] + "__native512"] = h
            csvwrite(OUT / "continuous_fits.csv", rows)
            csvwrite(OUT / "continuous_fit_starts.csv", starts_rows)
            print(json.dumps(dict(progress=len(rows), case=case["case"], model=name,
                overlap=rows[-1]["best_found_absolute_overlap"], finite97=rows[-1]["published_finite97_best_absolute_overlap"],
                seconds=rows[-1]["elapsed_seconds"], converged=rows[-1]["converged_starts"])), flush=True)
    np.savez_compressed(OUT / "continuous_fit_predictions.npz", **predictions)
    unchanged = all(sha(p) == h for p, h in input_hashes.items())
    passed = unchanged and all(c["passed"] for c in controls)
    result = dict(status="complete" if len(rows) == len(cases) * 2 else "incomplete_fixed_elapsed_cap",
        passed_numerical_controls=passed, source_and_input_hashes=input_hashes,
        inputs_unchanged=unchanged, plan_sha256=sha(planpath), completed=len(rows), expected=len(cases) * 2,
        skipped=[dict(case=c, model=m) for c, m in skipped], controls=controls, case_setup=times,
        output_hashes={name: sha(OUT / name) for name in ("continuous_fits.csv", "continuous_fit_starts.csv", "continuous_fit_predictions.npz")},
        wall_seconds=time.perf_counter() - began, scope=plan["scope"],
        interpretation="Bestfound nonconvex prior-free optimization; realwaveform overlaps include noise; conditional amplitude term is not continuous-prior evidence")
    write(OUT / "continuous_fit_summary.json", result)
    print(json.dumps(dict(status=result["status"], completed=len(rows), passed=passed,
                         wall_seconds=result["wall_seconds"])), flush=True)
    if not passed:
        raise ValueError("Continuous-fit numerical controls failed; failures preserved")


if __name__ == "__main__":
    main()
