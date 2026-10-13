"""Defensive latent importance sampling with frozen, paired-domain proposals.

Two independent prior Sobol pilots construct a Fourier-only proposal. Four
independent fresh scrambled Sobol evaluation batches use exactly the same
draws in both domains. Proposals never adapt to the final evaluation values.
Only compact records and reproducible posterior resamples are saved.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import time
import warnings

import numpy as np
from scipy.linalg import cholesky, cho_solve, solve_triangular
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp, ndtri
from scipy.stats import chi2, qmc

DOMAINS = ("fourier", "gaussian")
PROTOCOL = Path(__file__).with_name("PROTOCOL.md")


@dataclass(frozen=True)
class Config:
    pilot_draws: int = 4096
    evaluation_draws: tuple[int, ...] = (4096, 16384, 65536)
    evaluation_batches: int = 4
    diverse_top_starts: int = 6
    prior_starts: int = 4
    start_minimum_distance: float = 1.
    optimizer_maxiter: int = 120
    optimizer_gtol: float = 1e-5
    precision_floor: float = .1
    precision_ceiling: float = 1e4
    student_df: float = 7.
    defensive_prior_weight: float = .05
    mode_mahalanobis_distance: float = 1.
    likelihood_chunk: int = 1024
    ess_minimum: float = 100.
    ess_fraction_minimum: float = .01
    maximum_weight: float = .01
    batch_logB_range_maximum: float = .1
    paired_loglike_tolerance: float = .01
    paired_posterior_l1_tolerance: float = .01
    posterior_resample_count: int = 4096


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stable_seed(case_name, model_name, purpose):
    """A process-independent uint32 seed; Python's salted hash is never used."""
    encoded=json.dumps([str(case_name),str(model_name),str(purpose)],ensure_ascii=False,separators=(",",":")).encode()
    return int.from_bytes(hashlib.sha256(encoded).digest()[:4],"big")


def _save(path, record):
    path=Path(path)
    temporary=path.with_name(path.name+".tmp")
    temporary.write_text(json.dumps(record,indent=2,sort_keys=True,allow_nan=False)+"\n")
    os.replace(temporary,path)


def _normal_logpdf(x):
    return -.5*(x.shape[-1]*np.log(2*np.pi)+np.sum(x*x,axis=-1))


def _uniforms(n, dimension, seed):
    power=int(np.log2(n))
    if n != 2**power:raise ValueError("Sobol budgets must be powers of two")
    u=qmc.Sobol(dimension,scramble=True,seed=seed).random_base2(power)
    return np.clip(u,np.finfo(float).eps,1-np.finfo(float).eps)


def _likelihood(target, z, domain, chunk):
    values=[]
    for first in range(0,len(z),chunk):
        value=np.asarray(target.loglike(z[first:first+chunk],domain=domain),dtype=float)
        if value.shape != (min(chunk,len(z)-first),):
            raise ValueError("Target loglike must return one value per latent draw")
        values.append(value)
    result=np.concatenate(values)
    if not np.isfinite(result).all():raise FloatingPointError("Nonfinite "+domain+" likelihood product")
    return result


def _pilot_and_proposal(target, case_name, model_name, config, identity):
    dimension=int(target.dimension)
    pilots=[]; all_z=[]; all_joint=[]
    started=time.monotonic()
    for index in range(2):
        seed=stable_seed(case_name,model_name,f"proposal_pilot_{index}")
        z=ndtri(_uniforms(config.pilot_draws,dimension,seed))
        ll=_likelihood(target,z,"fourier",config.likelihood_chunk)
        joint=ll+_normal_logpdf(z)
        pilots.append(dict(index=index,seed=seed,draws=len(z),finite=True,
            joint_minimum=float(joint.min()),joint_maximum=float(joint.max()),
            proposal_only_prior_logmean_likelihood=float(logsumexp(ll)-np.log(len(ll)))))
        all_z.append(z);all_joint.append(joint)
    z=np.concatenate(all_z);joint=np.concatenate(all_joint)
    selected=[]
    for index in np.argsort(-joint,kind="stable"):
        candidate=z[index]
        if not selected or all(np.linalg.norm(candidate-s["z"])>=config.start_minimum_distance for s in selected):
            selected.append(dict(z=candidate,origin="diverse_top_prior_pilot",pilot=int(index//config.pilot_draws),pilot_row=int(index%config.pilot_draws)))
        if len(selected)>=config.diverse_top_starts:break
    # Prior starts are declared indices, not chosen by their likelihoods.
    for index in range(config.prior_starts):
        pilot=index%2;row=(index//2)*127
        selected.append(dict(z=all_z[pilot][row],origin="fixed_prior_pilot_start",pilot=pilot,pilot_row=row))
    optimizations=[]; candidates=[]
    for index,start in enumerate(selected):
        began=time.monotonic();calls=0
        def objective(point):
            nonlocal calls
            calls+=1
            value,gradient=target.joint_value_grad(np.asarray(point,dtype=float))
            value=float(np.asarray(value));gradient=np.asarray(gradient,dtype=float)
            if not np.isfinite(value) or gradient.shape!=(dimension,) or not np.isfinite(gradient).all():
                raise FloatingPointError("Nonfinite latent MAP objective/gradient")
            return -value,-gradient
        item=dict(index=index,origin=start["origin"],pilot=start["pilot"],pilot_row=start["pilot_row"],initial_latent=start["z"].tolist())
        try:
            with warnings.catch_warnings(record=True) as seen:
                fit=minimize(objective,start["z"],jac=True,method="L-BFGS-B",
                    options=dict(maxiter=config.optimizer_maxiter,gtol=config.optimizer_gtol,ftol=1e-10,maxls=30))
            point=np.asarray(fit.x,dtype=float)
            value,gradient=target.joint_value_grad(point)
            value=float(np.asarray(value));gradient=np.asarray(gradient,dtype=float)
            precision=-np.asarray(target.joint_hessian(point),dtype=float)
            if precision.shape!=(dimension,dimension) or not np.isfinite(precision).all() or not np.isfinite(value):
                raise FloatingPointError("Nonfinite latent Laplace point/precision")
            precision=(precision+precision.T)/2
            eigen,vectors=np.linalg.eigh(precision)
            clipped=np.clip(eigen,config.precision_floor,config.precision_ceiling)
            covariance=(vectors*(1/clipped))@vectors.T
            # Student-t shape is chosen so its actual covariance equals this
            # positive-clipped Laplace covariance at nu>2.
            shape=covariance*((config.student_df-2)/config.student_df)
            # The covariance eigenvalues are already known exactly from this
            # construction. Avoid the runtime's unstable dense slogdet path.
            logdet=float(-np.log(clipped).sum())
            if not np.isfinite(covariance).all() or not np.isfinite(shape).all() or not np.isfinite(logdet):
                raise FloatingPointError("Nonfinite positive-clipped Laplace covariance")
            # Independent SPD factorization checks the actual constructed
            # covariance without introducing a determinant or inverse.
            cholesky(shape,lower=True,check_finite=True)
            candidate=dict(mean=point,covariance=covariance,shape=shape,
                laplace_logmass=value+.5*(dimension*np.log(2*np.pi)+logdet),optimization_index=index)
            duplicate=False
            for existing in candidates:
                difference=point-existing["mean"]
                average=(covariance+existing["covariance"])/2
                factor=cholesky(average,lower=True,check_finite=True)
                quadratic=float(difference@cho_solve((factor,True),difference,check_finite=True))
                if not np.isfinite(quadratic) or quadratic < -1e-10:
                    raise FloatingPointError("Invalid mode-separation quadratic form")
                distance=float(np.sqrt(max(0,quadratic)))
                if distance<config.mode_mahalanobis_distance:
                    duplicate=True
                    if candidate["laplace_logmass"]>existing["laplace_logmass"]:existing.update(candidate)
                    break
            if not duplicate:candidates.append(candidate)
            item.update(status="finite_laplace_candidate",optimizer_success=bool(fit.success),optimizer_message=str(fit.message),
                iterations=int(fit.nit),joint_value=value,gradient_l2=float(np.linalg.norm(gradient)),
                optimized_latent=point.tolist(),raw_precision_eigen_min=float(eigen.min()),raw_precision_eigen_max=float(eigen.max()),
                clipped_precision_eigen_count=int(np.sum(eigen!=clipped)),duplicate_mode=duplicate,warnings=[str(w.message) for w in seen])
        except Exception as error:
            item.update(status="optimization_or_curvature_failed",error=repr(error))
        item.update(objective_calls=calls,seconds=time.monotonic()-began)
        optimizations.append(item)
    if candidates:
        logmass=np.asarray([c["laplace_logmass"] for c in candidates])
        mode_weights=(1-config.defensive_prior_weight)*np.exp(logmass-logsumexp(logmass))
        prior_weight=config.defensive_prior_weight
    else:
        mode_weights=np.empty(0);prior_weight=1.
    components=[dict(family="normal_prior",weight=float(prior_weight))]
    for weight,candidate in zip(mode_weights,candidates):
        components.append(dict(family="student_t",df=config.student_df,weight=float(weight),mean=candidate["mean"].tolist(),
            shape=candidate["shape"].tolist(),laplace_covariance=candidate["covariance"].tolist(),
            laplace_logmass=float(candidate["laplace_logmass"]),optimization_index=candidate["optimization_index"]))
    return dict(identity=identity,status="proposal_frozen_before_evaluation",frozen=True,dimension=dimension,
        pilots=pilots,optimizations=optimizations,components=components,seconds=time.monotonic()-started,
        fallback_prior_only=not bool(candidates),student_shape_convention="Student-t actual covariance equals clipped Laplace covariance; shape=(nu-2)/nu*covariance",
        optimizer_note="All finite candidate points may propose; optimizer success is retained, not an evidence-validity claim",
        support_note="Exact unbounded Normal prior component supplies support everywhere; pilot draws never enter evidence or posterior samples")


def _draw_proposal(proposal,n,seed):
    dimension=proposal["dimension"]
    u=_uniforms(n,dimension+2,seed)
    normal=ndtri(u[:,1:dimension+1])
    components=proposal["components"]
    bounds=np.cumsum([c["weight"] for c in components]);bounds[-1]=1.
    choices=np.searchsorted(bounds,u[:,0],side="right")
    z=np.empty_like(normal)
    for index,component in enumerate(components):
        mask=choices==index
        if not np.any(mask):continue
        if component["family"]=="normal_prior":z[mask]=normal[mask]
        else:
            factor=np.sqrt(chi2.ppf(u[mask,-1],component["df"])/component["df"])
            chol=cholesky(np.asarray(component["shape"]),lower=True,check_finite=True)
            z[mask]=np.asarray(component["mean"])+(normal[mask]@chol.T)/factor[:,None]
    log_terms=[]
    for component in components:
        if component["weight"]==0:continue
        if component["family"]=="normal_prior":logpdf=_normal_logpdf(z)
        else:
            nu=component["df"];shape=np.asarray(component["shape"])
            chol=cholesky(shape,lower=True,check_finite=True)
            whitened=solve_triangular(chol,(z-np.asarray(component["mean"])).T,lower=True,check_finite=False).T
            logdet=2*np.log(np.diag(chol)).sum()
            logpdf=(gammaln((nu+dimension)/2)-gammaln(nu/2)-.5*(dimension*np.log(nu*np.pi)+logdet)
                -.5*(nu+dimension)*np.log1p(np.sum(whitened**2,axis=1)/nu))
        log_terms.append(np.log(component["weight"])+logpdf)
    logq=logsumexp(np.stack(log_terms),axis=0)
    if not np.isfinite(z).all() or not np.isfinite(logq).all():raise FloatingPointError("Nonfinite proposal draws/density")
    return z,logq,np.bincount(choices,minlength=len(components)).tolist()


def _batch_stats(logw,config):
    total=logsumexp(logw);weights=np.exp(logw-total)
    ess=float(1/np.sum(weights**2));maximum=float(weights.max())
    return dict(draws=len(logw),logB=float(total-np.log(len(logw))),ess=ess,ess_fraction=ess/len(logw),
        maximum_normalized_weight=maximum,
        gates_passed=bool(ess>=config.ess_minimum and ess/len(logw)>=config.ess_fraction_minimum and maximum<config.maximum_weight))


def _systematic_resample(points,weights,n,seed):
    uniform=np.random.default_rng(seed).uniform()/n
    positions=uniform+np.arange(n)/n
    cumulative=np.cumsum(weights);cumulative[-1]=1.
    return points[np.searchsorted(cumulative,positions,side="right")]


def _identity(target,case_name,model_name,config):
    try:target_file=Path(inspect.getfile(type(target))).resolve()
    except (TypeError,OSError):target_file=None
    values=asdict(config);values["evaluation_draws"]=list(values["evaluation_draws"])
    return dict(case_name=str(case_name),model_name=str(model_name),dimension=int(target.dimension),config=values,
        engine_sha256=sha(__file__),protocol_sha256=sha(PROTOCOL) if PROTOCOL.exists() else None,
        target_class=type(target).__module__+"."+type(target).__qualname__,
        target_source_sha256=sha(target_file) if target_file is not None and target_file.is_file() else None,
        target_fingerprint=str(getattr(target,"fingerprint","caller freezes target inputs separately")))


def run_importance(target,case_name,model_name,outdir,*,config=None):
    """Return (compact_record, {domain: posterior_latents}) for one target.

    outdir must be unique to this case/model/hypothesis. A completed run may be
    reused only with exactly matching identity and posterior-file checksum.
    Inconclusive cap statuses are final for that fixed configuration.
    """
    config=Config() if config is None else config
    if int(target.dimension)<1:raise ValueError("Importance target must have explicit latent dimension>=1")
    if config.student_df<=2 or not 0<config.defensive_prior_weight<1:raise ValueError("Invalid defensive mixture")
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    identity=_identity(target,case_name,model_name,config)
    result_path=outdir/"result.json";proposal_path=outdir/"proposal.json";batches_path=outdir/"batches.json"
    if result_path.exists():
        previous=json.loads(result_path.read_text())
        if previous["identity"]!=identity:raise ValueError("Existing run has another identity; preserve it and use a fresh directory")
        samples={domain:np.empty((0,int(target.dimension))) for domain in DOMAINS}
        if previous.get("posterior_file"):
            saved=outdir/previous["posterior_file"]
            if sha(saved)!=previous["posterior_sha256"]:raise ValueError("Saved posterior resample changed")
            with np.load(saved,allow_pickle=False) as arrays:samples={domain:arrays[domain].copy() for domain in DOMAINS}
        return previous,samples
    wall=time.monotonic();stages=[];samples={domain:np.empty((0,int(target.dimension))) for domain in DOMAINS}
    try:
        if proposal_path.exists():
            proposal=json.loads(proposal_path.read_text())
            if proposal["identity"]!=identity:raise ValueError("Frozen proposal identity changed; use a fresh directory")
        else:
            proposal=_pilot_and_proposal(target,case_name,model_name,config,identity)
            _save(proposal_path,proposal)
        proposal_hash=sha(proposal_path)
        final_points=final_logweights=None
        for n in config.evaluation_draws:
            stage=dict(draws_per_batch=n,batches=[],domains={},status="evaluation_running")
            points=[];weights={domain:[] for domain in DOMAINS};maximum_parity=0.
            for index in range(config.evaluation_batches):
                began=time.monotonic();seed=stable_seed(case_name,model_name,f"evaluation_n{n}_batch{index}")
                z,logq,counts=_draw_proposal(proposal,n,seed)
                logprior=_normal_logpdf(z)
                likelihood={domain:_likelihood(target,z,domain,config.likelihood_chunk) for domain in DOMAINS}
                parity=float(np.max(abs(likelihood["fourier"]-likelihood["gaussian"])))
                maximum_parity=max(maximum_parity,parity)
                row=dict(index=index,seed=seed,draws=n,component_counts=counts,max_paired_loglike_difference=parity,
                    domains={},seconds=time.monotonic()-began)
                for domain in DOMAINS:
                    logw=likelihood[domain]+logprior-logq
                    row["domains"][domain]=_batch_stats(logw,config);weights[domain].append(logw)
                points.append(z);stage["batches"].append(row)
                _save(batches_path,dict(identity=identity,proposal_sha256=proposal_hash,status="evaluation_running",stages=stages+[stage]))
            points=np.concatenate(points)
            pooled_weights={}
            for domain in DOMAINS:
                logw=np.concatenate(weights[domain]);normal=np.exp(logw-logsumexp(logw));pooled_weights[domain]=normal
                logbs=np.array([row["domains"][domain]["logB"] for row in stage["batches"]])
                log_range=float(np.ptp(logbs))
                stage["domains"][domain]=dict(logB=float(logsumexp(logw)-np.log(len(logw))),
                    batch_logB_standard_deviation=float(np.std(logbs,ddof=1)),batch_logB_range=log_range,
                    minimum_batch_ess=min(row["domains"][domain]["ess"] for row in stage["batches"]),
                    minimum_batch_ess_fraction=min(row["domains"][domain]["ess_fraction"] for row in stage["batches"]),
                    maximum_batch_weight=max(row["domains"][domain]["maximum_normalized_weight"] for row in stage["batches"]),
                    pooled_ess=float(1/np.sum(normal**2)),pooled_draws=len(logw),
                    weighted_latent_mean=(normal@points).tolist(),
                    gates_passed=bool(log_range<config.batch_logB_range_maximum and all(row["domains"][domain]["gates_passed"] for row in stage["batches"])))
            posterior_l1=float(np.sum(abs(pooled_weights["fourier"]-pooled_weights["gaussian"])))
            logb_difference=abs(stage["domains"]["fourier"]["logB"]-stage["domains"]["gaussian"]["logB"])
            mean_difference=float(np.max(abs(np.asarray(stage["domains"]["fourier"]["weighted_latent_mean"])-np.asarray(stage["domains"]["gaussian"]["weighted_latent_mean"]))))
            parity_passed=bool(maximum_parity<config.paired_loglike_tolerance and logb_difference<config.paired_loglike_tolerance and posterior_l1<config.paired_posterior_l1_tolerance)
            stage["paired_domain_parity"]=dict(max_loglike_and_logweight_difference=maximum_parity,pooled_logB_difference=float(logb_difference),
                normalized_posterior_weight_l1=posterior_l1,weighted_latent_mean_max_absolute_difference=mean_difference,
                target_loglike_tolerance=1e-8,required_loglike_tolerance=config.paired_loglike_tolerance,
                target_tolerance_achieved=maximum_parity<1e-8,requirement_passed=parity_passed)
            stage["status"]="gates_passed" if parity_passed and all(stage["domains"][d]["gates_passed"] for d in DOMAINS) else "gates_failed"
            stages.append(stage);final_points=points;final_logweights=weights
            _save(batches_path,dict(identity=identity,proposal_sha256=proposal_hash,status=stage["status"],stages=stages))
            if stage["status"]=="gates_passed":break
        resample_seed=stable_seed(case_name,model_name,"posterior_systematic_resample")
        for domain in DOMAINS:
            logw=np.concatenate(final_logweights[domain]);normal=np.exp(logw-logsumexp(logw))
            samples[domain]=_systematic_resample(final_points,normal,config.posterior_resample_count,resample_seed)
        posterior_file="posterior_latents.npz"
        np.savez_compressed(outdir/posterior_file,**samples)
        status=("inconclusive_proposal_failure" if proposal["fallback_prior_only"] else
            "importance_gates_passed" if stages[-1]["status"]=="gates_passed" else "inconclusive_at_fixed_draw_cap")
        record=dict(identity=identity,status=status,importance_gates_passed=status=="importance_gates_passed",
            independent_evidence_reference_validated=False,proposal_sha256=proposal_hash,proposal_seconds=proposal["seconds"],
            proposal_fallback_prior_only=proposal["fallback_prior_only"],
            proposal_optimization_failure_count=sum(o["status"]!="finite_laplace_candidate" for o in proposal["optimizations"]),
            proposal_optimizer_warning_count=sum(len(o.get("warnings",[])) for o in proposal["optimizations"]),
            proposal_component_count=len(proposal["components"]),final_draws_per_batch=stages[-1]["draws_per_batch"],
            total_fresh_evaluation_draws=sum(s["draws_per_batch"]*config.evaluation_batches for s in stages),
            evaluated_stages=stages,domains=stages[-1]["domains"],paired_domain_parity=stages[-1]["paired_domain_parity"],
            posterior_file=posterior_file,posterior_sha256=sha(outdir/posterior_file),posterior_resample_count=config.posterior_resample_count,
            posterior_resample_seed=resample_seed,posterior_resample_domain_max_difference=float(np.max(abs(samples["fourier"]-samples["gaussian"]))),
            seconds=time.monotonic()-wall,meaning="logB is the normalized latent-prior integral of the amplitude-marginal noise-relative likelihood",
            numerical_scope="Paired-domain agreement checks coordinates; importance gates do not establish absolute evidence accuracy or real-noise model adequacy",
            batch_scatter_convention="Maximum minus minimum of four independent scrambled-batch logB values; strict range<0.1nat is used rather than only standard deviation",
            weight_ess_note="Weight ESS is a concentration diagnostic for scrambled Sobol draws, not an independent-posterior-sample count")
        _save(result_path,record)
        return record,samples
    except Exception as error:
        record=dict(identity=identity,status="importance_failed",importance_gates_passed=False,
            error=repr(error),evaluated_stages=stages,seconds=time.monotonic()-wall,
            independent_evidence_reference_validated=False)
        _save(result_path,record)
        return record,samples


class GaussianAmplitudeSmokeTarget:
    """Whitened linear latent+amplitude likelihood with a known full integral."""
    dimension=4
    fingerprint="Gaussian latent/amplitude smoke seed2026101217/v1"

    def __init__(self):
        rng=np.random.default_rng(2026101217)
        basis=rng.normal(size=(7,4))*.8
        amplitude=rng.normal(size=7)*.35
        mean=rng.normal(size=7)*.2
        data=rng.normal(size=7)+basis@np.array([.3,-.8,.5,1.1])+amplitude*.7+mean
        rotation=np.linalg.qr(rng.normal(size=(7,7)))[0]
        self.coefficients={}
        for domain,q in (("fourier",np.eye(7)),("gaussian",rotation)):
            b,g,m,d=q@basis,q@amplitude,q@mean,q@data
            covariance=np.eye(7)+np.outer(g,g);inverse=np.linalg.inv(covariance)
            residual=d-m
            self.coefficients[domain]=dict(a=b.T@inverse@b,b=b.T@inverse@residual,
                c=float(-.5*np.linalg.slogdet(covariance)[1]-.5*residual@inverse@residual+.5*d@d))
        complete=np.eye(7)+basis@basis.T+np.outer(amplitude,amplitude)
        self.exact_logB=float(-.5*np.linalg.slogdet(complete)[1]-.5*(data-mean)@np.linalg.solve(complete,data-mean)+.5*data@data)
        c=self.coefficients["fourier"];precision=np.eye(4)+c["a"]
        self.exact_mean=np.linalg.solve(precision,c["b"])

    def loglike(self,z_batch,domain="fourier"):
        z=np.asarray(z_batch);c=self.coefficients[domain]
        return c["c"]+z@c["b"]-.5*np.sum((z@c["a"])*z,axis=1)

    def joint_value_grad(self,z):
        z=np.asarray(z);c=self.coefficients["fourier"]
        value=float(self.loglike(z[None,:])[0]+_normal_logpdf(z[None,:])[0])
        return value,c["b"]-(c["a"]+np.eye(self.dimension))@z

    def joint_hessian(self,z):
        return -self.coefficients["fourier"]["a"]-np.eye(self.dimension)


def run_gaussian_smoke(outdir=None):
    if outdir is None:outdir=Path(__file__).resolve().parents[2]/"out_wgd_inference_20261012/importance_smoke"
    target=GaussianAmplitudeSmokeTarget()
    record,samples=run_importance(target,"synthetic_gaussian_latent_amplitude","fixed_linear_reference",outdir)
    errors={domain:abs(record["domains"][domain]["logB"]-target.exact_logB) for domain in DOMAINS} if "domains" in record else {}
    mean_errors={domain:float(np.max(abs(np.asarray(record["domains"][domain]["weighted_latent_mean"])-target.exact_mean))) for domain in DOMAINS} if "domains" in record else {}
    smoke=dict(status="passed" if record["importance_gates_passed"] and errors and max(errors.values())<.02 and max(mean_errors.values())<.03 else "failed",
        exact_logB=target.exact_logB,absolute_logB_errors=errors,weighted_posterior_mean_errors=mean_errors,
        exact_posterior_mean=target.exact_mean.tolist(),importance_status=record["status"],
        result_sha256=sha(Path(outdir)/"result.json"),engine_sha256=sha(__file__),
        target="Normalized N(0,I) latents and N(0,1) nuisance amplitude; amplitude integrated analytically, all latents integrated by IS; exact full Gaussian integral independent of proposal")
    _save(Path(outdir)/"smoke_check.json",smoke)
    return smoke


if __name__=="__main__":
    print(json.dumps(run_gaussian_smoke(),indent=2))
