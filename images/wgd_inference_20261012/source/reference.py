"""Predetermined, independent nested references for the exact main target.

No target, model, case, noise or physical-amplitude prior changes are made.
The nuisance amplitudes remain analytically marginalized by targets.Target.
Both base repeats are retained. Refinement is predeclared by reference
uncertainty/repeat disagreement; no favorable repeat or model is selected.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
import warnings

import dynesty
import jax
import numpy as np
from scipy.special import logsumexp, ndtri

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
OUT=REPO/"out_wgd_inference_20261012"
sys.path.insert(0,str(HERE))
from model_adapters import load_models
from run import make_target, target_specs

REFERENCES=tuple(("H1_1258965492__"+kind,model) for kind in ("noise","signal8","blip")
    for model in ("vae_d4_seed0","pca_gaussian_d8")) + (
    ("H1_1258965492__signal8","pca_gaussian_d32"),
    ("H1_1258965492__blip","grouped_o3a_pca8__H1"))
STAGES={"base":dict(nlive=1500,maxcall=250000),"refinement":dict(nlive=4000,maxcall=500000)}
DLOGZ=.02


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def seed(*parts):
    encoded=json.dumps(list(parts),ensure_ascii=False,separators=(",",":")).encode()
    return int.from_bytes(hashlib.sha256(encoded).digest()[:4],"big")


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+".tmp")
    temporary.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+"\n")
    os.replace(temporary,path)


def prior_transform(unit):
    """Exact Normal quantile map except measure-zero numerical endpoints."""
    unit=np.asarray(unit)
    if np.any(unit<0) or np.any(unit>1):raise ValueError("Prior unit coordinate outside [0,1]")
    unit=np.where(unit==0,np.nextafter(0.,1.),unit)
    unit=np.where(unit==1,np.nextafter(1.,0.),unit)
    return ndtri(unit)


def _identity(case,label,target,stage,repeat):
    paths=[HERE/name for name in ("reference.py","run.py","targets.py","model_adapters.py","geometry.py","PROTOCOL.md")]
    return dict(case=case["name"],model=label,role=target.role,dimension=target.dimension,
        target_fingerprint=target.fingerprint,target_metadata=target.metadata(),stage=stage,repeat=repeat,
        nlive=STAGES[stage]["nlive"],maxcall=STAGES[stage]["maxcall"],dlogz=DLOGZ,
        bound="multi",sample="rwalk",walks=25,seed=seed(case["name"],label,"independent_nested",stage,repeat),
        prior="Same exact normalized N(0,I) latent prior; only measure-zero unit endpoints receive nextafter guards",
        nuisance_amplitudes="Same analytically integrated normalized signed physical Gaussian amplitudes as main target",
        domain="fourier",source_sha256={p.name:sha(p) for p in paths},
        input_sha256={name:sha(OUT/name) for name in ("cases.json","prepared.npz","input_inventory.json")},
        versions={p:importlib.metadata.version(p) for p in ("dynesty","jax","jaxlib","numpy","scipy")})


def _preflight(target,case,label):
    rng=np.random.default_rng(seed(case["name"],label,"scalar_main_target_parity"))
    z=rng.normal(size=(64,target.dimension))
    main=target.loglike(z,domain="fourier")
    scalar=np.asarray([target.scalar_loglike(v,domain="fourier") for v in z])
    error=float(np.max(abs(main-scalar)))
    if not np.isfinite(main).all() or not np.isfinite(scalar).all() or error>=.01:
        raise ValueError("Scalar nested/main-target likelihood parity failed: "+str(error))
    return dict(draws=64,seed=seed(case["name"],label,"scalar_main_target_parity"),
        maximum_loglike_error=error,target_tolerance=1e-8,required_tolerance=.01,
        target_tolerance_achieved=error<1e-8,requirement_passed=True,
        note="Scalar and batched Flax execution may round differently; same model/covariance/prior and target fingerprint are retained")


def _resample(points,weights,count,random_seed):
    positions=(np.arange(count)+np.random.default_rng(random_seed).uniform())/count
    cumulative=np.cumsum(weights);cumulative[-1]=1.
    return points[np.searchsorted(cumulative,positions,side="right")]


def run_repeat(case,label,target,stage,repeat,preflight):
    identity=_identity(case,label,target,stage,repeat)
    directory=OUT/"references"/case["name"]/label
    path=directory/(stage+f"_r{repeat}.json")
    if path.exists():
        previous=json.loads(path.read_text())
        if previous["identity"]!=identity:raise ValueError("Existing reference identity changed; preserve it and use a fresh directory")
        if previous.get("posterior_file") and sha(directory/previous["posterior_file"])!=previous["posterior_sha256"]:
            raise ValueError("Nested posterior resample changed")
        return previous
    began=time.perf_counter()
    write(directory/(stage+f"_r{repeat}.running.json"),dict(identity=identity,status="nested_reference_running"))
    print("REFERENCE_START",case["name"],label,stage,repeat,identity["nlive"],flush=True)
    try:
        target.scalar_loglike(np.zeros(target.dimension),domain="fourier")
        with warnings.catch_warnings(record=True) as seen:
            sampler=dynesty.NestedSampler(lambda z:target.scalar_loglike(z,domain="fourier"),prior_transform,target.dimension,
                nlive=identity["nlive"],bound="multi",sample="rwalk",walks=25,rstate=np.random.default_rng(identity["seed"]))
            sampler.run_nested(dlogz=DLOGZ,maxcall=identity["maxcall"],print_progress=False)
        result=sampler.results
        logB=float(result.logz[-1]);error=float(result.logzerr[-1])
        result_calls=int(np.sum(result.ncall));sampler_calls=int(getattr(sampler,"ncall",result_calls))
        warning_text=[str(w.message) for w in seen]
        cap_warning=any("maxcall" in w.lower() or "maxiter" in w.lower() or "stopped short" in w.lower() for w in warning_text)
        budget_limited=bool(cap_warning or max(result_calls,sampler_calls)>=identity["maxcall"])
        if not np.isfinite(logB) or not np.isfinite(error):raise FloatingPointError("Nonfinite nested evidence/error")
        logweights=np.asarray(result.logwt,dtype=float)
        normalized=np.exp(logweights-logsumexp(logweights))
        samples=np.asarray(result.samples,dtype=float)
        if not np.isfinite(samples).all() or not np.isfinite(normalized).all():raise FloatingPointError("Nonfinite nested posterior")
        resample_seed=seed(case["name"],label,"nested_latent_resample",stage,repeat)
        posterior=_resample(samples,normalized,4096,resample_seed)
        posterior_name=stage+f"_r{repeat}_latents.npz"
        directory.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(directory/posterior_name,latents=posterior)
        record=dict(identity=identity,status="nested_reference_complete",same_target=True,scalar_main_target_parity=preflight,
            logB=logB,logz_error=error,information=float(result.information[-1]),
            calls_from_results=result_calls,calls_from_sampler=sampler_calls,iterations=int(result.niter),
            budget_limited=budget_limited,warnings=warning_text,
            reference_precision_gate=bool(error<.05 and not budget_limited),
            weighted_latent_mean=(normalized@samples).tolist(),posterior_weight_ess=float(1/np.sum(normalized**2)),
            posterior_file=posterior_name,posterior_sha256=sha(directory/posterior_name),posterior_resample_count=4096,
            posterior_resample_seed=resample_seed,seconds=time.perf_counter()-began,
            independently_samples_latent_prior=True,
            evidence_meaning="Noise-relative amplitude-marginal log B(model/noise), identical to main target; not absolute signal lnZ",
            limitations="Nested-sampler internal errors are not proof of mode coverage; repeat stability, caps and IS disagreement are retained")
    except Exception as exc:
        record=dict(identity=identity,status="nested_reference_failed",same_target=True,
            scalar_main_target_parity=preflight,error=repr(exc),reference_precision_gate=False,seconds=time.perf_counter()-began)
    write(path,record)
    write(directory/(stage+f"_r{repeat}.running.json"),dict(identity=identity,status=record["status"]))
    print("REFERENCE_DONE",case["name"],label,stage,repeat,record["status"],record.get("logB"),record.get("logz_error"),round(record["seconds"],2),flush=True)
    return record


def pair_summary(records):
    valid=all(r["status"]=="nested_reference_complete" for r in records)
    if not valid:return dict(status="incomplete_or_failed_reference_pair",reference_gate_passed=False,refinement_required=False)
    logbs=np.asarray([r["logB"] for r in records])
    errors=np.asarray([r["logz_error"] for r in records])
    difference=float(np.ptp(logbs))
    return dict(status="reference_pair_complete",logB=float(logsumexp(logbs)-np.log(len(logbs))),
        repeat_logB_difference=difference,maximum_individual_error=float(errors.max()),
        individual_precision_gate=bool(np.all(errors<.05)),repeat_gate=difference<.1,
        no_run_hit_call_cap=not any(r["budget_limited"] for r in records),
        reference_gate_passed=bool(np.all(errors<.05) and difference<.1 and not any(r["budget_limited"] for r in records)),
        refinement_required=bool(np.any(errors>=.05) or difference>=.1),
        aggregation="Arithmetic mean of the two evidence estimates, logsumexp(logB)-log2; neither repeat is selected")


def compare_is(case_name,label,pair,reference_fingerprint):
    path=OUT/"inference"/case_name/label/"result.json"
    if not path.exists():return dict(status="IS_result_pending",agreement_gate_passed=False)
    result=json.loads(path.read_text())
    fingerprint=result["identity"].get("target_fingerprint")
    if fingerprint!=reference_fingerprint:
        return dict(status="IS_reference_target_fingerprint_mismatch",agreement_gate_passed=False,
            is_fingerprint=fingerprint,reference_fingerprint=reference_fingerprint,is_result_sha256=sha(path))
    if "domains" not in result or "logB" not in pair:
        return dict(status="IS_or_reference_failed",agreement_gate_passed=False,is_result_sha256=sha(path))
    is_logB=float(result["domains"]["fourier"]["logB"])
    disagreement=abs(is_logB-pair["logB"])
    return dict(status="comparison_available",is_logB=is_logB,reference_logB=pair["logB"],absolute_logB_disagreement=disagreement,
        is_importance_gates_passed=result.get("importance_gates_passed",False),reference_gate_passed=pair["reference_gate_passed"],
        agreement_gate_passed=bool(disagreement<.1 and result.get("importance_gates_passed",False) and pair["reference_gate_passed"]),
        required_agreement=.1,is_result_sha256=sha(path),
        is_status=result["status"],is_engine_sha256=result["identity"]["engine_sha256"])


def run_references(index=None):
    input_record=json.loads((OUT/"cases.json").read_text())
    if sha(OUT/"prepared.npz")!=input_record["prepared_sha256"]:raise ValueError("Prepared reference data changed")
    if sha(OUT/"input_inventory.json")!=input_record["inventory_sha256"]:raise ValueError("Input inventory changed")
    cases={c["name"]:c for c in input_record["cases"]}
    models=list(load_models().values())
    selection=REFERENCES if index is None else (REFERENCES[index],)
    plan=dict(scope="Eight predetermined representative targets; no outcome-based target selection",references=[list(r) for r in REFERENCES],
        repeats=[0,1],stages=STAGES,dlogz=DLOGZ,
        refinement="Both4000-live/500000-call fresh repeats only if either base error>=.05 or base repeat logB difference>=.1; base remains archived",
        reference_code_sha256=sha(__file__),protocol_sha256=sha(HERE/"PROTOCOL.md"),
        main_input_hashes={n:sha(OUT/n) for n in ("cases.json","prepared.npz","input_inventory.json")})
    plan_path=OUT/"references/plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text())!=plan:raise ValueError("Predetermined reference plan changed")
    write(plan_path,plan)
    with np.load(OUT/"prepared.npz",allow_pickle=False) as arrays:
        for case_name,label in selection:
            case=cases[case_name]
            spec=next((s for s in target_specs(case,models) if s[0]==label),None)
            if spec is None:raise ValueError("Predetermined target unavailable: "+label)
            _,role,host,selected=spec
            target=make_target(case,selected,arrays,role,host)
            preflight=_preflight(target,case,label)
            base=[run_repeat(case,label,target,"base",repeat,preflight) for repeat in (0,1)]
            base_summary=pair_summary(base)
            refined=[];selected_summary=base_summary;stage="base"
            if base_summary["refinement_required"]:
                refined=[run_repeat(case,label,target,"refinement",repeat,preflight) for repeat in (0,1)]
                selected_summary=pair_summary(refined);stage="refinement"
            summary=dict(case=case_name,model=label,target_fingerprint=target.fingerprint,
                scalar_main_target_parity=preflight,base=base_summary,refinement=pair_summary(refined) if refined else None,
                selected_stage=stage,selected_reference=selected_summary,
                is_comparison=compare_is(case_name,label,selected_summary,target.fingerprint),
                reference_code_sha256=sha(__file__),protocol_sha256=sha(HERE/"PROTOCOL.md"))
            write(OUT/"references"/case_name/label/"summary.json",summary)
            del target
            jax.clear_caches()
    refresh_comparisons()


def refresh_comparisons():
    rows=[]
    for case_name,label in REFERENCES:
        path=OUT/"references"/case_name/label/"summary.json"
        if not path.exists():
            rows.append(dict(case=case_name,model=label,status="reference_pending"));continue
        record=json.loads(path.read_text())
        record["is_comparison"]=compare_is(case_name,label,record["selected_reference"],record["target_fingerprint"])
        write(path,record)
        rows.append(record)
    write(OUT/"references/summary.json",dict(reference_count=8,records=rows,
        no_favorable_target_or_repeat_selection=True,reference_code_sha256=sha(__file__)))
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index",type=int,choices=range(len(REFERENCES)))
    parser.add_argument("--refresh-only",action="store_true")
    args=parser.parse_args()
    if args.refresh_only:refresh_comparisons()
    else:run_references(args.index)
