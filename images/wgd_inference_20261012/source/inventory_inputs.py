"""Read-only inventory of existing inference inputs; no scores or selection.

Run in the existing LVK UV runtime. Only this study's inventory files are
written. The sealed waveform/evaluation strain pools are never opened.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import re

import h5py
import numpy as np
from starccato_jax.data import TrainValData

REPO = Path(__file__).resolve().parents[2]
WORKSPACE = REPO.parent
FROZEN = REPO / "out_faithful_pca_vae"
OUT = REPO / "out_wgd_inference_20261012"
FS = 4096


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def artifact(path):
    path = Path(path).resolve()
    return dict(path=str(path),sha256=sha(path),bytes=path.stat().st_size)


def checked(path, expected):
    record = artifact(path)
    if record["sha256"] != expected:
        raise ValueError("Artifact differs from its frozen hash: "+str(path))
    return record


def eos(name):
    return re.sub(r"^A[^_]+_", "",str(name)).split("_ecapture_")[0]


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    manifest = load(FROZEN/"manifest.json")
    manifest_hash = sha(FROZEN/"manifest.json")
    source = {}
    source_arrays = {}
    for role in ("train","checkpoint_validation","evidence_validation"):
        path=FROZEN/f"waveforms_{role}.npz"
        record=checked(path,manifest["artifacts"][path.name])
        with np.load(path,allow_pickle=False) as arrays:
            x=np.asarray(arrays["x"]);t=np.asarray(arrays["time"]);names=arrays["names"].copy()
            original_rows=arrays["source_rows"].copy()
        source_arrays[role]=(x,t,names,original_rows)
        source[role]=dict(**record,shape=list(x.shape),eos=sorted({eos(n) for n in names}),
            time_start=float(t[0]),time_end=float(t[-1]),sample_spacing=float(np.median(np.diff(t))))
    for a,b in (("train","checkpoint_validation"),("train","evidence_validation"),("checkpoint_validation","evidence_validation")):
        if set(source_arrays[a][2])&set(source_arrays[b][2]) or set(source[a]["eos"])&set(source[b]["eos"]):
            raise ValueError("Frozen source-group overlap")
    train=source_arrays["train"][0]
    mean=train.mean(axis=0)
    _,singular,vt=np.linalg.svd(train-mean,full_matrices=False)
    signs=np.sign(vt[np.arange(len(vt)),np.argmax(np.abs(vt),axis=1)])
    directions=vt.T*signs[None,:]
    signal_models=[]
    for rank in (4,8,16,32):
        for family in ("pca_gaussian","pca_smee"):
            path=FROZEN/"models"/f"{family}_d{rank}.npz"
            metadata=load(path.with_suffix(".json"))
            item=checked(path,metadata["artifact_sha256"])
            if metadata["train_sha256"]!=source["train"]["sha256"] or metadata["manifest_sha256"]!=manifest_hash:
                raise ValueError("PCA training provenance mismatch")
            with np.load(path,allow_pickle=False) as arrays:
                basis=np.asarray(arrays["basis"]); saved_mean=np.asarray(arrays["mean"])
                prior=str(arrays["prior"])
            # Recompute only the training comparator, never heldout scores.
            error=None
            if family=="pca_gaussian":
                expected=directions[:,:rank]*(singular[:rank]/np.sqrt(len(train)-1))
                error=float(max(np.max(abs(basis-expected)),np.max(abs(saved_mean-mean))))
                if error>1e-10:raise ValueError("Training-only Gaussian PCA does not replay")
            signal_models.append(dict(**item,name=f"{family}_d{rank}",family=family,dimension=rank,
                grid_role="407-sample frozen source grid",prior=prior,metadata=artifact(path.with_suffix(".json")),
                train_sha256=metadata["train_sha256"],training_basis_replay_max_error=error,
                gaussian_prior_definition="mean + basis @ z; z ~ N(0,I), basis uses sample covariance ddof1" if family=="pca_gaussian" else None,
                bounded_prior_definition="Uncentered training SVD; independent uniform coefficients on training min/max with 10% range padding" if family=="pca_smee" else None))
    for rank in (4,8):
        decision=load(FROZEN/f"extension_d{rank}.json")
        if decision["extend_all_seeds"]:raise ValueError("Expected frozen 8000-update models")
        for seed in (0,1,2):
            fit_path=FROZEN/"models"/f"vae_d{rank}_seed{seed}"/"fit_8000.json"
            fit=load(fit_path)
            checked(fit_path,decision["initial_fit_sha256"][str(fit_path.relative_to(FROZEN))])
            if fit["manifest_sha256"]!=manifest_hash or fit["smoke"] or fit["updates"]!=8000:
                raise ValueError("Invalid frozen signal VAE")
            item=checked(FROZEN/fit["best_params"],fit["artifact_sha256"])
            signal_models.append(dict(**item,name=f"vae_d{rank}_seed{seed}",family="vae",dimension=rank,seed=seed,
                fit=artifact(fit_path),selected_update=fit["best_step"],training_updates=fit["updates"],
                grid_role="407-sample frozen source grid",prior="Explicit normalized N(0,I) latent prior, unvalidated waveform-prior coverage",
                implementation_sha256=fit["implementation_sha256"],training_objective="Capacity penalty, not a new beta0/1 or direct-WDM trained fit",
                generator="faithful_pilot.train.load_vae; model.apply({'params':params},z[None],method=model.generate)[0]",
                normalizes_decoder_output=True))
    blip_root=WORKSPACE/"blip_train_grouped"
    selection=load(blip_root/"selection.json")
    grouped_data=blip_root/"blip_o3a_grouped.npz"
    checked(grouped_data,load(blip_root/"training_plan.json")["source_sha256"])
    # Reuse exactly the original grouped training loader's normalization and
    # float32 conversion; raw file arrays are not the fitted model inputs.
    blip_train=np.asarray(TrainValData.load(source=str(grouped_data)).train,dtype=float)
    blip_mean=blip_train.mean(axis=0)
    _,blip_singular,blip_vt=np.linalg.svd(blip_train-blip_mean,full_matrices=False)
    split=selection["split"]
    if set(split["train_event_ids"])&set(split["validation_event_ids"]):raise ValueError("Glitch train/validation event overlap")
    blip_event_ids=set(split["train_event_ids"])|set(split["validation_event_ids"])
    glitch_models=[]
    for row in selection["pca"]:
        if row["rank"]!=8:continue
        item=checked(row["path"],row["sha256"])
        with np.load(row["path"],allow_pickle=False) as arrays:
            expected=blip_vt[:8].T*(blip_singular[:8]/np.sqrt(len(blip_train)-1))
            difference=float(max(np.max(abs(arrays["mean"]-blip_mean)),np.max(abs(arrays["basis"]-expected))))
        if difference>1e-10:raise ValueError("Grouped glitch PCA training basis does not replay")
        glitch_models.append(dict(**item,name="grouped_o3a_pca8",family="pca_gaussian",dimension=8,samples=512,
            prior="N(0,I) coefficients; training-only empirical covariance ddof1 after original TrainValData loader normalization",normalizes_decoder_output=False,
            training_basis_replay_max_error=difference))
    selected=selection["selected_vae"]
    grouped_vae=Path(selected["model_dir"])/"model.h5"
    checked(grouped_vae,selected["model_sha256"])
    for path,name in ((grouped_vae,"grouped_o3a_vae5"),
        (WORKSPACE/"starccato_jax/src/starccato_jax/data/default_weights/blip_o3_pca8/model.h5","shipped_o3a_vae5")):
        with h5py.File(path,"r") as handle:
            cfg=json.loads(handle["config"][()].decode())
            md=json.loads(handle["artifact_metadata"][()].decode())
        glitch_models.append(dict(**artifact(path),name=name,family="vae",dimension=cfg["latent_dim"],samples=cfg["data_dim"],
            seed=md["training"]["training_seed"],prior="Explicit normalized N(0,I) latent prior, unvalidated waveform-prior coverage",
            normalizes_decoder_output=cfg["normalize_decoder_output"],explicit_generator="StarccatoVAE(model_dir=<explicit local parent directory>); do not invoke default downloader",
            grouped_split_provenance="split_provenance" in md["training_data"],
            same_as_grouped_selected=sha(path)==selected["model_sha256"]))
    plan_path=REPO/"out_compressed_bank_20261010/plan.json"
    plan=load(plan_path)
    episodes=[]
    for host in ("H1","L1"):
        assignment=next(a for a in plan["assignments"] if a["cohort"]=="calibration" and a["episode"]["event"]["host"]==host)
        episode=assignment["episode"];event=episode["event"]
        if event["split"]!="calibration":raise ValueError("Reserved evaluation episode")
        archive=WORKSPACE/episode["path"]
        checked(archive,episode["sha256"])
        index=assignment["waveform"]["row"]
        _,source_time,names,original_rows=source_arrays["evidence_validation"]
        if str(names[index])!=assignment["waveform"]["name"]:raise ValueError("Source index/name mismatch")
        donors=[]
        with np.load(archive,allow_pickle=False) as arrays:
            for category in ("noise","glitch"):
                for detector in ("H1","L1"):
                    prefix=category+"_"+detector
                    src=episode["sources"][prefix]
                    identity=detector+":"+str(int(src["source_gps"]))
                    if identity in blip_event_ids:raise ValueError("Donor has grouped glitch training exposure")
                    donor=dict(category=category,detector=detector,source_gps=float(arrays[prefix+"_gps"]),
                        t0=float(arrays[prefix+"_t0"]),lag_from_virtual_gps=src["lag"],
                        full_strain_shape=list(arrays[prefix+"_full"].shape),psd_shape=list(arrays[prefix+"_psd"].shape),
                        full_strain_key=prefix+"_full",psd_key=prefix+"_psd",frame_gps=src["frame_gps"],
                        original_sample_range=src["sample_range"],dq_values=src["dq_values"],
                        injection_flag_values=src["injection_flag_values"],grouped_glitch_event_overlap=False)
                    donors.append(donor)
        episodes.append(dict(**artifact(archive),id=event["id"],host=host,split=event["split"],
            source_block=event["block"],virtual_gps=event["gps"],catalog_snr=event["catalog_snr"],
            waveform=dict(**assignment["waveform"],packed_row=index,original_source_row=int(original_rows[index]),
                frozen_file_role="evidence_validation"),sky=assignment["sky"],weak_partner=assignment["weak_partner"],donors=donors,
            no_grouped_glitch_train_or_validation_overlap=True))
    # Exactly the first historical host assignment; no strain, fit, mismatch
    # or detection outcome affects membership. Cases are a recommendation,
    # pending the parent's frozen protocol and actual geometry checks.
    proposed=[]
    for e in episodes:
        for category,snr in (("noise",0),("glitch",0),("signal",4),("signal",8),("signal",16),("signal_plus_glitch",8)):
            proposed.append(dict(id=f"{e['id']}_{category}_snr{snr}",episode=e["id"],host=e["host"],
                role="calibration development",category=category,nominal_network_injected_snr=snr,
                waveform_name=e["waveform"]["name"] if snr else None,packed_waveform_row=e["waveform"]["packed_row"] if snr else None,
                noise_category="glitch" if category in ("glitch","signal_plus_glitch") else "noise",
                geometry_role="weak partner" if e["weak_partner"] else "balanced-labelled inherited geometry",
                arrival=e["sky"]["arrival"] if snr else None,
                preserve_saved_real_strain_amplitude=True,display_normalization_forbidden=True))
    runtime={}
    for package in ("jax","jaxlib","flax","numpyro","dynesty","jaxns","optax","numpy","scipy","h5py"):
        spec=importlib.util.find_spec(package)
        runtime[package]=dict(version=importlib.metadata.version(package),path=spec.origin if spec else None)
    # Historical DEVELOPMENT cost metadata only, with no evidence values.
    cost=[]
    for path in sorted((FROZEN/"development_evidence").glob("*.json")):
        if ".running." in path.name:continue
        record=load(path);identity=record.get("identity",{})
        if "seconds" not in record:continue
        cost.append(dict(file=artifact(path),family=identity.get("family"),dimension=identity.get("dimension"),
            nlive=identity.get("nlive"),seconds=record["seconds"]))
    budget={}
    for family in ("pca_gaussian","pca_smee","vae"):
        seconds=[r["seconds"] for r in cost if r["family"]==family]
        if seconds:budget[family]=dict(n=len(seconds),minimum=min(seconds),median=float(np.median(seconds)),maximum=max(seconds),
            caveat="Historical compressed DEVELOPMENT targets; new covariance, nuisance dimension and sampler change cost. This is not a run-time guarantee.")
    inventory=dict(status="Read-only input inventory and proposed cases; no inference results or outcome-based selection",
        no_sealed_waveforms_opened=True,no_evaluation_strain_opened=True,no_downloads=True,no_training=True,
        waveform_sources=source,signal_models=signal_models,glitch_models=glitch_models,
        glitch_training=dict(selection=artifact(blip_root/"selection.json"),dataset=artifact(grouped_data),
            train_shapes=[194,512],validation_shapes=[50,512],unique_train_events=len(split["train_event_ids"]),
            unique_validation_events=len(split["validation_event_ids"]),grouping=split["grouping"],
            event_gps_range=[min(int(i.split(":")[1]) for i in blip_event_ids),max(int(i.split(":")[1]) for i in blip_event_ids)],
            preprocessing=split["preprocessing"],train_fitted_scale=split["train_fitted_scale"]),
        template_support=dict(sample_rate=FS,signal_samples=407,signal_grid=[source["train"]["time_start"],source["train"]["time_end"]],
            glitch_samples=512,glitch_declared_application_grid=[-256/FS,255/FS],glitch_grid_basis="512-sample peak-centered core; build_blip_training_set.py t_ms=(arange(512)-256)/4096",
            minimum_supported_frame_note="A 0.5 s / N2048 frame contains all native template samples and ±0.01 s timing plus inter-site delays; no existing model samples should be cropped. Fourier delay operations remain periodic on the chosen frame and must be declared.",
            source_grid_fractional_offset_required=True),
        episodes=episodes,proposed_cases=proposed,case_selection="First calibration host H1 and L1 in the existing compressed-bank plan; inherited paired waveform/sky; 6 fixed categories each. Geometry roles require independent response validation before freezing.",
        runtime=runtime,recommended_runtime="uv run --no-sync --project starccato_lvk with PYTHONDONTWRITEBYTECODE=1; PYTHONPATH=/Users/avi/Documents/projects/wdm/wdm_transform/src for updated Gaussian package; no package install",
        runtime_other_projects=dict(starccato_jax="JAX 0.10.2 / Flax 0.12.7; NumPyro/Dynesty/WDM absent",wdm_psd="JAX 0.10.1 / WDM 0.5.0 / NumPyro 0.21.0; Flax/Dynesty absent"),
        measured_decoder_smoke=dict(model="vae_d4_seed0",batch=256,samples=407,warm_median_seconds=.00012254100874997675,
            finite=True,implementation_hash_current_equals_fit=True,integrated_flax_numpyro_dynesty_updated_wdm_imports_passed=True),
        historical_development_cost_summary=budget,historical_development_cost_records=cost,
        compute_recommendation="Start 2 cases × 6 signal models (seed0 VAE4/8 + PCA4/8/16/32) × 2 coordinates × 2 repeats = 48 sampling runs; retain all remaining VAE seeds as frozen secondary controls. A 12-case / all 6 VAE + 4 PCA × 2 coordinate × 2 repeat matrix is 480 runs, before glitch/joint hypotheses; allow hours and freeze a per-run cap. Analytic Gaussian-PCA coefficient marginalization is the practical cost/reference control.",
        limitations=["This inventory proposes membership and records existing provenance; the parent must freeze likelihood, priors, frame, conditioning and resource limits before scoring.","Real detector strain/PSD remain in physical units; do not replace inference data with the normalized visualization arrays.","Partner/source donors can differ by 128/256 s; source-GPS and virtual-GPS metadata must stay separate. Two-detector injections use declared synthetic geometry, not simultaneous observed transients.","Some donor full intervals contain DQ values 31 as well as 127; retained and reported, not silently cut after outcomes.","Gaussian-window full supported covariance and volume correction must use the same measured-data support as Fourier. Diagonal cells are a separate approximate experiment.","Signed latent priors and amplitude priors must be matched across representations; decoder normalization/PCA coefficient scales do not automatically imply a common h_rss prior.","The grouped glitch training loader standardizes each raw row to zero mean/unit variance; the recorded dataset amplitude scale is not the generated model's physical strain scale.","Both proposed waveform examples use heldout HSIUF EOS; this 12-case list does not cover both available development EOS or the full rotation/source population.","Bounded uncentered PCA is a SMEE-style proxy, not a reproduction of a published full SMEE classification study.","All selected archives and development waveforms have historical exposure; this is a development experiment, not independent final evaluation."],
        provenance=dict(script=artifact(__file__),frozen_manifest=artifact(FROZEN/"manifest.json"),compressed_plan=artifact(plan_path),
            source_helpers={p.name:artifact(p) for p in (REPO/"studies/faithful_pilot/train.py",REPO/"studies/faithful_pilot/models.py",REPO/"studies/build_blip_training_set.py",REPO/"studies/train_grouped_blip.py")}))
    (OUT/"input_inventory.json").write_text(json.dumps(inventory,indent=2,allow_nan=False)+"\n")
    lines=["# Existing inputs for Gaussian-window inference", "", "- Read-only inventory; no fitting, scoring, downloads, evaluation strain or sealed final waveform access.",
        "- **Runtime:** existing LVK UV environment has Flax, NumPyro, Dynesty, JAXNS and JAX. Import updated WDM source with `PYTHONPATH`; disable bytecode writes. No install needed.",
        "- **Source splits:** 1065 training / 177 checkpoint / 194 development waveforms; source names and EOS disjoint. All source templates have 407 samples.",
        "- **Signal models:** frozen VAE4/8 seeds 0/1/2; exact training-only Gaussian and bounded uncentered PCA4/8/16/32. All model hashes verified; Gaussian PCA basis replayed on training data only.",
        "- **Glitch control:** grouped O3a PCA8 with Gaussian coefficients, 512-sample peak-centered core. Grouped VAE5 seed0 is available but differs from shipped VAE5 seed2; use explicit artifact paths. The original loader standardizes waveform rows before fitting.",
        "- **Support:** at 4096 Hz, 407-sample source and 512-sample glitch templates fit inside 0.5 s / N2048 plus narrow timing/delay guards; preserve the fractional signal grid offset.",
        "- **Cases:** first H1/L1 calibration host assignments; noise, real blip, signals at SNR 4/8/16 and signal8 + blip each. Both source examples are heldout HSIUF; these cases do not cover the full population. No outcome-based selection.",
        "- **Donors:** preserve source GPS, virtual GPS, lags, original amplitude and per-category PSD. The partner donors are shifted backgrounds, not simultaneous physical noise. DQ values are retained in JSON.",
        "- **Glitch training overlap:** 97 train / 25 validation O3a events; neither proposed calibration episode nor its donors match any grouped training/validation detector + GPS identity.",
        "- **Compute:** a frozen 48-run two-case initial matrix is practical; the 480-run full all-seed matrix plus extra hypotheses can require hours. Measure the actual likelihood first; preserve incomplete runs and fixed caps.",
        "", "| Episode | Host | Source waveform | Inherited response label | Archive hash |", "|---|---|---|---|---|"]
    for e in episodes:lines.append(f"| {e['id']} | {e['host']} | {e['waveform']['name']} | {'weak partner' if e['weak_partner'] else 'balanced-labelled'} | `{e['sha256']}` |")
    lines += ["", "- `input_inventory.json` contains exact model/source paths, hashes, donor intervals/flags, support, priors, package versions and historical development runtime metadata.",
        "- Freeze a new protocol before scoring; this inventory does not validate covariance, evidence accuracy, operational false-alarm rate or VAE prior coverage.",""]
    (REPO/"studies/wgd_inference_20261012/INPUTS.md").write_text("\n".join(lines))
    print(json.dumps(dict(output=str(OUT/"input_inventory.json"),signal_models=len(signal_models),glitch_models=len(glitch_models),proposed_cases=len(proposed)),indent=2))


if __name__=="__main__":main()
