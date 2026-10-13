"""Existing waveform generators for the Gaussian/Fourier inference study.

Adapters return the complete native time samples. They add no taper, padding,
physical amplitude, time shift, or physical normalization. The saved VAE's own
decoder-output standardization remains part of that frozen generator.

The model-only loader checks targeted inventory/artifact hashes. It never calls
the faithful campaign's whole-manifest verifier or opens final evaluation data.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import inspect
import json
from pathlib import Path
import re
from typing import Any, Callable

from flax import serialization
import jax
import jax.numpy as jnp
import numpy as np

REPO = Path(__file__).resolve().parents[2]
DEFAULT_INVENTORY = REPO / "out_wgd_inference_20261012/input_inventory.json"
DEFAULT_NAMES = tuple(f"pca_gaussian_d{d}" for d in (4, 8, 16, 32)) + tuple(
    f"vae_d{d}_seed{s}" for d in (4, 8) for s in (0, 1, 2)
) + ("grouped_o3a_pca8", "grouped_o3a_vae5")
FS = 4096


def sha(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def _check(record: dict) -> Path:
    path = Path(record["path"])
    if sha(path) != record["sha256"]:
        raise ValueError("Frozen input differs from the verified inventory: " + str(path))
    return path


def _canonical_name(name: str) -> str:
    if re.fullmatch(r"pca(4|8|16|32)", name):
        return "pca_gaussian_d" + name[3:]
    match = re.fullmatch(r"vae([48])_s([012])", name)
    if match:
        return f"vae_d{match[1]}_seed{match[2]}"
    return {"glitch_pca8":"grouped_o3a_pca8", "glitch_vae5":"grouped_o3a_vae5"}.get(name,name)


@dataclass(frozen=True)
class ModelAdapter:
    """Batched generator plus its unchanged native sample grid and provenance."""
    name: str
    family: str
    role: str
    latent_dimension: int
    raw_time: np.ndarray
    artifact_record: dict[str, Any]
    _generate_fn: Callable
    _encode_fn: Callable | None = None

    @property
    def latent_dim(self) -> int:
        return self.latent_dimension

    @property
    def data_dim(self) -> int:
        return len(self.raw_time)

    @property
    def raw_time_grid(self) -> np.ndarray:
        return self.raw_time

    @property
    def has_encoder(self) -> bool:
        return self._encode_fn is not None

    @property
    def prior(self) -> str:
        return "standard_normal"

    def generate(self, z: jax.Array) -> jax.Array:
        """Map an explicit (batch, latent_dimension) array to raw samples.

        This is JIT/vmap/autodiff compatible. The prior is defined by the
        runner; this method neither draws nor changes latent coordinates.
        """
        z = jnp.asarray(z)
        if z.ndim != 2 or z.shape[-1] != self.latent_dimension:
            raise ValueError(f"{self.name} requires (batch,{self.latent_dimension}) latent coordinates")
        result = self._generate_fn(z)
        if result.shape != (z.shape[0], self.data_dim):
            raise ValueError("Native generator changed its sample count")
        return result

    def encode_mean(self, x: jax.Array) -> jax.Array:
        """Deterministic proposal diagnostic only; never a latent-prior change."""
        if self._encode_fn is None:
            raise NotImplementedError(self.name + " has no saved encoder")
        x = jnp.asarray(x)
        if x.ndim != 2 or x.shape[-1] != self.data_dim:
            raise ValueError(f"{self.name} requires (batch,{self.data_dim}) raw source samples")
        return self._encode_fn(x)


def _load_context(inventory_path: str | Path):
    path = Path(inventory_path).resolve()
    inventory = _json(path)
    frozen_manifest_path = _check(inventory["provenance"]["frozen_manifest"])
    manifest = _json(frozen_manifest_path)
    training_path = _check(inventory["waveform_sources"]["train"])
    with np.load(training_path, allow_pickle=False) as saved:
        raw_time = np.asarray(saved["time"], dtype=float).copy()
    raw_time.setflags(write=False)
    records = {row["name"]:row for row in inventory["signal_models"]+inventory["glitch_models"]}
    context = dict(inventory_path=str(path),inventory_sha256=sha(path),inventory=inventory,
        manifest=manifest,manifest_path=frozen_manifest_path,source_time=raw_time,records=records)
    return context


def _load(name: str, context: dict) -> ModelAdapter:
    name = _canonical_name(name)
    if name not in DEFAULT_NAMES:
        raise ValueError("Unknown model; supported names are " + ", ".join(DEFAULT_NAMES))
    record = context["records"][name]
    path = _check(record)
    provenance = dict(record)
    provenance.update(inventory_path=context["inventory_path"],inventory_sha256=context["inventory_sha256"],
        adapter_code_sha256=sha(__file__),latent_prior="Normalized N(0,I), defined on explicit coordinates",
        prior_coverage_validated=False,additional_taper=False,additional_padding=False,
        additional_physical_scale=False,additional_waveform_normalization=False,
        source_time_units="seconds",sample_rate=FS)
    role = "glitch" if name.startswith("grouped_o3a") else "signal"
    times = ((np.arange(512)-256)/FS).astype(float) if role == "glitch" else context["source_time"]
    times.setflags(write=False)
    if record["family"] == "pca_gaussian":
        with np.load(path, allow_pickle=False) as arrays:
            mean = jnp.asarray(arrays["mean"])
            basis = jnp.asarray(arrays["basis"])
        if role == "signal":
            metadata_path = _check(record["metadata"])
            metadata = _json(metadata_path)
            if metadata["train_sha256"] != context["inventory"]["waveform_sources"]["train"]["sha256"]:
                raise ValueError("PCA training source mismatch")
            if metadata["manifest_sha256"] != sha(context["manifest_path"]):
                raise ValueError("PCA frozen contract mismatch")
            if metadata["prior"] != "normal":
                raise ValueError("Gaussian adapter received another coefficient prior")
        if basis.shape != (len(times),record["dimension"]) or mean.shape != (len(times),):
            raise ValueError("Linear generator grid/dimension mismatch")
        generate = lambda z: mean+z@basis.T
        encoder = None
        provenance["generator_internal_decoder_standardization"] = False
        provenance["coefficient_scaling"] = "Saved empirical covariance basis; no basis rescaling by the adapter"
    elif role == "signal":
        from starccato_jax.vae.core import loss as core_loss
        from starccato_jax.vae.core.model import VAE
        fit_path = _check(record["fit"])
        fit = _json(fit_path)
        if fit["artifact_sha256"] != record["sha256"] or fit["manifest_sha256"] != sha(context["manifest_path"]):
            raise ValueError("Faithful VAE selected-fit provenance changed")
        if fit["smoke"] or fit["updates"] != 8000:
            raise ValueError("Adapter requires the verified full frozen fit")
        implementation_files = [Path(context["inventory"]["provenance"]["source_helpers"]["train.py"]["path"]),
            Path(inspect.getfile(VAE)),Path(inspect.getfile(core_loss))]
        implementation_record={p.name:sha(p) for p in implementation_files}
        current_implementation=hashlib.sha256(json.dumps(implementation_record,sort_keys=True,allow_nan=False,separators=(",",":")).encode()).hexdigest()
        if current_implementation!=fit["implementation_sha256"]:
            raise ValueError("Frozen VAE implementation differs from its selected-fit code")
        provenance["current_generator_implementation_sha256"] = current_implementation
        # Restore the exact selected parameter tree, without creating a random
        # initialized model/optimizer or entering any training code path.
        params = jax.tree.map(jnp.asarray,serialization.msgpack_restore(path.read_bytes()))
        model = VAE(latents=record["dimension"],data_dim=len(times),normalize_decoder_output=True)
        generate = lambda z: model.apply({"params":params},z.astype(jnp.float32),method=model.generate)
        encoder = lambda x: model.apply({"params":params},x.astype(jnp.float32),method=model.encode_mean)
        provenance["generator_internal_decoder_standardization"] = True
        provenance["decoder_input_dtype"] = "float32, as in the selected frozen generator"
    else:
        from starccato_jax.vae import StarccatoVAE
        # Explicit directory bypasses get_default_weights_dir and its implicit
        # downloader. Only the grouped, event-disjoint local artifact is used.
        model = StarccatoVAE(model_dir=str(path.parent))
        if model.data_dim != len(times) or model.latent_dim != record["dimension"]:
            raise ValueError("Grouped glitch VAE grid/dimension mismatch")
        generate = lambda z: model.generate(z=z.astype(jnp.float32))
        encoder = lambda x: model.encode_mean(x.astype(jnp.float32))
        provenance["generator_internal_decoder_standardization"] = model.normalize_decoder_output
        provenance["decoder_input_dtype"] = "float32, as in the saved grouped generator"
        provenance["current_generator_source_sha256"] = {str(Path(inspect.getfile(type(model)))):sha(inspect.getfile(type(model))),
            str(Path(inspect.getfile(type(model._model)))):sha(inspect.getfile(type(model._model)))}
    return ModelAdapter(name,record["family"],role,int(record["dimension"]),times,provenance,generate,encoder)


def load_model(name: str, inventory_path: str | Path = DEFAULT_INVENTORY) -> ModelAdapter:
    """Load one targeted, hash-checked generator without final-evaluation I/O."""
    return _load(name,_load_context(inventory_path))


def load_models(names=None, inventory_path: str | Path = DEFAULT_INVENTORY) -> dict[str,ModelAdapter]:
    """Load the complete core matrix, or an explicitly named fixed subset."""
    context = _load_context(inventory_path)
    selected = DEFAULT_NAMES if names is None else tuple(names)
    result = {}
    for name in selected:
        model = _load(name,context)
        if model.name in result:
            raise ValueError("Duplicate model or alias: " + name)
        result[model.name] = model
    return result


def model_checks(out=REPO/"out_wgd_inference_20261012"):
    """Check model loading/JAX behavior using seeded latent inputs only.

    This is a generator check, not a source fit, inference run or prior audit.
    No development/evaluation waveform values are used for these checks.
    """
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    jax.config.update("jax_enable_x64",True)
    models = load_models()
    rng = np.random.default_rng(2026101207)
    rows = []
    for name,model in models.items():
        z = rng.normal(size=(5,model.latent_dimension)).astype(np.float32)
        generated = np.asarray(model.generate(jnp.asarray(z)))
        compiled = np.asarray(jax.jit(model.generate)(jnp.asarray(z)))
        probe=jnp.cos(jnp.arange(model.data_dim,dtype=jnp.float64)*.137)
        differentiated = np.asarray(jax.grad(lambda v:jnp.dot(model.generate(v[None,:])[0],probe))(jnp.asarray(z[0])))
        if generated.shape != (5,model.data_dim) or not np.isfinite(generated).all() or not np.isfinite(differentiated).all():
            raise ValueError("Generator shape/finite/gradient check failed: " + name)
        difference=float(np.max(abs(generated-compiled)))
        if difference>2e-5:
            raise ValueError("JIT/eager generator replay differs: " + name)
        encoder_shape=None
        if model.has_encoder:
            encoded=np.asarray(jax.jit(model.encode_mean)(jnp.asarray(generated)))
            if encoded.shape!=(5,model.latent_dimension) or not np.isfinite(encoded).all():
                raise ValueError("Encoder proposal diagnostic check failed")
            encoder_shape=list(encoded.shape)
        # Compare a fresh targeted reload with the loaded generator; catches
        # mutable/mis-bound parameters while preserving all artifact hashes.
        replay=np.asarray(load_model(name).generate(jnp.asarray(z)))
        replay_difference=float(np.max(abs(replay-generated)))
        if replay_difference>1e-7:raise ValueError("Fresh model reload differs: " + name)
        rows.append(dict(name=name,latent_dimension=model.latent_dimension,samples=model.data_dim,
            raw_time_start=float(model.raw_time[0]),raw_time_end=float(model.raw_time[-1]),generated_dtype=str(generated.dtype),
            finite=True,gradient_finite=True,eager_jit_max_absolute_error=difference,reload_max_absolute_error=replay_difference,
            encoder_proposal_diagnostic_shape=encoder_shape,artifact=model.artifact_record))
    record=dict(status="Model-only generator checks passed",seed=2026101207,batch=5,model_count=len(rows),models=rows,
        sealed_evaluation_opened=False,training_run=False,new_data_fetch=False,prior_coverage_validated=False,
        note="No added taper/physical scaling/normalization. Internal saved VAE decoder standardization is retained. Encoder means are proposal diagnostics only.",
        adapter_sha256=sha(__file__),inventory_sha256=sha(DEFAULT_INVENTORY))
    path=out/"model_checks.json"
    path.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    return record


if __name__ == "__main__":
    result=model_checks()
    print(json.dumps({k:result[k] for k in ("status","model_count","sealed_evaluation_opened","training_run")},indent=2))
