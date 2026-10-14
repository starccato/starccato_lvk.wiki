"""Resumable current-architecture VAE training with quarantined evaluation data."""
from __future__ import annotations

from functools import partial
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization
from flax.training.train_state import TrainState
from starccato_jax.vae.core.model import VAE
from starccato_jax.vae.core.loss import vae_loss

from .common import (check_hash, object_sha, read_json, save_npz, sha, verify,
                     write_bytes, write_json)
from .models import metrics


def create(dimension, width, seed, config):
    model = VAE(dimension, data_dim=width, normalize_decoder_output=True)
    key = jax.random.PRNGKey(seed)
    params = model.init(key, jnp.ones((1, width), dtype=jnp.float32), key, True)["params"]
    schedule = optax.cosine_decay_schedule(config["learning_rate"], config["initial_updates"],
                                         alpha=config["final_lr_fraction"])
    optimizer = optax.chain(optax.clip_by_global_norm(config["gradient_clip"]), optax.adam(schedule))
    return model, TrainState.create(apply_fn=model.apply, params=params, tx=optimizer)


@partial(jax.jit, static_argnames=("model", "chunk", "batch_size"))
def train_chunk(state, key, best, best_score, best_step, x, validation,
                model, offset, chunk=250, batch_size=64):
    def step(carry, index):
        state, key, best, best_score, best_step = carry
        key, batch_key, loss_key = jax.random.split(key, 3)
        batch = x[jax.random.permutation(batch_key, len(x))[:batch_size]]
        update = offset + index
        def loss(params):
            return vae_loss(params, batch, loss_key, model, beta=0.,
                            use_capacity=True, capacity=12*jnp.minimum(update/500, 1.),
                            beta_capacity=5., deterministic=False).loss
        value, gradient = jax.value_and_grad(loss)(state.params)
        state = state.apply_gradients(grads=gradient)
        pred = model.apply({"params": state.params}, validation, method=model.reconstruct_from_mean)[0]
        score = jnp.mean((pred-validation)**2)
        better = score < best_score
        best = jax.tree.map(lambda a, b: jnp.where(better, a, b), state.params, best)
        return (state, key, best, jnp.minimum(best_score, score),
                jnp.where(better, update+1, best_step)), (value, score)
    return jax.lax.scan(step, (state, key, best, best_score, best_step), jnp.arange(chunk))


def implementation_hash():
    import inspect
    from starccato_jax.vae.core import model, loss
    return object_sha({str(Path(p).name): sha(p) for p in [__file__, inspect.getfile(model), inspect.getfile(loss)]})


def train_one(out, dimension, seed, smoke_updates=None, extend=False):
    out = Path(out)
    verify(out)
    config = read_json(out / "protocol.json")
    if dimension not in config["vae_dimensions"] or seed not in config["training_seeds"]:
        raise ValueError("Dimension/seed outside frozen candidate grid")
    training = config["training"]
    target = training["maximum_updates"] if extend else training["initial_updates"]
    if smoke_updates is not None:
        if smoke_updates < 1 or extend:
            raise ValueError("Smoke updates must be positive and cannot extend scientific fits")
        target = smoke_updates
    if extend:
        decision = read_json(out / f"extension_d{dimension}.json")
        if not decision["extend_all_seeds"] or decision["manifest_sha256"] != sha(out / "manifest.json"):
            raise ValueError("No frozen validation-based extension decision")
    base = out / ("smoke_models" if smoke_updates is not None else "models") / f"vae_d{dimension}_seed{seed}"
    if smoke_updates is not None:
        base = base / f"updates{smoke_updates}"
    with np.load(out / "waveforms_train.npz") as a:
        x = np.asarray(a["x"], dtype=np.float32)
    with np.load(out / "waveforms_checkpoint_validation.npz") as a:
        validation = np.asarray(a["x"], dtype=np.float32)
    model, state = create(dimension, x.shape[1], seed, training)
    identity = dict(manifest_sha256=sha(out / "manifest.json"), dimension=dimension, seed=seed,
                    implementation_sha256=implementation_hash(), smoke=smoke_updates is not None)
    checkpoint = base / "checkpoint.json"
    key = jax.random.PRNGKey(seed+42000)
    best, best_score, best_step = state.params, jnp.array(np.inf, dtype=jnp.float32), jnp.array(0)
    history = np.empty((0, 2), dtype=np.float32)
    done, elapsed = 0, 0.
    if checkpoint.exists():
        previous = read_json(checkpoint)
        if previous["identity"] != identity:
            raise ValueError("Checkpoint code or frozen inputs changed")
        path = base / previous["path"]
        check_hash(path, previous["sha256"])
        raw = serialization.msgpack_restore(path.read_bytes())
        state = serialization.from_state_dict(state, raw["state"])
        best = serialization.from_state_dict(best, raw["best"])
        key = jnp.asarray(raw["key"])
        best_score, best_step = jnp.asarray(raw["best_score"]), jnp.asarray(raw["best_step"])
        history = np.asarray(raw["history"])
        done, elapsed = previous["updates"], previous["training_seconds"]
    if done > target:
        raise ValueError("Checkpoint is already beyond requested stage")
    start = time.monotonic()
    for offset in range(done, target, 250):
        chunk = min(250, target-offset)
        (state, key, best, best_score, best_step), new = train_chunk(
            state, key, best, best_score, best_step, jnp.asarray(x), jnp.asarray(validation),
            model, offset, chunk, training["batch_size"])
        h = np.asarray(new).T
        if not np.isfinite(h).all():
            write_json(base / "failure.json", dict(identity=identity, offset=offset, reason="Nonfinite training/validation"))
            raise FloatingPointError("Nonfinite training history")
        history = np.concatenate([history, h])
        done = offset + chunk
        path = base / "checkpoints" / f"step{done:06d}.msgpack"
        write_bytes(path, serialization.to_bytes(dict(state=state, best=best, key=key,
                    best_score=best_score, best_step=best_step, history=history)))
        # Publish the pointer last. Interrupted writes cannot corrupt a prior checkpoint.
        write_json(checkpoint, dict(identity=identity, path=str(path.relative_to(base)), sha256=sha(path),
                                   updates=done, training_seconds=elapsed+time.monotonic()-start))
        print(f"VAE d={dimension} seed={seed} updates={done}/{target} validation={float(best_score):.6g}", flush=True)
    params_path = base / f"best_{target}.msgpack"
    write_bytes(params_path, serialization.to_bytes(best))
    save_npz(base / f"history_{target}.npz", loss=history[:, 0], validation_mse=history[:, 1])
    predicted, means, logvar = model.apply({"params": best}, jnp.asarray(validation), method=model.reconstruct_from_mean)
    record = dict(**identity, updates=done, best_step=int(best_step),
                  checkpoint_validation=metrics(validation, np.asarray(predicted)),
                  active_dimensions=int(np.sum(np.var(np.asarray(means), axis=0) > .01)),
                  total_kl=float(np.mean(-.5*np.sum(1+np.asarray(logvar)-np.asarray(means)**2-np.exp(np.asarray(logvar)), axis=1))),
                  best_params=str(params_path.relative_to(out)), artifact_sha256=sha(params_path),
                  training_seconds=read_json(checkpoint)["training_seconds"], inference_selected=False,
                  extension_indicator=bool(len(history) >= 8000 and
                      history[7000:8000, 1].mean() < .99*history[6000:7000, 1].mean()))
    write_json(base / f"fit_{target}.json", record)
    return record


def extension_decision(out, dimension):
    out = Path(out)
    cfg = read_json(out / "protocol.json")
    paths = [out / "models" / f"vae_d{dimension}_seed{s}" / "fit_8000.json" for s in cfg["training_seeds"]]
    fits = [read_json(p) for p in paths]
    manifest_hash = sha(out / "manifest.json")
    for r in fits:
        if r["manifest_sha256"] != manifest_hash or r["updates"] != 8000 or r["smoke"]:
            raise ValueError("Invalid initial fit for extension decision")
    record = dict(manifest_sha256=manifest_hash, dimension=dimension,
                  extend_all_seeds=any(r["extension_indicator"] for r in fits),
                  initial_fit_sha256={str(p.relative_to(out)): sha(p) for p in paths},
                  rule=cfg["training"]["extension"])
    path = out / f"extension_d{dimension}.json"
    if path.exists() and read_json(path) != record:
        raise ValueError("Extension decision is immutable")
    write_json(path, record)
    return record


def load_vae(out, record_path):
    out, record_path = Path(out), Path(record_path)
    record = read_json(record_path)
    if record["manifest_sha256"] != sha(out / "manifest.json"):
        raise ValueError("VAE contract mismatch")
    cfg = read_json(out / "protocol.json")
    path = out / record["best_params"]
    check_hash(path, record["artifact_sha256"])
    model, state = create(record["dimension"], cfg["waveform_samples"], record["seed"], cfg["training"])
    params = serialization.from_bytes(state.params, path.read_bytes())
    return model, params, record
