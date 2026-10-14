from dataclasses import dataclass
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from jax.random import PRNGKey, permutation

from .datasets import load_dataset

__all__ = ["TrainValData"]


@dataclass
class TrainValData:
    train: jnp.ndarray
    val: jnp.ndarray
    split_metadata: dict | None = None

    def __repr__(self):
        return f"TrainValData(train={self.train.shape}, val={self.val.shape})"

    @classmethod
    def load(
        cls,
        train_fraction: float = 0.8,
        clean: bool = False,
        seed: int = 0,
        source: str = "ccsne",
    ):
        source_path = Path(source)
        if source_path.is_file() and source_path.suffix == ".npz":
            with np.load(source_path, allow_pickle=False) as saved:
                if {"train", "val"} & set(saved.files):
                    return cls._load_fixed_split(saved, train_fraction, seed)
        data = load_dataset(source, clean=clean)

        if not np.all(np.isfinite(data)):
            raise ValueError("Training data contains non-finite values.")

        if data.shape[0] <= 1:
            raise ValueError("Data must have more than one example.")

        # Preserve the historical MT19937 split without mutating global NumPy
        # RNG state or a dataset loader's cached array.
        data = np.array(data, copy=True)
        np.random.RandomState(seed).shuffle(data)

        # Standardize each sample (row) to have zero mean and unit variance.
        mus = np.mean(data, axis=1, keepdims=True)
        sigmas = np.std(data, axis=1, keepdims=True)
        zero_variance = np.flatnonzero(sigmas[:, 0] <= np.finfo(float).eps)
        if zero_variance.size:
            preview = ", ".join(str(i) for i in zero_variance[:5])
            raise ValueError(
                "Cannot standardize zero-variance waveform row(s): " + preview
            )
        data = (data - mus) / sigmas

        # Split data into training (80%) and validation (20%) sets.
        n_total = data.shape[0]
        n_train = int(train_fraction * n_total)
        train_data_np = data[:n_train]
        val_data_np = data[n_train:]

        # Convert preprocessed data to JAX device arrays once.
        train_data = jnp.array(train_data_np)
        val_data = jnp.array(val_data_np)
        return cls(train=train_data, val=val_data)

    @classmethod
    def _load_fixed_split(cls, saved, train_fraction, seed):
        """Respect an event-level split made before learned preprocessing.

        Group IDs repeat for augmentations within a partition, but may never
        occur in both partitions. Legacy ``data`` NPZ files retain the original
        row-splitting behavior. This validates partition identity, not whether
        an upstream preprocessing implementation actually respected the split.
        """
        required = {
            "train",
            "val",
            "train_groups",
            "val_groups",
            "split_metadata",
        }
        if not required.issubset(saved.files):
            raise ValueError(f"Fixed-split NPZ requires {sorted(required)}")
        metadata = json.loads(str(saved["split_metadata"].item()))
        if metadata.get("data_seed") != seed or not np.isclose(
            metadata.get("train_fraction", np.nan), train_fraction
        ):
            raise ValueError(
                "Requested split seed/fraction conflicts with fixed-split NPZ"
            )
        arrays, groups = {}, {}
        for name in ("train", "val"):
            x = np.asarray(saved[name], dtype=float)
            g = np.asarray(saved[name + "_groups"])
            if x.ndim != 2 or len(x) == 0 or x.shape[1] < 2:
                raise ValueError(
                    "Fixed split requires nonempty 2D waveform arrays"
                )
            if g.ndim != 1 or len(g) != len(x) or g.dtype.kind not in "US":
                raise ValueError(
                    "Fixed split requires one string group ID per waveform"
                )
            if np.any(np.char.str_len(g) == 0):
                raise ValueError("Fixed split group IDs must be nonempty")
            if not np.all(np.isfinite(x)):
                raise ValueError("Training data contains non-finite values.")
            std = x.std(axis=1, keepdims=True)
            if np.any(std <= np.finfo(float).eps):
                raise ValueError(
                    "Cannot standardize zero-variance waveform row(s)"
                )
            arrays[name] = jnp.asarray(
                (x - x.mean(axis=1, keepdims=True)) / std
            )
            groups[name] = set(g.tolist())
        if arrays["train"].shape[1] != arrays["val"].shape[1]:
            raise ValueError("Training/validation waveform dimensions differ")
        if groups["train"] & groups["val"]:
            raise ValueError(
                "Physical-event groups overlap between training and validation"
            )
        return cls(arrays["train"], arrays["val"], metadata)

    @property
    def combined(self) -> jnp.ndarray:
        return jnp.concatenate((self.train, self.val), axis=0)

    def generate_training_batches(
        self, batch_size: int, rng: PRNGKey
    ) -> jnp.ndarray:
        n = self.train.shape[0]
        perm = permutation(rng, n)
        batches = []
        for i in range(0, n, batch_size):
            stop = i + batch_size
            batches.append(self.train[perm[i:stop]])
        # drop the last batch if it is not full
        if len(batches[-1]) < batch_size:
            batches = batches[:-1]
        return jnp.array(batches)
