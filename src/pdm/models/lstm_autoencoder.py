"""LSTM Autoencoder for unsupervised vibration anomaly scoring."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from pdm.config.constants import DEFAULT_RANDOM_SEED
from pdm.config.logging_config import get_logger
from pdm.models.base import Model

_log = get_logger(__name__)


class LSTMAutoencoder(Model):
    """Encoder-decoder LSTM trained on healthy windows.

    Anomaly score = per-window mean-squared reconstruction error.
    """

    name = "lstm_autoencoder"

    def __init__(
        self,
        timesteps: int = 64,
        n_features: int = 1,
        latent_dim: int = 32,
        encoder_units: int = 64,
        learning_rate: float = 1e-3,
    ) -> None:
        self.timesteps = timesteps
        self.n_features = n_features
        self.latent_dim = latent_dim
        self.encoder_units = encoder_units
        self.learning_rate = learning_rate
        self._model: Any = None  # tf.keras.Model, lazy-built

    def _build(self) -> Any:
        import tensorflow as tf  # local import: keep TF cold-start out of CLI

        tf.keras.utils.set_random_seed(DEFAULT_RANDOM_SEED)
        inp = tf.keras.layers.Input(shape=(self.timesteps, self.n_features))
        x = tf.keras.layers.LSTM(self.encoder_units, return_sequences=False)(inp)
        x = tf.keras.layers.Dense(self.latent_dim, activation="relu")(x)
        x = tf.keras.layers.RepeatVector(self.timesteps)(x)
        x = tf.keras.layers.LSTM(self.encoder_units, return_sequences=True)(x)
        out = tf.keras.layers.TimeDistributed(tf.keras.layers.Dense(self.n_features))(x)
        model = tf.keras.Model(inp, out)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(self.learning_rate),
            loss=tf.keras.losses.Huber(),
        )
        return model

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray | None = None,
        epochs: int = 30,
        batch_size: int = 64,
        validation_split: float = 0.1,
        **kwargs: Any,
    ) -> "LSTMAutoencoder":
        import tensorflow as tf

        if x.ndim != 3:
            raise ValueError(f"x must be (n, timesteps, features); got {x.shape}")
        self.timesteps, self.n_features = x.shape[1], x.shape[2]
        self._model = self._build()
        es = tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True, monitor="val_loss")
        self._model.fit(
            x, x,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=[es],
            verbose=0,
        )
        return self

    def reconstruction_error(self, x: np.ndarray) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("Autoencoder is not fitted")
        recon = self._model.predict(x, verbose=0)
        return np.mean((x - recon) ** 2, axis=(1, 2))

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Min-max normalize reconstruction error to [0, 1]."""
        err = self.reconstruction_error(x)
        lo, hi = float(err.min()), float(err.max())
        return (err - lo) / (hi - lo + 1e-12)

    def save(self, path: str | Path) -> None:
        if self._model is None:
            raise RuntimeError("Nothing to save")
        self._model.save(str(path))

    @classmethod
    def load(cls, path: str | Path) -> "LSTMAutoencoder":
        import tensorflow as tf

        obj = cls()
        obj._model = tf.keras.models.load_model(str(path))
        obj.timesteps = obj._model.input_shape[1]
        obj.n_features = obj._model.input_shape[2]
        return obj
