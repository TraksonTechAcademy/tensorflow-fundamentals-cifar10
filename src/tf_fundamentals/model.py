from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any, Optional

import tensorflow as tf


@dataclass(frozen=True)
class ModelConfig:
    type: str = "cnn"  # cnn | mobilenetv2
    cnn: Optional[Dict[str, Any]] = None
    mobilenetv2: Optional[Dict[str, Any]] = None


def build_cnn(dropout: float = 0.25, num_classes: int = 10) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(32, 32, 3))
    x = tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu")(inputs)
    x = tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.MaxPool2D()(x)
    x = tf.keras.layers.Dropout(dropout)(x)

    x = tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.MaxPool2D()(x)
    x = tf.keras.layers.Dropout(dropout)(x)

    x = tf.keras.layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.MaxPool2D()(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs, name="cnn_baseline")


def build_mobilenetv2(train_backbone: bool = False, dropout: float = 0.2, num_classes: int = 10) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(32, 32, 3))
    x = tf.keras.layers.Resizing(96, 96)(inputs)

    base = tf.keras.applications.MobileNetV2(
        include_top=False,
        weights="imagenet",
        input_shape=(96, 96, 3),
        pooling="avg",
    )
    base.trainable = bool(train_backbone)

    x = tf.keras.applications.mobilenet_v2.preprocess_input(x * 255.0)
    x = base(x, training=False)
    x = tf.keras.layers.Dropout(dropout)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs, name="mobilenetv2_transfer")


def build_model(cfg: ModelConfig) -> tf.keras.Model:
    if cfg.type == "cnn":
        params = cfg.cnn or {}
        return build_cnn(dropout=float(params.get("dropout", 0.25)))
    if cfg.type == "mobilenetv2":
        params = cfg.mobilenetv2 or {}
        return build_mobilenetv2(
            train_backbone=bool(params.get("train_backbone", False)),
            dropout=float(params.get("dropout", 0.2)),
        )
    raise ValueError(f"Unknown model type: {cfg.type}")
