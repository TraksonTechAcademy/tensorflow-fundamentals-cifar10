from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import tensorflow as tf


@dataclass(frozen=True)
class DataConfig:
    batch_size: int = 128
    augment: bool = True
    val_split: float = 0.1


def _augment(x: tf.Tensor, y: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    x = tf.image.random_flip_left_right(x)
    x = tf.image.random_brightness(x, max_delta=0.1)
    x = tf.clip_by_value(x, 0.0, 1.0)
    return x, y


def make_datasets(cfg: DataConfig) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

    x_train = tf.cast(x_train, tf.float32) / 255.0
    x_test = tf.cast(x_test, tf.float32) / 255.0
    y_train = tf.cast(tf.squeeze(y_train), tf.int32)
    y_test = tf.cast(tf.squeeze(y_test), tf.int32)

    n = tf.shape(x_train)[0]
    n_val = tf.cast(tf.round(tf.cast(n, tf.float32) * cfg.val_split), tf.int32)

    x_val = x_train[:n_val]
    y_val = y_train[:n_val]
    x_train2 = x_train[n_val:]
    y_train2 = y_train[n_val:]

    train_ds = tf.data.Dataset.from_tensor_slices((x_train2, y_train2)).shuffle(20000).batch(cfg.batch_size)
    val_ds = tf.data.Dataset.from_tensor_slices((x_val, y_val)).batch(cfg.batch_size)
    test_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test)).batch(cfg.batch_size)

    if cfg.augment:
        train_ds = train_ds.map(_augment, num_parallel_calls=tf.data.AUTOTUNE)

    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)
    test_ds = test_ds.prefetch(tf.data.AUTOTUNE)
    return train_ds, val_ds, test_ds
