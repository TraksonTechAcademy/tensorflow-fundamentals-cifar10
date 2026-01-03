from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict

import tensorflow as tf

from tf_fundamentals.data import DataConfig, make_datasets
from tf_fundamentals.model import ModelConfig, build_model
from tf_fundamentals.utils import load_config, set_seed, ensure_dir


def build_optimizer(name: str, lr: float) -> tf.keras.optimizers.Optimizer:
    name = name.lower()
    if name == "adam":
        return tf.keras.optimizers.Adam(learning_rate=lr)
    if name == "sgd":
        return tf.keras.optimizers.SGD(learning_rate=lr, momentum=0.9)
    raise ValueError(f"Unknown optimizer: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CIFAR-10 model with clean logging/checkpoints (TF/Keras).")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--run_name", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))

    runs_dir = cfg["output"]["runs_dir"]
    ckpt_dir = cfg["output"]["checkpoints_dir"]
    artifacts_dir = cfg["output"]["artifacts_dir"]
    ensure_dir(runs_dir); ensure_dir(ckpt_dir); ensure_dir(artifacts_dir)

    ts = time.strftime("%Y%m%d-%H%M%S")
    run_name = args.run_name or f"{cfg['model']['type']}-{ts}"
    run_dir = os.path.join(runs_dir, run_name)
    run_ckpt_dir = os.path.join(ckpt_dir, run_name)
    run_art_dir = os.path.join(artifacts_dir, run_name)
    ensure_dir(run_dir); ensure_dir(run_ckpt_dir); ensure_dir(run_art_dir)

    dcfg = DataConfig(
        batch_size=int(cfg["data"]["batch_size"]),
        augment=bool(cfg["data"]["augment"]),
        val_split=float(cfg["data"]["val_split"]),
    )
    train_ds, val_ds, test_ds = make_datasets(dcfg)

    mcfg = ModelConfig(
        type=str(cfg["model"]["type"]),
        cnn=dict(cfg["model"].get("cnn", {})) or None,
        mobilenetv2=dict(cfg["model"].get("mobilenetv2", {})) or None,
    )
    model = build_model(mcfg)

    optimizer = build_optimizer(str(cfg["train"]["optimizer"]), float(cfg["train"]["lr"]))
    model.compile(
        optimizer=optimizer,
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="acc")],
    )

    csv_log_path = os.path.join(run_dir, "train_log.csv")
    callbacks = [
        tf.keras.callbacks.CSVLogger(csv_log_path),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_acc",
            patience=int(cfg["train"]["early_stopping_patience"]),
            restore_best_weights=True,
        ),
    ]

    best_path = os.path.join(run_ckpt_dir, "best.keras")
    callbacks.append(
        tf.keras.callbacks.ModelCheckpoint(
            filepath=best_path,
            monitor="val_acc",
            save_best_only=bool(cfg["train"]["checkpoint_best_only"]),
            save_weights_only=False,
        )
    )

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=int(cfg["train"]["epochs"]),
        verbose=2,
    )

    test_loss, test_acc = model.evaluate(test_ds, verbose=0)

    payload: Dict[str, Any] = {
        "run_name": run_name,
        "timestamp": ts,
        "config": cfg,
        "final": {"test_loss": float(test_loss), "test_acc": float(test_acc)},
        "history_keys": list(history.history.keys()),
        "csv_log": csv_log_path,
        "best_checkpoint": best_path,
    }
    with open(os.path.join(run_art_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Run: {run_name}")
    print(f"CSV log: {csv_log_path}")
    print(f"Best checkpoint: {best_path}")
    print(f"Test acc: {test_acc:.4f}")


if __name__ == "__main__":
    main()
