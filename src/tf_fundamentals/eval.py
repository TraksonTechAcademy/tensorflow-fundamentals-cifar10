from __future__ import annotations

import argparse
import json
import tensorflow as tf

from tf_fundamentals.data import DataConfig, make_datasets
from tf_fundamentals.utils import load_config, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved CIFAR-10 checkpoint (TF/Keras).")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))

    dcfg = DataConfig(
        batch_size=int(cfg["data"]["batch_size"]),
        augment=False,
        val_split=float(cfg["data"]["val_split"]),
    )
    _, _, test_ds = make_datasets(dcfg)

    model = tf.keras.models.load_model(args.checkpoint)
    loss, acc = model.evaluate(test_ds, verbose=0)

    out = {"checkpoint": args.checkpoint, "test_loss": float(loss), "test_acc": float(acc)}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
