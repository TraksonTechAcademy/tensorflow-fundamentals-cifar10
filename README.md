# TensorFlow Fundamentals (CIFAR-10) — Clean Training + Logging + Checkpoints

This repository provides a **high-signal TensorFlow/Keras project** aligned with AI lab expectations:

- **Config-driven** experiments (YAML)
- **Reproducibility** (seed control)
- **Clean data pipeline** + optional augmentation
- **Two model options**:
  - **(A) CNN baseline** (fundamentals)
  - **(B) MobileNetV2 transfer learning** (higher accuracy)
- **Experiment logging** (CSV) + saved **best checkpoint**
- **Evaluation script**

---

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate     # macOS/Linux
pip install -r requirements.txt
```

### Train (CNN baseline)
```bash
python -m tf_fundamentals.train --config configs/default.yaml --run_name cnn-baseline
```

### Train (MobileNetV2 transfer learning)
Edit `configs/default.yaml`:
```yaml
model:
  type: "mobilenetv2"
```
Then run:
```bash
python -m tf_fundamentals.train --config configs/default.yaml --run_name mobilenetv2
```

### Evaluate a saved checkpoint
```bash
python -m tf_fundamentals.eval --config configs/default.yaml --checkpoint checkpoints/<RUN_NAME>/best.keras
```

---

## Outputs

- `runs/<run_name>/train_log.csv`
- `checkpoints/<run_name>/best.keras`
- `artifacts/<run_name>/metrics.json`

---

## Repo structure

```
tensorflow-fundamentals-cifar10/
  configs/default.yaml
  src/tf_fundamentals/
    data.py
    model.py
    train.py
    eval.py
    utils.py
```

---

## License
MIT
