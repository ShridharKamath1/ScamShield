# ScamShield Exploration & Reproducibility

For full reproducibility, dataset inspection, training, threshold tuning, and evaluation are implemented as scriptable Python modules rather than fragile manual notebook state:

```bash
# 1. Inspect and prepare dataset splits (leakage-safe grouped stratification)
python -m backend.ml_engine.dataset --augment

# 2. Train baseline pure-UCI models and persist metrics
python -m backend.ml_engine.train

# 3. Train augmented models (UCI + curated modern smishing/OTP/delivery samples)
python -m backend.ml_engine.train --augment
```

Generated artifacts:
- `data/processed/dataset_summary.json` — SHA-256 checksum, duplicate/near-duplicate audit, split counts
- `data/processed/train.csv`, `val.csv`, `test.csv` — leakage-safe grouped stratified splits
- `models/baseline_uci_metrics.json` — pure-UCI baseline metrics
- `models/evaluation_metrics.json` — full comparison metrics, confusion matrices, ROC/PR curves, threshold trade-offs
- `models/model_metadata.json` — deployed artifact metadata
