# Timely and Stable Online Forecasting under Delayed Supervision

**Official implementation of Delay-Aware Triple-Stream Adaptation (DATS).**

This repository contains the anonymous implementation for **Timely and Stable
Online Forecasting under Delayed Supervision**. The proposed method, **DATS**, is a
model-agnostic online adaptation framework for multi-step time-series forecasting
under delayed supervision. In realistic streaming settings, an `H`-step forecast
cannot be fully evaluated until the future horizon has been observed. DATS is
designed for this setting: it separates fully resolved `H`-step supervision from
partial one-step feedback and avoids updating on unresolved future targets.

DATS combines three complementary streams:

- **Historical Stream**: maintains a bounded, regime-aware replay buffer and
  prioritizes prototypes with high recent error.
- **Future Stream**: learns representation-level context residuals from resolved
  labels to compensate for supervision delay.
- **Present Stream**: arbitrates between the base and future-aware predictions
  using the earliest causal one-step feedback.

The framework is implemented as a configurable wrapper around multiple forecasting
backbones, including DLinear, FITS, FSNet, iTransformer, Non-stationary Transformer,
OneNet, and PatchTST.


## Repository Layout

```text
.
|-- config/
|   |-- data/              # Dataset settings
|   |-- model/             # Backbone and auxiliary model settings
|   |-- optimizer/         # Optimizer settings
|   `-- trainer/           # Training and online adaptation settings
|-- datasets/              # CSV datasets, not included
|-- exps/                  # Experiment outputs
|-- logs/                  # Runtime logs
|-- src/
|   |-- data/              # Data loading and preprocessing
|   |-- models/            # Forecasting backbones and DATS modules
|   |-- trainers/          # Batch, online, and three-stream trainers
|   |-- utils/             # Metrics, buffers, logging, and helpers
|   `-- main.py            # Main experiment entry
|-- run.py                 # DATS experiment launcher
`-- run_batch.py           # Batch-learning baseline launcher
```

## Environment

The code is implemented in Python and tested in a Linux GPU environment.

- Python: 3.10
- PyTorch: 2.3.0
- CUDA-capable GPU recommended

Install dependencies with:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Data Preparation

Download the benchmark datasets following the data preparation convention used by
[Autoformer](https://github.com/thuml/Autoformer), then place the CSV files under
`datasets/`. Dataset paths and feature dimensions are configured in:

```text
config/data/*.yaml
```

The provided configurations cover:

- ETTh2
- ETTm1
- Electricity
- Traffic
- Exchange
- Weather

## Running Experiments

Run DATS experiments with:

```bash
python run.py
```

Run batch-learning baselines with:

```bash
python run_batch.py
```

The launchers define the dataset list, prediction horizons, backbones, trainer
configuration, and optimizer configuration. For a single experiment, call the main
entry directly, for example:

```bash
python -u src/main.py \
  --data ETTh2 \
  --pred_len 48 \
  --itr 1 \
  --num_workers 0 \
  --y_model_main PatchTST \
  --y_model_gating GatingNet \
  --y_model_future FutureStream \
  --y_opt PatchTST/my_framework_opts_ETTh2 \
  --y_trainer_path three_stream \
  --y_trainer trainerMyFramework \
  --y_trainer_yaml PatchTST/ETTh2_trainerMyFramework \
  --comments DATS
```

Experiment outputs are saved under timestamped folders in `exps/`, including
metrics, predictions, ground truth values, and checkpoints.

## Configuration

DATS is configuration-driven. The main entry merges four types of YAML files:

- `config/data/{dataset}.yaml`
- `config/model/{model}.yaml`
- `config/optimizer/{optimizer_setting}.yaml`
- `config/trainer/{trainer_setting}.yaml`

The three-stream trainer is implemented in:

```text
src/trainers/three_stream/trainerMyFramework.py
```

The auxiliary DATS modules are implemented in:

```text
src/models/FutureStream.py
src/models/GatingNet.py
```

## Acknowledgements

This repository builds on code and datasets from the following projects:

- [Autoformer](https://github.com/thuml/Autoformer)
- [DLinear](https://github.com/vivva/DLinear)
- [FITS](https://github.com/VEWOXIC/FITS)
- [FSNet](https://github.com/salesforce/fsnet)
- [iTransformer](https://github.com/thuml/iTransformer)
- [Non-stationary Transformer](https://github.com/thuml/Nonstationary_Transformers)
- [OneNet](https://github.com/yfzhang114/OneNet)
- [PatchTST](https://github.com/yuqinie98/PatchTST)
- [DSOF](https://github.com/yyalau/iclr2025_dsof)
