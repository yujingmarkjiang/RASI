# RASI

**Randomisation-Anchored Self-Improvement** is a Python toolkit for updating trajectory models while tracking how well they predict differences between treatments.

RASI trains a baseline on recorded data. At each round, five models identify treatment comparisons with high disagreement. The controller retrieves trajectories from comparable participants, filters proposals against reference contrasts, and fits a candidate. Both models then score the same reserved participants. The candidate replaces the incumbent only when its reduction in mean absolute contrast error exceeds one paired bootstrap standard error. Ties keep the incumbent.

## Quick start

Use Python 3.10 or newer. From the repository root, install the package and run the included contrast example on CPU.

```bash
python -m pip install -e .
rasi prepare --cohort data/e1_qt_cohort.csv --output prepared.json
rasi validate --data prepared.json
rasi train --data prepared.json --config configs/linear_cpu.json --output runs/example
rasi infer --checkpoint runs/example/accepted.json --data prepared.json
```

The example contains precomputed contrasts. It cannot recover the original outcome trajectories. Inference reads the targets declared in the prepared dataset. To supply new targets, use `rasi infer --checkpoint runs/example/accepted.json --queries queries.json`.

## Choose a model

| Model | Presets | Use |
| --- | --- | --- |
| Linear | `linear-cpu`, `linear-native` | Regularised treatment and time effects with NumPy or the optional C++ solver |
| GRU | `gru-cpu`, `gru-cuda` | Compact recurrent trajectories |
| LSTM | `lstm-cpu`, `lstm-cuda` | Recurrent trajectories with a separate memory state |
| Transformer | `transformer-cpu`, `transformer-cuda` | Causal attention over earlier predictions, timestamps and covariates |

Neural models require PyTorch and a separate visible validation set. Choose a preset and generate an editable configuration.

```bash
python -m pip install -e '.[neural]'
rasi init-config --preset lstm-cpu --output model.json
rasi doctor --config model.json --strict
rasi train --config model.json --data prepared.json --output runs/lstm
```

CUDA presets require a CUDA-capable PyTorch installation. For the optional CPU solver, run `make native` before selecting `linear-native`.

## Inspect a run

- `base.json` stores the original model. `accepted.json` stores the last model that passed the gate, or the baseline if none passed.
- `events.jsonl` records allocations, retrieval decisions, audit margins and rejection reasons.
- `selection.json` records the settings selected on visible data. To resume an interrupted run, repeat its training command with `--resume` and the same inputs.

Keep participant records, checkpoints and logs private. The default audit allows reuse across rounds. Repeated selection can bias audit estimates, so reserve an independent evaluation set for final reporting. This research software does not establish clinical benefit or safety.

## Documentation

[Data format](docs/DATA_FORMAT.md) · [Configuration](docs/CONFIGURATION.md) · [Method](docs/METHOD.md) · [Model adapters](docs/ADAPTERS.md) · [Comparing runs](docs/analysis.md) · [Engineering checks](docs/TESTING.md)
