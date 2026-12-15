# Compare matched training runs

Use one CSV row per setting, condition, seed and round. The required header is `env,condition,seed,round,cci,accepted`. Use integer seeds, finite scores and literal `True` or `False` flags. Each setting and seed must include five conditions with the same contiguous rounds, starting at an accepted round zero.

| Condition | Meaning |
|---|---|
| replace | Standard replacement |
| verifier | Verification only |
| anchor | Anchoring only |
| gate | Release gate only |
| full | Full RASI |

```bash
python -m rasi.analysis results.csv --horizon 10 --floor -0.5 > comparison.json
```

Choose a common horizon reached by every run. Setting names are preserved by default. Use `--historical-aliases` only for older exports using the original cohort labels.

The output compares raw endpoints, changes from each run's baseline, changes through the common horizon and the last accepted change. The paired advantage subtracts the full RASI change from the standard replacement change. Positive values favour RASI. Each pair represents a matched training run.

The sensitivity calculation allows every full-model endpoint exactly equal to the specified floor to vary arbitrarily while keeping all other observations fixed. It reports bounds for the pooled median advantage and the median setting-level gap against the stronger single rule. A null bound is unbounded. The median outside the floor is null when no unaffected pairs remain.

## Monitor one trajectory

```python
from rasi.analysis import cci, monitoring

losses = [1.0, 2.5, 3.0, 4.0]
summary = monitoring(cci(loss, losses[0], phi=2.87) for loss in losses)
```

Keep the normalisation scale fixed across rounds. An alert occurs above 0.5 and a crossing occurs at or above 1. Report non-crossing runs separately from lead times. These thresholds describe changes in the score and do not establish a clinical decision rule.
