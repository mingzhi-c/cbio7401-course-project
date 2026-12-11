# Code guide

## Main workflow

| File | Role |
|---|---|
| `model.py` | `Config` and `SleepQA`: signal patches, channel/time embeddings, causal decoder, tied token head |
| `rules.py` | Current measurement implementation and task-specific text templates |
| `build_rules.py` | Attaches measured rule fields to prepared benchmark questions; imports the benchmark root |
| `train.py` | Data loading, mixed-length sampling, measurement supervision, generation, and candidate scoring |
| `perturb.py` | Checkpoint-based robustness comparisons with NeuroLM |

The model's Python class is named `SleepQA` in the supplied implementation; SleepCoT is the project and method name. The local quick checks import `model.py` and `rules.py` directly.

## Exploration preserved from the handoff

| File | Reading / execution notes |
|---|---|
| `check_rules.py` | Summarizes an earlier rule JSON schema (`amplitude`, `slow_wave_activity`, `frequency_shifts`); current `rules.py` uses `slow_waves` and `arousals` |
| `audit_rules.py` | Explores band-power, slow-wave, and spindle variants using older prepared records and the original workspace |
| `rules_check.py` | Compares older stored rule features with newly computed ones |
| `detect_v2.py` | Alternative event detectors; its pairs represent onset/end, while current rule output pairs can represent onset/duration or onset/amplitude |
| `detect_check.py` | Compares detector variants and annotators; expects the historical data and metadata layout |

These scripts explain the development and ablation work. The default local check uses the current `rules.py`, without importing scripts that execute data processing at module scope.

## Source preservation

`source-manifest.json` lists the SHA-256 of each original Python file from `sleepcot.zip`. Documentation, the local checks, and the CI workflow are additions around that snapshot. No training, measurement, or evaluation algorithm was modified during repository preparation.

The overview figure is supplied by the authors; the course report is submitted separately. Numerical results in the README are taken from the report rather than from the local synthetic checks.
