# SleepSQA integration

This directory is reserved for Jierui Qu's benchmark and baseline contribution.

The initial contribution contains Mingzhi Chen's SleepCoT source under `sleepcot/`. Full training will import the companion `score` module, rule-target construction uses `build_sqa`, and the robustness comparison uses `neurolm`.

Merge the benchmark code here while keeping these module interfaces available through:

```bash
export PYTHONPATH="$PWD/sleepcot:$PWD/sleepsqa"
```

See [the setup guide](../docs/setup.md) for the signal/question contract and [CONTRIBUTING.md](../CONTRIBUTING.md) for integration checks. Dataset acquisition instructions, tokenizer provenance, prepared split manifests, and the baseline environment belong with that contribution.
