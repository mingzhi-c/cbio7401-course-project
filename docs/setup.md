# Setup and data contract

## Local checks

The rule-tool check needs Python 3.11+, NumPy, and SciPy. Adding PyTorch enables the small CPU model check. Both checks use synthetic input. They exercise the supplied implementation without the benchmark, tokenizer, or trained weights.

The dependency list in `requirements.txt` is derived from the source imports. It is a starting environment specification; the original H200 environment and its exact package versions were not included in the code handoff.

## Full training environment

The supplied training loop uses CUDA tensors, bfloat16 autocast, and a local tokenizer. The report specifies one NVIDIA H200, 20,000 steps, and a batch size of 256. Training uses the GPU and host memory to load the prepared signals and tokenized questions. Runtime and resource consumption should be measured on the target training machine.

The current source expects this external working directory:

```text
~/sleepsqa/
  tokenizer/              Original tokenizer files
  sqa/
    train_v2.jsonl        Mixed-task training questions with rule measurements
    test_v3.jsonl         Evaluation questions with rule measurements
    *.npy                 Signal arrays referenced by the question files
  runs/                   Checkpoints, TensorBoard logs, and predictions
```

Training/test prefixes and output folders can be overridden with `train=`, `test=`, and `out=`. The tokenizer location remains `~/sleepsqa/tokenizer` in the supplied training script. Keep the tokenizer used in the experiments: the model has a 151,936-token vocabulary, and answer scoring uses the option-letter token IDs.

## Benchmark integration

The `sleepsqa/` directory currently contains an integration note. Once the benchmark contribution is merged, use:

```bash
export PYTHONPATH="$PWD/sleepcot:$PWD/sleepsqa"
```

The current imports establish these interfaces:

| SleepCoT entry point | Companion interface |
|---|---|
| `train.py`, `check_rules.py` | `score.py`: `score(rows, predictions)` |
| `build_rules.py` | `build_sqa.py`: `ROOT` |
| Rule exploration scripts | `build_sqa.py`: `ROOT`, `EVENTS`, `load`, `extract` |
| `perturb.py` | `neurolm.py`: `NeuroLM`, `QUESTION`; prepared baseline weights |

Some exploration scripts also insert `~/sleepsqa/code` or `~/sleepsqa/ops` into the Python path. Those paths reflect the original experiment layout. The main training command above explicitly supplies both code folders.

## Signal and question format

Signals are NumPy arrays with shape **[N, 2, 100 × seconds]**, where `seconds` is 30, 60, or 90. The report describes central EEG, resampled to 100 Hz and band-pass filtered at 0.3–35 Hz. A missing second channel is represented by zeros. The rule tools consume amplitudes in microvolts; model standardization happens inside `SleepQA.forward`.

Each JSONL row used by `SQA` supplies:

| Field | Purpose |
|---|---|
| `id` | Identifier used to save and score predictions |
| `file` | `.npy` filename relative to the JSONL directory |
| `index` | Signal row in that file |
| `seconds` | Window length; training batches share a length |
| `task` | One of the seven names listed in `rules.TOOLS` |
| `question` | Multiple-choice prompt with parenthesized option letters |
| `answer` | Correct option letter, A–E |
| `label` | Class label used for balanced sampling |
| `rule` | Measurements in the current `rules.measure` schema |

Additional benchmark metadata should be retained for the companion scorer and dataset-specific analyses. Rule fields are `rhythm`, `power`, `slow_waves`, `spindles`, `k_complexes`, and `arousals`. The two slow-wave entries correspond to the 75 and 50 microvolt thresholds.

## Data and weights

The report draws on **HMC, SHHS, DREAMS, and ISRUC**. It describes 1,349,554 training questions and 1,600 test questions. Sleep-staging evaluation uses ISRUC and DREAMS, which contribute no staging examples to training; the other tasks use held-out recordings.

This repository contains the SleepCoT code and supporting documentation. The course report is submitted separately. Prepared EEG arrays, question files, tokenizers, and checkpoints are external inputs. Data acquisition, preprocessing, split construction, and the baseline setup will be documented with the SleepSQA contribution. Use each dataset's access process and terms when obtaining those inputs.
