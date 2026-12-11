# Experiments

Settings and headline outcomes below follow the course project report. The commands map the report's comparisons to the supplied SleepCoT training arguments.

## Three ways to use measurements

Run these after completing `setup.md` and adding the benchmark contribution. Each command uses a separate output directory.

```bash
export PYTHONPATH="$PWD/sleepcot:$PWD/sleepsqa"

# SleepCoT: generate measurements, then score the answer candidates.
python sleepcot/train.py think=1 evidence=1 evidence_rate=0.5 balance=1 \
  out="$HOME/sleepsqa/runs/think_v2"

# Measurements supplied as input.
python sleepcot/train.py think=0 evidence=1 evidence_rate=1 balance=1 \
  out="$HOME/sleepsqa/runs/rules_input"

# Direct answers from the signal and question.
python sleepcot/train.py think=0 evidence=0 balance=1 \
  out="$HOME/sleepsqa/runs/no_rules"
```

With `think=1`, the training loss combines the answer loss with the measurement-token loss, weighted by `exp(-answer_loss.detach()/5)`. The `generated` evaluation greedily writes measurements, then scores the allowed option-letter tokens. The script also logs `evidence0` and `evidence1` evaluation conditions; the report's main SleepCoT result refers to generated measurements.

`evidence_rate=0.5` retains measurement supervision for a fixed random half of the training rows. `balance=1` samples tasks in proportion to the square root of their sizes and balances classes within tasks. The original loop seeds sampling and initialization with 42.

## Model and optimization

| Setting | Value |
|---|---|
| Decoder layers / width | 12 / 768 |
| Parameters | 199,461,120 in the supplied default configuration |
| EEG patches | 0.5 s at 100 Hz, per channel |
| Signal positions | Learned channel and time embeddings |
| Attention | Causal, with rotary position encoding |
| Output head | Tied to the text embedding |
| Training steps / batch size | 20,000 / 256 |
| Learning rate / warm-up | 2 × 10⁻⁴ / 1,000 steps |
| Final learning-rate decay | Last 10% of steps |
| Optimizer | AdamW; weight decay 0.1 on selected matrix parameters |
| Precision / reported hardware | bfloat16 / one NVIDIA H200 |

The embedding shared with the output head and one-dimensional parameters use zero weight decay in the supplied code. Input channels are standardized inside the model; two-channel recordings are augmented by swapping channels and dropping the second channel.

## Seven tasks

| Task | Window | Test questions | Test source |
|---|---:|---:|---|
| Sleep staging | 30 s | 500 | ISRUC, DREAMS |
| Spindle detection | 30 s | 150 | DREAMS |
| K-complex detection | 30 s | 150 | DREAMS |
| Arousal detection | 30 s | 200 | SHHS |
| Arousal onset | 60 s | 200 | SHHS |
| Arousal duration | 60 s | 200 | SHHS |
| Arousal count | 90 s | 200 | SHHS |

## Outputs and reported evaluation

Every evaluation writes `predictions_<condition>_stepXXXXXX.jsonl`, with an ID and predicted option for each question. The training loop calls the companion scorer and saves TensorBoard logs. `model.pt` is updated at evaluation steps and stores the latest model state.

The report averages the evaluations at steps 12,000, 14,000, 16,000, 18,000, and 20,000. Its 95% intervals bootstrap questions; staging additionally uses Cohen's kappa and spindle detection uses macro-F1. Full figure-generation and experiment-result aggregation scripts are outside this initial source contribution.

## Additional analyses

- `spectrum=1`: append log-magnitude FFT features to each signal patch.
- `signal=0`: zero the signal input; combine with the intended measurement-input setting for a rules-only ablation.
- `perturb.py`: amplitude scaling, added noise, and channel removal, comparing SleepCoT with NeuroLM. This script requires both trained models and prepared test files. It creates temporary perturbed arrays in the external data directory, then removes those arrays after evaluation.
- `audit_rules.py`, `rules_check.py`, and `detect_check.py`: exploration of measurement definitions and detectors against annotations. These use the original experiment workspace and, in parts, earlier rule schemas; see the code guide before running them.

All ten supplied source files remain unchanged in this contribution. Historical exploration is retained as research provenance alongside the current model and rule implementation.
