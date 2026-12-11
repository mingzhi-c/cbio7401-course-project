# CBIO7401 Course Project

**Deep Learning in Biomedical and Personalized Medicine**

### SleepCoT: Measuring Before Answering for Verifiable Sleep EEG Analysis

**Mingzhi Chen · Jierui Qu**<br>
Mohamed bin Zayed University of Artificial Intelligence

[Getting started](#getting-started) · [Experiments](docs/experiments.md) · [Code guide](docs/code-guide.md)

SleepCoT answers questions about sleep EEG by **writing signal measurements before choosing an answer**. Executable scoring rules supply the measurement targets during training; the model learns to generate those measurements from the EEG and the question at inference.

The model is a 199M-parameter causal Transformer trained from scratch. Its companion benchmark, **SleepSQA**, covers sleep staging, event detection, and event timing and counting across four datasets.

![SleepCoT overview: EEG and a question enter a causal Transformer, which generates rule measurements and then an answer. Rule code and expert labels provide training targets. An annotated EEG example and the seven SleepSQA tasks appear below.](assets/overview.png)

*SleepCoT method overview. Scoring rules turn the signal into measurable supervision; the model learns the sequence EEG → measurements → answer.*

## Reported results

| Model | Overall accuracy |
|:--|--:|
| **SleepCoT** | **71.8%** |
| NeuroLM | 55.1% |
| GPT | 52.6% |
| Claude | 50.8% |

Results are transcribed from the course project report (Section 4.1): 1,600 test questions across seven tasks. For the trained models, the report averages the last five evaluations, from 12,000 to 20,000 training steps. These are the reported experimental results; the local checks below exercise the code on synthetic inputs.

The report also studies **rules as input versus output supervision**, agreement between generated and computed measurements, longer signal windows, and amplitude rescaling. See [experiment settings](docs/experiments.md).

## What is included

This initial code contribution contains Mingzhi Chen's **SleepCoT model, measurement tools, training loop, and exploration and ablation scripts**. The `sleepsqa/` directory is reserved for Jierui Qu's benchmark and baseline contribution.

| Component | Location |
|:--|:--|
| Causal signal-language Transformer | [`sleepcot/model.py`](sleepcot/model.py) |
| Executable measurements and text descriptions | [`sleepcot/rules.py`](sleepcot/rules.py) |
| Training, candidate scoring, and measurement generation | [`sleepcot/train.py`](sleepcot/train.py) |
| Rule-target construction | [`sleepcot/build_rules.py`](sleepcot/build_rules.py) |
| Perturbations and rule exploration | [`Code guide`](docs/code-guide.md) |
| Benchmark integration | [`sleepsqa/`](sleepsqa/README.md) |

## Getting started

### Check the measurement tools on a laptop

From the repository root, with Python 3.11 or newer:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy
python tools/smoke_check.py --rules-only
```

This uses synthetic EEG to check finite measurements, event-array shapes, and text descriptions for all seven tasks. It downloads no EEG data or model weights.

To also check a small CPU instance of the Transformer:

```bash
python -m pip install torch
python tools/smoke_check.py
```

The model check covers 30, 60, and 90 s inputs, a backward pass, tied embeddings, and causal attention. It uses randomly initialized weights and a reduced architecture.

### Run the research experiments

The training scripts target **Linux with an NVIDIA CUDA GPU**. The report used one H200, bfloat16 precision, and a batch size of 256. Full training additionally requires the SleepSQA contribution, prepared signal/question files, and the original tokenizer. Follow the [setup and data contract](docs/setup.md) before running:

```bash
python -m pip install -r requirements.txt
PYTHONPATH="$PWD/sleepcot:$PWD/sleepsqa" python sleepcot/train.py \
  think=1 evidence=1 evidence_rate=0.5 balance=1 \
  out="$HOME/sleepsqa/runs/think_v2"
```

Each run saves TensorBoard logs, answer predictions, and `model.pt`. The [experiment guide](docs/experiments.md) maps the main comparison and ablations to their command-line options.

## Repository layout

```text
sleepcot/              Model, training, rule tools, and exploratory scripts
sleepsqa/              Integration point for the benchmark contribution
assets/overview.png   Method overview from the report
docs/                 Setup, experiments, and code guide
tools/smoke_check.py   Lightweight local checks
.github/workflows/    Lightweight code-check workflow
```

The ten original SleepCoT source files are preserved byte-for-byte. [`docs/source-manifest.json`](docs/source-manifest.json) records their checksums. The [code guide](docs/code-guide.md) identifies the main workflow and historical exploration scripts that use earlier rule schemas. CI is configured for syntax and rule-tool checks; full GPU experiments are run separately.

## Collaboration

| Contributor | Project responsibility |
|:--|:--|
| **Mingzhi Chen** | SleepCoT model; rule tools; exploration and ablation experiments |
| **Jierui Qu** | SleepSQA benchmark; evaluation of comparison models |

The source handoff records this division of work. See [CONTRIBUTING.md](CONTRIBUTING.md) for the small-PR workflow and the benchmark integration steps.

## Citation and reuse

Project citation metadata is available in [`CITATION.bib`](CITATION.bib). Dataset names and their role in the experiments are documented in [the setup guide](docs/setup.md).

A reuse license has not yet been specified for this repository. Data and third-party checkpoints retain their providers' terms; they are supplied separately. See [LICENSES.md](LICENSES.md).
