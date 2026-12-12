# SleepSQA

Benchmark construction, scoring, and comparison-model baselines. Run scripts with both code folders on the Python path:

```bash
export PYTHONPATH="$PWD/sleepcot:$PWD/sleepsqa"
```

| File | Content |
|---|---|
| `build_sqa.py` | Questions on 30-second windows: sleep staging, spindle, K complex, arousal |
| `build_more.py` | Questions on 60- and 90-second windows: arousal onset, duration, and count |
| `build_night.py` | Whole-night questions: sleep efficiency, REM latency, N3 share, wake after sleep onset |
| `render.py` | Waveform images for the vision-language models |
| `score.py` | Accuracy and macro-F1 by task and dataset |
| `neurolm.py`, `neurolm_eval.py` | NeuroLM fine-tuning baseline |
| `night_e2e.py` | Whole-night metrics from predicted stages |
| `run_api.py` | GPT and Claude on the waveform images |

See [the setup guide](../docs/setup.md) for the signal and question format.
