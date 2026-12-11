"""Exercise rule tools and a small CPU model using synthetic signals."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sleepcot"))
import rules


def signal(seconds):
    time = np.arange(seconds * 100) / 100
    rng = np.random.default_rng(42)
    wave = 45 * np.sin(2 * np.pi * time)
    wave += 18 * np.sin(2 * np.pi * 13 * time) * np.exp(-((time - 18) / .5) ** 2)
    return np.stack([wave + rng.normal(0, 3, len(time)), np.zeros_like(wave)]).astype(np.float32)


def check_rules():
    for seconds in (30, 60, 90):
        measured = rules.measure(signal(seconds))
        assert set(measured) == set(rules.TOOLS["sleep_staging"])
        for name in ("rhythm", "power"):
            values = np.array(list(measured[name].values()))
            assert np.isfinite(values).all() and (values >= 0).all()
            assert abs(values.sum() - 1) <= .05
        assert np.isfinite(measured["slow_waves"]).all()
        for name in ("spindles", "k_complexes", "arousals"):
            events = np.asarray(measured[name], dtype=float).reshape(-1, 2)
            assert np.isfinite(events).all()
        for task in rules.TOOLS:
            assert rules.describe(measured, task).strip()
    print("PASS: current rule schema, finite measurements, and descriptions for all seven tasks")


def check_model():
    import torch
    from model import Config, SleepQA

    torch.manual_seed(42)
    torch.set_num_threads(2)
    cfg = Config(dim=32, hidden_dim=96, n_layers=2, head_dim=8,
                 num_key_value_heads=2, vocab_size=128)
    model = SleepQA(cfg).eval()
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    assert model.head.weight is model.embedding.weight
    for seconds in (30, 60, 90):
        eeg = torch.from_numpy(signal(seconds))[None]
        hidden = model(eeg, ids)
        assert hidden.shape == (1, 6, cfg.dim)
        assert torch.isfinite(hidden).all()
        changed = ids.clone()
        changed[:, 3:] = torch.tensor([9, 10, 11])
        with torch.no_grad():
            torch.testing.assert_close(hidden[:, :3], model(eeg, changed)[:, :3], atol=1e-5, rtol=1e-5)
    model.head(hidden).square().mean().backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    print("PASS: CPU forward/backward, tied weights, and causal attention at 30/60/90 s")
    print(f"PyTorch {torch.__version__}; reduced, randomly initialized model used for this check")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rules-only", action="store_true")
    args = parser.parse_args()
    check_rules()
    if not args.rules_only:
        check_model()
