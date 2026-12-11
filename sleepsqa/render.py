import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

rate = 100
SPAN = 150
ROW = 30


def render(signal, channels, path):
    time = np.arange(signal.shape[1]) / rate
    starts = range(0, signal.shape[1] // rate, ROW)
    figure, axes = plt.subplots(len(starts) * len(channels), 1, figsize=(16, 2.6 * len(starts) * len(channels)), squeeze=False)
    for i, start in enumerate(starts):
        for axis, trace, channel in zip(axes[i * len(channels):, 0], signal, channels):
            axis.plot(time, trace.clip(-SPAN, SPAN), color="#1f3a6e", linewidth=0.7)
            axis.set_ylim(-SPAN, SPAN)
            axis.set_yticks([-75, 0, 75])
            axis.set_ylabel(f"{channel} (uV)")
            axis.set_xticks(range(start, start + ROW + 1, 5))
            axis.set_xticks(range(start, start + ROW + 1), minor=True)
            axis.grid(which="both", axis="x", color="#cccccc", linewidth=0.4)
            axis.axhline(37.5, color="#999999", linewidth=0.4, linestyle="--")
            axis.axhline(-37.5, color="#999999", linewidth=0.4, linestyle="--")
            axis.set_xlim(start, start + ROW)
    axes[-1, 0].set_xlabel("Time (s)")
    figure.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    folder = sys.argv[1]
    os.makedirs(folder + "/images", exist_ok=True)
    signals = {}
    with open(folder + "/test.jsonl") as file:
        for row in map(json.loads, file):
            if not os.path.exists(f"{folder}/images/{row['id']}.png"):
                signals.setdefault(row["file"], np.load(f"{folder}/{row['file']}", mmap_mode="r"))
                render(signals[row["file"]][row["index"]].astype(np.float32), row["channels"], f"{folder}/images/{row['id']}.png")
