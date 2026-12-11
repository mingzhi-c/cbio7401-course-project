import json

import numpy as np

from build_sqa import EPOCH, LETTERS, ROOT, STAGES, TEST_SHHS, load, staging_items

FIRST_ID = 1600
QUOTA = 50
SYMBOLS = "W123R"
INTRO = "This is the hypnogram of one night, one character per 30-second epoch (W wake, 1 N1, 2 N2, 3 N3, R REM): {night} "
TASKS = {
    "sleep_efficiency": ("What is the sleep efficiency, the percentage of all epochs that are scored as sleep?", "%", 1),
    "rem_latency": ("What is the REM latency, the time from the first sleep epoch to the first REM epoch?", " min", 5),
    "n3_percentage": ("What percentage of the sleep epochs is N3?", "%", 1),
    "wake_after_sleep_onset": ("How many minutes of wake are there after the first sleep epoch?", " min", 5),
}


def metrics(night):
    asleep = night != 0
    onset, rem = asleep.argmax(), np.flatnonzero(night == 4)
    return {
        "sleep_efficiency": 100 * asleep.mean(),
        "rem_latency": (rem[0] - onset) * EPOCH / 60 if len(rem) else np.nan,
        "n3_percentage": 100 * (night == 3).sum() / asleep.sum(),
        "wake_after_sleep_onset": (~asleep[onset:]).sum() * EPOCH / 60,
    }


def explain(night):
    counts = np.bincount(night, minlength=5)
    onset = (night != 0).argmax()
    return f"Epochs: {len(night)} in total, " + ", ".join(f"{symbol} {count}" for symbol, count in zip(SYMBOLS, counts)) + f". First sleep epoch: {onset + 1}. First REM epoch: {np.flatnonzero(night == 4)[0] + 1}. Wake epochs after the first sleep epoch: {(night[onset:] == 0).sum()}. " + " ".join(f"{task} = {value:.1f}." for task, value in metrics(night).items())


if __name__ == "__main__":
    rng = np.random.default_rng(3)
    nights = {}
    for record in load("SHHS", TEST_SHHS):
        stages = [STAGES.index(stage) for _, _, stage in staging_items(record)]
        if len(stages) == int(record["shape"][0] / record["sampling_rate"]) // EPOCH and 4 in stages:
            nights[record["subject_id"]] = np.array(stages)
    rows = []
    for task, (question, unit, step) in TASKS.items():
        values = {subject: metrics(night)[task] for subject, night in nights.items()}
        edges = np.unique(np.round(np.quantile(list(values.values()), (0.25, 0.5, 0.75)) / step) * step)
        options = [f"below {edges[0]:g}{unit}"] + [f"{low:g} to {high:g}{unit}" for low, high in zip(edges[:-1], edges[1:])] + [f"{edges[-1]:g}{unit} or more"]
        clear = [subject for subject, value in values.items() if abs(value - edges).min() >= step / 2]
        for subject in sorted(rng.permutation(clear)[:QUOTA].tolist()):
            night, label = nights[subject], int(np.digitize(values[subject], edges))
            rows.append({"id": f"test_{FIRST_ID + len(rows):07d}", "task": task, "dataset": "SHHS", "subject_id": subject, "seconds": len(night) * EPOCH, "label": options[label], "detail": {"value": round(float(values[subject]), 2), "explanation": explain(night)}, "question": INTRO.format(night="".join(SYMBOLS[stage] for stage in night)) + question + " Options: " + " ".join(f"({letter}){option}" for letter, option in zip(LETTERS, options)), "answer": LETTERS[label]})
        print(task, "nights", len(values), "edges", edges.tolist(), "kept", sum(row["task"] == task for row in rows), "answers", np.bincount([LETTERS.index(row["answer"]) for row in rows if row["task"] == task]).tolist())
    with open(ROOT + "sqa/test_night.jsonl", "w") as file:
        file.writelines(json.dumps(row) + "\n" for row in rows)
    print("rows", len(rows), "nights", len(nights), "epochs per night", int(np.median([len(night) for night in nights.values()])))
