import json
import os
import sys
from multiprocessing import Pool

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt
from tqdm import tqdm

from rules import measure, rate

ROOT = os.path.expanduser("~/sleepsqa/")
DATA = ROOT + "data/"
EPOCH = 30
MARGIN = 5
FILTER = butter(4, (0.3, 35), "bandpass", fs=rate, output="sos")
LETTERS = "ABCDE"
STAGES = ["Wake", "Non-REM Stage 1", "Non-REM Stage 2", "Non-REM Stage 3", "Rapid Eye Movement"]
OPTIONS = {"sleep_staging": STAGES, "spindle": ["Yes", "No"], "k_complex": ["Yes", "No"], "arousal": ["Yes", "No"]}
QUESTIONS = {
    "sleep_staging": "Which sleep stage does this signal belong to?",
    "spindle": "Does this signal contain a sleep spindle?",
    "k_complex": "Does this signal contain a K complex?",
    "arousal": "Does this signal contain an arousal?",
}
EVENTS = {"DatabaseSpindles": "spindle", "DatabaseKcomplexes": "k_complex"}
QUOTA = {"sleep_staging": 50, "spindle": 75, "k_complex": 75, "arousal": 100}
TEST_EXCERPTS = 3
TEST_SHHS = 100


def load(name, limit=None):
    with open(f"{DATA}{name}/meta.jsonl") as file:
        return [json.loads(line) for line, _ in zip(file, range(limit or 10 ** 9))]


def central(record):
    return [name for name in record["channel_names"] if "-" in name and any(site in name for site in ("C3", "C4", "CZ"))]


def staging_items(record):
    labels = record["label"]
    if isinstance(labels[0], list):
        labels = [a if a == b else None for a, b in zip(*labels)]
    seconds = record["shape"][0] / record["sampling_rate"]
    per = EPOCH // round(seconds / len(labels))
    labels = [labels[per * i] if len(set(labels[per * i:per * (i + 1)])) == 1 else None for i in range(int(seconds) // EPOCH)]
    return [(EPOCH * i, "sleep_staging", STAGES[label]) for i, label in enumerate(labels) if label in range(5)]


def staging(name, records):
    return [(name, record, central(record), item) for record in records if central(record) for item in staging_items(record)]


def event_items(record, task):
    spans = [(event["start_sec"], event["end_sec"]) for scorer in record["task_meta"]["annotator_events"].values() for event in scorer]
    items = []
    for start in range(0, int(record["shape"][0] / record["sampling_rate"]) - EPOCH + 1, EPOCH // 2):
        inside = any(start <= a and b <= start + EPOCH for a, b in spans)
        if inside or not any(a < start + EPOCH and b > start for a, b in spans):
            items.append((start, task, "Yes" if inside else "No"))
    return items


def arousal_items(record, events, rng):
    spans = [(event["Start"], event["Start"] + event["Duration"]) for event in events if "rousal" in event["EventConcept"]]
    yes, no = [], []
    for start, _, stage in staging_items(record):
        if stage != "Wake":
            if any(start + 10 <= a <= start + EPOCH - 3 for a, b in spans):
                yes.append((start, "arousal", "Yes"))
            elif not any(a < start + EPOCH and b > start for a, b in spans):
                no.append((start, "arousal", "No"))
    return yes + [no[i] for i in rng.choice(len(no), min(len(yes), len(no)), replace=False)]


def candidates(split, n_train, rng):
    test = split == "test"
    found = []
    if test:
        found += staging("ISRUC", load("ISRUC")) + staging("Dreams", load("Dreams"))
    else:
        found += staging("HMC", load("HMC"))
    for name, task in EVENTS.items():
        records = load(name)
        for record in records[:TEST_EXCERPTS] if test else records[TEST_EXCERPTS:]:
            channel = next(iter(record["task_meta"]["annotator_events"].values()))[0]["channel"]
            found += [(name, record, [channel], item) for item in event_items(record, task)]
    size = os.path.getsize(DATA + "SHHS/data-000000.bin")
    records = [record for record in load("SHHS", TEST_SHHS + n_train) if record["offset"] + record["nbytes"] <= size]
    scored = {record["subject_id"]: record for record in load("SHHS1_events", TEST_SHHS + n_train + 1)[1:]}
    for record in records[:TEST_SHHS] if test else records[TEST_SHHS:]:
        events = scored[record["subject_id"]]
        assert events["shape"][0] == record["shape"][0]
        found += [("SHHS", record, central(record), item) for item in arousal_items(record, events["task_meta"]["events"], rng)]
    if not test:
        found += staging("SHHS", records[TEST_SHHS:])
    return found


def sample(found, rng):
    strata = {}
    for candidate in found:
        strata.setdefault((candidate[0], *candidate[3][1:]), []).append(candidate)
    return [group[i] for (_, task, _), group in strata.items() for i in rng.choice(len(group), min(QUOTA[task] * 11 // 10, len(group)), replace=False)]


def extract(job):
    name, record, channels, items = job
    data = np.memmap(f"{DATA}{name}/{record['shard_id']}", "<f2", "r", record["offset"], tuple(record["shape"]))
    columns = [record["channel_names"].index(channel) for channel in channels]
    native = int(record["sampling_rate"])
    signals, rows = [], []
    for start, task, label in items:
        first = max((start - MARGIN) * native, 0)
        x = data[first:(start + EPOCH + MARGIN) * native, columns].astype(np.float32).T
        if not np.isfinite(x).all() or not (np.ptp(x[:, start * native - first:][:, :EPOCH * native], 1) > 0).all():
            continue
        x = sosfiltfilt(FILTER, resample_poly(x, rate, native, axis=1), axis=1)
        signal = np.zeros((2, EPOCH * rate), np.float16)
        signal[:len(columns)] = x[:, (start * native - first) * rate // native:][:, :EPOCH * rate].clip(-30000, 30000)
        rule = measure(signal.astype(np.float32))
        signals.append(signal)
        rows.append({"task": task, "dataset": name, "subject_id": record["subject_id"], "start_sec": start, "channels": channels, "label": label, "rule": rule})
    return signals, rows


def main(split, n_train=0):
    rng = np.random.default_rng(0)
    found = candidates(split, n_train, rng)
    if split == "test":
        found = sample(found, rng)
    jobs = {}
    for name, record, channels, item in found:
        jobs.setdefault((name, record["offset"]), (name, {key: value for key, value in record.items() if key != "label" and key != "task_meta"}, channels, []))[3].append(item)
    signals = np.lib.format.open_memmap(f"{ROOT}sqa/{split}.npy", "w+", np.float16, (len(found), 2, EPOCH * rate))
    rows, counts = [], {}
    with Pool(64) as pool:
        for windows, records in tqdm(pool.imap(extract, jobs.values()), total=len(jobs)):
            for window, row in zip(windows, records):
                stratum = (row["dataset"], row["task"], row["label"])
                counts[stratum] = counts.get(stratum, 0) + 1
                if split == "test" and counts[stratum] > QUOTA[row["task"]]:
                    continue
                options = OPTIONS[row["task"]] if split == "test" else list(rng.permutation(OPTIONS[row["task"]]))
                row["question"] = QUESTIONS[row["task"]] + " Options: " + " ".join(f"({letter}){option}" for letter, option in zip(LETTERS, options))
                row["answer"] = LETTERS[options.index(row["label"])]
                signals[len(rows)] = window
                rows.append({"id": f"{split}_{len(rows):07d}", "index": len(rows), **row})
    signals.flush()
    if split == "test":
        kept = np.array(signals[:len(rows)])
        del signals
        np.save(f"{ROOT}sqa/test.npy", kept)
    with open(f"{ROOT}sqa/{split}.jsonl", "w") as file:
        file.writelines(json.dumps(row) + "\n" for row in rows)
    for stratum, count in sorted(counts.items()):
        print(*stratum, count)
    print("rows", len(rows))


if __name__ == "__main__":
    os.makedirs(ROOT + "sqa", exist_ok=True)
    main(sys.argv[1], *map(int, sys.argv[2:]))
