import json
import os
import sys
from collections import Counter
from multiprocessing import Pool

import numpy as np
from scipy.signal import resample_poly, sosfiltfilt
from tqdm import tqdm

from build_sqa import DATA, FILTER, LETTERS, MARGIN, ROOT, TEST_SHHS, central, load, staging_items
from rules import rate

FIRST_ID = 1000
TASKS = {
    "arousal_onset": ("This signal contains one arousal. In which part of the signal does it begin?", ["10-20 s", "20-30 s", "30-40 s", "40-50 s", "50-60 s"], 60, 40),
    "arousal_duration": ("This signal contains one arousal. How long does it last?", ["3 to 5 seconds", "5 to 10 seconds", "10 to 15 seconds", "longer than 15 seconds"], 60, 50),
    "arousal_count": ("How many arousals does this signal contain?", ["0", "1", "2", "3 or more"], 90, 50),
}


def cut(record, channels, start, seconds):
    data = np.memmap(f"{DATA}SHHS/{record['shard_id']}", "<f2", "r", record["offset"], tuple(record["shape"]))
    native = int(record["sampling_rate"])
    columns = [record["channel_names"].index(channel) for channel in channels]
    first = max((start - MARGIN) * native, 0)
    x = data[first:(start + seconds + MARGIN) * native, columns].astype(np.float32).T
    x = sosfiltfilt(FILTER, resample_poly(x, rate, native, axis=1), axis=1)
    return x[:, (start * native - first) * rate // native:][:, :seconds * rate].clip(-30000, 30000).astype(np.float16)


def candidates(record, events, rng):
    spans = sorted((event["Start"], event["Start"] + event["Duration"]) for event in events if "rousal" in event["EventConcept"])
    asleep = {start for start, _, stage in staging_items(record) if stage != "Wake"}
    total = int(record["shape"][0] / record["sampling_rate"])
    inside = lambda start, seconds: [(a - start, b - start) for a, b in spans if a < start + seconds and b > start]
    found = []
    for a, b in spans:
        if int(a // 30) * 30 in asleep and int((a - 10) // 30) * 30 in asleep:
            start = int(a - rng.uniform(10.5, 57))
            onset = a - start
            if 0 <= start <= total - 60 and len(inside(start, 60)) == 1 and 10 <= onset <= 57 and 1 <= onset % 10 <= 9:
                found.append(("arousal_onset", int(onset // 10) - 1, start, {"onset": round(onset, 1), "duration": round(b - a, 1)}))
            duration = b - a
            if 3 <= duration <= 40 and min(abs(duration - edge) for edge in (5, 10, 15)) >= 0.5:
                start = int(a - rng.uniform(10.5, 58 - duration))
                if 0 <= start <= total - 60 and len(inside(start, 60)) == 1 and a - start >= 10 and b - start <= 59:
                    found.append(("arousal_duration", int(np.digitize(duration, (5, 10, 15))), start, {"onset": round(a - start, 1), "duration": round(duration, 1)}))
    for start in range(0, total - 90, 90):
        events_inside = inside(start, 90)
        if {start, start + 30, start + 60} <= asleep and all(a >= 10 and b <= 89 for a, b in events_inside):
            found.append(("arousal_count", min(len(events_inside), 3), start, {"onsets": [round(a, 1) for a, b in events_inside], "durations": [round(b - a, 1) for a, b in events_inside]}))
    return found


def train_part(job):
    record, events = job
    rng = np.random.default_rng(record["offset"])
    found = candidates(record, events, rng)
    quiet = [i for i, (task, label, _, _) in enumerate(found) if task == "arousal_count" and label == 0]
    drop = set(rng.permutation(quiet)[sum(task == "arousal_count" and label > 0 for task, label, _, _ in found):].tolist())
    signals, rows = [], []
    for i, (task, label, start, detail) in enumerate(found):
        question, options, seconds, _ = TASKS[task]
        signal = cut(record, central(record), start, seconds)
        if i not in drop and np.isfinite(signal).all() and (np.ptp(signal, 1) > 0).all():
            shuffled = list(rng.permutation(options))
            signals.append(signal)
            rows.append({"file": f"train_more_{seconds}.npy", "task": task, "dataset": "SHHS", "subject_id": record["subject_id"], "start_sec": start, "seconds": seconds, "channels": central(record), "label": options[label], "detail": detail, "question": question + " Options: " + " ".join(f"({letter}){option}" for letter, option in zip(LETTERS, shuffled)), "answer": LETTERS[shuffled.index(options[label])]})
    return signals, rows


def train(n_train):
    size = os.path.getsize(DATA + "SHHS/data-000000.bin")
    records = [record for record in load("SHHS", TEST_SHHS + n_train) if record["offset"] + record["nbytes"] <= size][TEST_SHHS:]
    scored = {record["subject_id"]: record["task_meta"]["events"] for record in load("SHHS1_events", TEST_SHHS + n_train + 1)[1:]}
    signals, rows = {}, []
    with Pool(64) as pool:
        for windows, part in tqdm(pool.imap(train_part, [(record, scored[record["subject_id"]]) for record in records]), total=len(records)):
            for window, row in zip(windows, part):
                signals.setdefault(row["seconds"], []).append(window)
                rows.append({"id": f"train_more_{len(rows):07d}", "index": len(signals[row["seconds"]]) - 1, **row})
    for seconds, group in signals.items():
        np.save(f"{ROOT}sqa/train_more_{seconds}.npy", np.stack(group))
    with open(ROOT + "sqa/train_more.jsonl", "w") as file:
        file.writelines(json.dumps(row) + "\n" for row in rows)
    for stratum, count in sorted(Counter((row["task"], row["label"]) for row in rows).items()):
        print(*stratum, count)
    print("rows", len(rows), "subjects", len({row["subject_id"] for row in rows}))


def test():
    rng = np.random.default_rng(2)
    records = load("SHHS", TEST_SHHS)
    scored = {record["subject_id"]: record["task_meta"]["events"] for record in load("SHHS1_events", 2 * TEST_SHHS)[1:]}
    strata = {}
    for record in records:
        for task, label, start, detail in candidates(record, scored[record["subject_id"]], rng):
            strata.setdefault((task, label), []).append((record, start, detail))
    signals, rows = {}, []
    for (task, label), group in sorted(strata.items()):
        question, options, seconds, quota = TASKS[task]
        kept = 0
        for i in rng.permutation(len(group)):
            record, start, detail = group[i]
            if kept == quota:
                break
            signal = cut(record, central(record), start, seconds)
            if np.isfinite(signal).all() and (np.ptp(signal, 1) > 0).all():
                kept += 1
                signals.setdefault(seconds, []).append(signal)
                rows.append({"id": f"test_{FIRST_ID + len(rows):07d}", "index": len(signals[seconds]) - 1, "file": f"test_more_{seconds}.npy", "task": task, "dataset": "SHHS", "subject_id": record["subject_id"], "start_sec": start, "seconds": seconds, "channels": central(record), "label": options[label], "detail": detail, "question": question + " Options: " + " ".join(f"({letter}){option}" for letter, option in zip(LETTERS, options)), "answer": LETTERS[label]})
        print(task, options[label], "candidates", len(group), "kept", kept)
    for seconds, group in signals.items():
        np.save(f"{ROOT}sqa/test_more_{seconds}.npy", np.stack(group))
    with open(ROOT + "sqa/test_more.jsonl", "w") as file:
        file.writelines(json.dumps(row) + "\n" for row in rows)
    print("rows", len(rows), "subjects", len({row["subject_id"] for row in rows}))


if __name__ == "__main__":
    train(int(sys.argv[2])) if sys.argv[1] == "train" else test()
